//! 3x3 convolutions on the CPU as matrix products.
//!
//! Feature maps are stored as padded HWC buffers: `(w + 2) x (h + 2)` pixels
//! with a zero border, `stride` floats per pixel. A convolution is nine
//! matrix products, one per kernel position, of the shifted input with that
//! position's `cin x cout` weights (`ndarray`/`matrixmultiply`, which pick
//! AVX/FMA or NEON at run time). Reading only the first `cin` channels of a
//! wider buffer lets densely connected layers skip concatenation.

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2, ShapeBuilder};
use rayon::prelude::*;

use super::pth::Weights;

/// One 3x3 convolution with padding 1.
#[derive(Clone)]
pub(super) struct Conv {
    pub cin: usize,
    pub cout: usize,
    /// `w[k]` is a row-major `cin x cout` matrix for kernel position `k`.
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv {
    /// Read `<name>.weight` (`[cout][cin][3][3]`) and `<name>.bias`.
    pub fn load(wts: &Weights, name: &str) -> Result<Conv, String> {
        let shape = wts.shape(&format!("{name}.weight"))?.to_vec();
        let [cout, cin, 3, 3] = shape[..] else {
            return Err(format!("{name} is not a 3x3 convolution"));
        };
        let raw = wts.get(&format!("{name}.weight"), &shape)?;
        let mut w = vec![0f32; 9 * cin * cout];
        for co in 0..cout {
            for ci in 0..cin {
                for k in 0..9 {
                    w[k * cin * cout + ci * cout + co] = raw[(co * cin + ci) * 9 + k];
                }
            }
        }
        let bias = wts.get(&format!("{name}.bias"), &[cout])?;
        Ok(Conv { cin, cout, w, bias })
    }

    pub fn mix(&self, other: &Conv, t: f32) -> Conv {
        let mix = |x: &[f32], y: &[f32]| -> Vec<f32> {
            x.iter()
                .zip(y)
                .map(|(p, q)| t * p + (1.0 - t) * q)
                .collect()
        };
        Conv {
            cin: self.cin,
            cout: self.cout,
            w: mix(&self.w, &other.w),
            bias: mix(&self.bias, &other.bias),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Act<'a> {
    None,
    /// PReLU with one slope per output channel.
    PRelu(&'a [f32]),
    Leaky(f32),
}

/// Size of a feature map without its border.
#[derive(Clone, Copy)]
pub(super) struct Geo {
    pub w: usize,
    pub h: usize,
}

impl Geo {
    pub fn wp(self) -> usize {
        self.w + 2
    }
    pub fn pixels(self) -> usize {
        (self.w + 2) * (self.h + 2)
    }
}

/// Output pixels per strip: small enough that a strip's results stay in the
/// processor's cache across the nine products, large enough to keep the
/// matrix kernels busy.
const STRIP_PIXELS: usize = 1024;

/// Convolve the first `conv.cin` channels of `src` (`stride` per pixel) into
/// a new padded buffer of `conv.cout` channels, with bias and activation.
///
/// The image is split into strips of whole rows, worked on in parallel: each
/// strip sums its nine products and applies bias and activation while its
/// results are still in cache, and a single tile keeps every core busy.
pub(super) fn conv3x3(src: &[f32], stride: usize, g: Geo, conv: &Conv, act: Act) -> Vec<f32> {
    let (cout, wp, hp) = (conv.cout, g.wp(), g.h + 2);
    let mut out = vec![0f32; hp * wp * cout];
    let rows = (STRIP_PIXELS / wp).clamp(1, g.h);
    // Padded rows 1..=h; the border rows 0 and h + 1 stay zero.
    out[wp * cout..(g.h + 1) * wp * cout]
        .par_chunks_mut(rows * wp * cout)
        .enumerate()
        .for_each(|(i, strip)| conv_strip(src, stride, wp, 1 + i * rows, strip, conv, act));
    out
}

/// One strip of whole padded rows starting at row `r0` (at least 1).
fn conv_strip(
    src: &[f32],
    stride: usize,
    wp: usize,
    r0: usize,
    strip: &mut [f32],
    conv: &Conv,
    act: Act,
) {
    let (cin, cout) = (conv.cin, conv.cout);
    let n = strip.len() / cout;
    // Padded pixel p reads p + (ky - 1) * wp + (kx - 1) for kernel position
    // (ky, kx). Its first and last pixels are border pixels, so the products
    // cover the `n - 2` between them; the border pixels between image rows
    // are computed too and cleared below.
    let m = n - 2;
    {
        let mut c = ArrayViewMut2::from_shape(
            (m, cout).strides((cout, 1)),
            &mut strip[cout..(n - 1) * cout],
        )
        .expect("output view");
        for k in 0..9 {
            let off = ((r0 - 1 + k / 3) * wp + k % 3) * stride;
            let a = ArrayView2::from_shape(
                (m, cin).strides((stride, 1)),
                &src[off..off + (m - 1) * stride + cin],
            )
            .expect("input view");
            let b = ArrayView2::from_shape((cin, cout), &conv.w[k * cin * cout..][..cin * cout])
                .expect("weight view");
            general_mat_mul(1.0, &a, &b, if k == 0 { 0.0 } else { 1.0 }, &mut c);
        }
    }
    for line in strip.chunks_exact_mut(wp * cout) {
        line[..cout].iter_mut().for_each(|v| *v = 0.0);
        line[(wp - 1) * cout..].iter_mut().for_each(|v| *v = 0.0);
        for px in line[cout..(wp - 1) * cout].chunks_exact_mut(cout) {
            match act {
                Act::None => {
                    for (v, b) in px.iter_mut().zip(&conv.bias) {
                        *v += b;
                    }
                }
                Act::PRelu(s) => {
                    for ((v, b), s) in px.iter_mut().zip(&conv.bias).zip(s) {
                        let x = *v + b;
                        *v = if x >= 0.0 { x } else { x * s };
                    }
                }
                Act::Leaky(s) => {
                    for (v, b) in px.iter_mut().zip(&conv.bias) {
                        let x = *v + b;
                        *v = if x >= 0.0 { x } else { x * s };
                    }
                }
            }
        }
    }
}

/// A padded buffer holding an unpadded `w x h` image of `c` channels.
pub(super) fn pad(src: &[f32], g: Geo, c: usize) -> Vec<f32> {
    let wp = g.wp();
    let mut out = vec![0f32; g.pixels() * c];
    for y in 0..g.h {
        let dst = ((y + 1) * wp + 1) * c;
        out[dst..dst + g.w * c].copy_from_slice(&src[y * g.w * c..(y + 1) * g.w * c]);
    }
    out
}

/// Nearest-neighbour 2x of a padded buffer of `c` channels.
pub(super) fn up2(src: &[f32], g: Geo, c: usize) -> Vec<f32> {
    let big = Geo {
        w: g.w * 2,
        h: g.h * 2,
    };
    let (wp, bwp) = (g.wp(), big.wp());
    let mut out = vec![0f32; big.pixels() * c];
    out.par_chunks_mut(bwp * c)
        .enumerate()
        .for_each(|(by, line)| {
            if by == 0 || by > big.h {
                return;
            }
            let y = (by - 1) / 2 + 1;
            for bx in 1..=big.w {
                let x = (bx - 1) / 2 + 1;
                line[bx * c..(bx + 1) * c].copy_from_slice(&src[(y * wp + x) * c..][..c]);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The strips must give exactly what a plain convolution gives, including
    /// a ragged last strip and an input wider than the channels read.
    #[test]
    fn strips_match_a_plain_convolution() {
        let (w, h, stride, cin, cout) = (40, 60, 7, 5, 6);
        let g = Geo { w, h };
        let wp = g.wp();
        assert!(STRIP_PIXELS / wp < h, "test must span several strips");
        let val = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        let mut src = vec![0f32; g.pixels() * stride];
        for y in 1..=h {
            for x in 1..=w {
                for c in 0..stride {
                    let i = (y * wp + x) * stride + c;
                    src[i] = val(i);
                }
            }
        }
        let conv = Conv {
            cin,
            cout,
            w: (0..9 * cin * cout).map(|i| val(i * 3 + 1)).collect(),
            bias: (0..cout).map(|i| val(i + 5)).collect(),
        };
        let out = conv3x3(&src, stride, g, &conv, Act::Leaky(0.2));
        for y in 0..h + 2 {
            for x in 0..wp {
                for co in 0..cout {
                    let got = out[(y * wp + x) * cout + co];
                    let want = if y == 0 || y > h || x == 0 || x > w {
                        0.0
                    } else {
                        let mut s = conv.bias[co];
                        for k in 0..9 {
                            let p = (y + k / 3 - 1) * wp + x + k % 3 - 1;
                            for ci in 0..cin {
                                s += src[p * stride + ci] * conv.w[(k * cin + ci) * cout + co];
                            }
                        }
                        if s >= 0.0 { s } else { 0.2 * s }
                    };
                    assert!(
                        (got - want).abs() < 1e-4,
                        "({x}, {y}, {co}): {got} vs {want}"
                    );
                }
            }
        }
    }
}
