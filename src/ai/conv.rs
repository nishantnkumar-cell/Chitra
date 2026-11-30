//! 3x3 convolutions on the CPU as matrix products.
//!
//! Feature maps are stored as padded HWC buffers: `(w + 2) x (h + 2)` pixels
//! with a zero border, `stride` floats per pixel. Reading only the first
//! `cin` channels of a wider buffer lets densely connected layers skip
//! concatenation.
//!
//! Convolutions use Winograd's F(2x2, 3x3) method: each 2x2 block of output
//! pixels comes from a 4x4 block of input, transformed so that the 3x3
//! kernel becomes 16 element-wise products instead of 36 multiply-adds. Over
//! all channels those are 16 matrix products (`ndarray`/`matrixmultiply`,
//! which pick AVX/FMA or NEON at run time), 2.25 times less arithmetic than
//! the direct method. Results differ from a direct convolution only by float
//! rounding.

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2, ShapeBuilder};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::OnceLock;

use super::pth::Weights;

/// One 3x3 convolution with padding 1.
#[derive(Clone)]
pub(super) struct Conv {
    pub cin: usize,
    pub cout: usize,
    /// `w[k]` is a row-major `cin x cout` matrix for kernel position `k`.
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
    /// The Winograd weights, made on first use on the processor (the
    /// graphics card path doesn't need them).
    wino: OnceLock<Vec<f32>>,
}

impl Conv {
    pub fn new(cin: usize, cout: usize, w: Vec<f32>, bias: Vec<f32>) -> Conv {
        Conv {
            cin,
            cout,
            w,
            bias,
            wino: OnceLock::new(),
        }
    }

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
        Ok(Conv::new(cin, cout, w, bias))
    }

    pub fn mix(&self, other: &Conv, t: f32) -> Conv {
        let mix = |x: &[f32], y: &[f32]| -> Vec<f32> {
            x.iter()
                .zip(y)
                .map(|(p, q)| t * p + (1.0 - t) * q)
                .collect()
        };
        Conv::new(
            self.cin,
            self.cout,
            mix(&self.w, &other.w),
            mix(&self.bias, &other.bias),
        )
    }

    /// The 16 transformed `cin x cout` weight matrices, `G g G^T` for each
    /// input and output channel pair.
    fn wino(&self) -> &[f32] {
        self.wino.get_or_init(|| {
            let (cin, cout) = (self.cin, self.cout);
            let mut u = vec![0f32; 16 * cin * cout];
            // G is [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]].
            let g4 = |a: f32, b: f32, c: f32| [a, 0.5 * (a + b + c), 0.5 * (a - b + c), c];
            for ci in 0..cin {
                for co in 0..cout {
                    let k = |i: usize| self.w[(i * cin + ci) * cout + co];
                    let cols: [[f32; 4]; 3] = std::array::from_fn(|c| g4(k(c), k(3 + c), k(6 + c)));
                    for r in 0..4 {
                        let row = g4(cols[0][r], cols[1][r], cols[2][r]);
                        for (c, v) in row.iter().enumerate() {
                            u[((r * 4 + c) * cin + ci) * cout + co] = *v;
                        }
                    }
                }
            }
            u
        })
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

/// Output pixels per strip: small enough that a strip's working data stays
/// in the processor's cache, large enough to keep the matrix kernels busy.
const STRIP_PIXELS: usize = 1024;

/// Convolve the first `conv.cin` channels of `src` (`stride` per pixel) into
/// a new padded buffer of `conv.cout` channels, with bias and activation.
///
/// The image is split into strips of whole row pairs, worked on in parallel,
/// so a single tile keeps every core busy.
pub(super) fn conv3x3(src: &[f32], stride: usize, g: Geo, conv: &Conv, act: Act) -> Vec<f32> {
    let (cout, wp, hp) = (conv.cout, g.wp(), g.h + 2);
    let wt = conv.wino();
    let mut out = vec![0f32; hp * wp * cout];
    let rows = 2 * (STRIP_PIXELS / 4 / g.w.div_ceil(2)).max(1);
    // Padded rows 1..=h; the border rows 0 and h + 1 stay zero.
    out[wp * cout..(g.h + 1) * wp * cout]
        .par_chunks_mut(rows * wp * cout)
        .enumerate()
        .for_each(|(i, strip)| {
            let at = Strip {
                src,
                stride,
                g,
                r0: 1 + i * rows,
            };
            wino_strip(&at, strip, conv, wt, act)
        });
    out
}

/// Where a strip reads from: `src` with `stride` floats per pixel, and the
/// strip's first padded row `r0` (at least 1).
struct Strip<'a> {
    src: &'a [f32],
    stride: usize,
    g: Geo,
    r0: usize,
}

thread_local! {
    /// Each thread's transformed input and products, kept between strips.
    static SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// One strip of whole padded rows: transform the input blocks, multiply,
/// transform back, and add bias and activation.
fn wino_strip(at: &Strip, strip: &mut [f32], conv: &Conv, wt: &[f32], act: Act) {
    let (cin, cout) = (conv.cin, conv.cout);
    let (g, wp, hp) = (at.g, at.g.wp(), at.g.h + 2);
    let nrows = strip.len() / (wp * cout);
    let tw = g.w.div_ceil(2);
    let tiles = tw * nrows.div_ceil(2);
    SCRATCH.with_borrow_mut(|(u, m)| {
        u.resize(16 * tiles * cin, 0.0);
        m.resize(16 * tiles * cout, 0.0);
        // Block t's 16 transformed channel vectors sit together at
        // u[t * 16 * cin..], and its products at m[t * 16 * cout..].
        let zero = vec![0f32; cin];
        let mut r = vec![0f32; 16 * cin];
        for t in 0..tiles {
            let (ty, tx) = (t / tw, t % tw);
            let px = |i: usize, j: usize| -> &[f32] {
                let (y, x) = (at.r0 - 1 + 2 * ty + i, 2 * tx + j);
                if y < hp && x < wp {
                    &at.src[(y * wp + x) * at.stride..][..cin]
                } else {
                    &zero
                }
            };
            // B^T d B, where B^T is [[1, 0, -1, 0], [0, 1, 1, 0],
            // [0, -1, 1, 0], [0, 1, 0, -1]]: first down each column ...
            for j in 0..4 {
                let (x0, x1, x2, x3) = (px(0, j), px(1, j), px(2, j), px(3, j));
                let col = &mut r[j * 4 * cin..(j + 1) * 4 * cin];
                let (r0, rest) = col.split_at_mut(cin);
                let (r1, rest) = rest.split_at_mut(cin);
                let (r2, r3) = rest.split_at_mut(cin);
                let outs = r0.iter_mut().zip(r1).zip(r2).zip(r3);
                let ins = x0.iter().zip(x1).zip(x2).zip(x3);
                for ((((o0, o1), o2), o3), (((a0, a1), a2), a3)) in outs.zip(ins) {
                    *o0 = a0 - a2;
                    *o1 = a1 + a2;
                    *o2 = a2 - a1;
                    *o3 = a1 - a3;
                }
            }
            // ... then along each row.
            let ut = &mut u[t * 16 * cin..(t + 1) * 16 * cin];
            for i in 0..4 {
                let q = |j: usize| &r[(j * 4 + i) * cin..][..cin];
                let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
                let row = &mut ut[i * 4 * cin..(i + 1) * 4 * cin];
                let (o0, rest) = row.split_at_mut(cin);
                let (o1, rest) = rest.split_at_mut(cin);
                let (o2, o3) = rest.split_at_mut(cin);
                sub(o0, q0, q2);
                add(o1, q1, q2);
                sub(o2, q2, q1);
                sub(o3, q1, q3);
            }
        }

        for k in 0..16 {
            let a = ArrayView2::from_shape(
                (tiles, cin).strides((16 * cin, 1)),
                &u[k * cin..(tiles - 1) * 16 * cin + (k + 1) * cin],
            )
            .expect("input view");
            let b = ArrayView2::from_shape((cin, cout), &wt[k * cin * cout..][..cin * cout])
                .expect("weight view");
            let mut c = ArrayViewMut2::from_shape(
                (tiles, cout).strides((16 * cout, 1)),
                &mut m[k * cout..(tiles - 1) * 16 * cout + (k + 1) * cout],
            )
            .expect("output view");
            general_mat_mul(1.0, &a, &b, 0.0, &mut c);
        }

        // A^T m A, where A^T is [[1, 1, 1, 0], [0, 1, -1, -1]].
        let mut s = vec![0f32; 8 * cout];
        for t in 0..tiles {
            let (ty, tx) = (t / tw, t % tw);
            let mt = &m[t * 16 * cout..(t + 1) * 16 * cout];
            let mv = |i: usize, j: usize| &mt[(i * 4 + j) * cout..][..cout];
            for j in 0..4 {
                let (a0, a1, a2, a3) = (mv(0, j), mv(1, j), mv(2, j), mv(3, j));
                let (top, bottom) = s.split_at_mut(4 * cout);
                for (o, ((p, q), r)) in top[j * cout..][..cout]
                    .iter_mut()
                    .zip(a0.iter().zip(a1).zip(a2))
                {
                    *o = p + q + r;
                }
                for (o, ((p, q), r)) in bottom[j * cout..][..cout]
                    .iter_mut()
                    .zip(a1.iter().zip(a2).zip(a3))
                {
                    *o = p - q - r;
                }
            }
            for a in 0..2 {
                let oy = 2 * ty + a;
                if oy >= nrows {
                    continue;
                }
                let sr = &s[a * 4 * cout..(a + 1) * 4 * cout];
                let (q0, rest) = sr.split_at(cout);
                let (q1, rest) = rest.split_at(cout);
                let (q2, q3) = rest.split_at(cout);
                let both = 2 * tx + 1 < g.w;
                let base = (oy * wp + 2 * tx + 1) * cout;
                let dst = &mut strip[base..base + if both { 2 * cout } else { cout }];
                let (left, right) = dst.split_at_mut(cout);
                for ((((o, p), q), r), b) in left.iter_mut().zip(q0).zip(q1).zip(q2).zip(&conv.bias)
                {
                    *o = p + q + r + b;
                }
                if both {
                    for ((((o, p), q), r), b) in
                        right.iter_mut().zip(q1).zip(q2).zip(q3).zip(&conv.bias)
                    {
                        *o = p - q - r + b;
                    }
                }
                activate(dst, cout, act);
            }
        }
    });
}

fn add(out: &mut [f32], a: &[f32], b: &[f32]) {
    for (o, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
        *o = a + b;
    }
}

fn sub(out: &mut [f32], a: &[f32], b: &[f32]) {
    for (o, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
        *o = a - b;
    }
}

/// Apply the activation to whole pixels of `cout` channels.
fn activate(px: &mut [f32], cout: usize, act: Act) {
    match act {
        Act::None => {}
        Act::PRelu(s) => {
            for p in px.chunks_exact_mut(cout) {
                for (v, s) in p.iter_mut().zip(s) {
                    if *v < 0.0 {
                        *v *= s;
                    }
                }
            }
        }
        Act::Leaky(s) => {
            for v in px.iter_mut() {
                if *v < 0.0 {
                    *v *= s;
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

    /// The strips must give what a plain convolution gives, including a ragged
    /// last strip, odd sizes and an input wider than the channels read.
    #[test]
    fn strips_match_a_plain_convolution() {
        let (w, h, stride, cin, cout) = (41, 61, 7, 5, 6);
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
        let conv = Conv::new(
            cin,
            cout,
            (0..9 * cin * cout).map(|i| val(i * 3 + 1)).collect(),
            (0..cout).map(|i| val(i + 5)).collect(),
        );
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
