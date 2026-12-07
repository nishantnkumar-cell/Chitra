//! 3x3 convolutions on the CPU as matrix products.
//!
//! Feature maps are stored as padded HWC buffers: `(w + 2) x (h + 2)` pixels
//! with a zero border, `stride` floats per pixel. Reading only the first
//! `cin` channels of a wider buffer lets densely connected layers skip
//! concatenation.
//!
//! Convolutions use Winograd's F(4x4, 3x3) method: each 4x4 block of output
//! pixels comes from a 6x6 block of input, transformed so that the 3x3
//! kernel becomes 36 element-wise products instead of 144 multiply-adds. Over
//! all channels those are 36 matrix products (`ndarray`/`matrixmultiply`,
//! which pick AVX/FMA or NEON at run time), four times less arithmetic than
//! the direct method. Results differ from a direct convolution only by float
//! rounding (about 1e-6 of the values here).

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2, ShapeBuilder};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::OnceLock;

use crate::pth::Weights;

/// One 3x3 convolution with padding 1.
#[derive(Clone)]
pub struct Conv {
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

    /// Read `<name>.weight` (`[cout][cin][3][3]`) and `<name>.bias` (zero
    /// when the layer has none).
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
        let bias = if wts.has(&format!("{name}.bias")) {
            wts.get(&format!("{name}.bias"), &[cout])?
        } else {
            vec![0.0; cout]
        };
        Ok(Conv::new(cin, cout, w, bias))
    }

    /// The 36 transformed `cin x cout` weight matrices, `G g G^T` for each
    /// input and output channel pair.
    fn wino(&self) -> &[f32] {
        self.wino.get_or_init(|| {
            let (cin, cout) = (self.cin, self.cout);
            let mut u = vec![0f32; 36 * cin * cout];
            for ci in 0..cin {
                for co in 0..cout {
                    let k = |i: usize| self.w[(i * cin + ci) * cout + co];
                    let cols: [[f32; 6]; 3] = std::array::from_fn(|c| g6(k(c), k(3 + c), k(6 + c)));
                    for r in 0..6 {
                        let row = g6(cols[0][r], cols[1][r], cols[2][r]);
                        for (c, v) in row.iter().enumerate() {
                            u[((r * 6 + c) * cin + ci) * cout + co] = *v;
                        }
                    }
                }
            }
            u
        })
    }
}

/// One column of `G` times three kernel taps; `G` is
/// [[1/4, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6],
///  [1/24, 1/12, 1/6], [1/24, -1/12, 1/6], [0, 0, 1]].
fn g6(a: f32, b: f32, c: f32) -> [f32; 6] {
    [
        a / 4.0,
        -(a + b + c) / 6.0,
        -(a - b + c) / 6.0,
        a / 24.0 + b / 12.0 + c / 6.0,
        a / 24.0 - b / 12.0 + c / 6.0,
        c,
    ]
}

#[derive(Clone, Copy)]
pub enum Act<'a> {
    None,
    /// PReLU with one slope per output channel.
    PRelu(&'a [f32]),
    Leaky(f32),
}

/// Size of a feature map without its border.
#[derive(Clone, Copy)]
pub struct Geo {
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
/// The image is split into strips of whole groups of four rows, worked on in
/// parallel,
/// so a single tile keeps every core busy.
pub fn conv3x3(src: &[f32], stride: usize, g: Geo, conv: &Conv, act: Act) -> Vec<f32> {
    let (cout, wp, hp) = (conv.cout, g.wp(), g.h + 2);
    let wt = conv.wino();
    let mut out = vec![0f32; hp * wp * cout];
    let rows = 4 * (STRIP_PIXELS / 16 / g.w.div_ceil(4)).max(1);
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

/// `B^T` times six channel vectors, into `out` (six vectors of `n`). `B^T` is
/// [[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0],
///  [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]].
fn bt6(d: [&[f32]; 6], out: &mut [f32], n: usize) {
    let [d0, d1, d2, d3, d4, d5] = d.map(|v| &v[..n]);
    let (o0, rest) = out[..6 * n].split_at_mut(n);
    let (o1, rest) = rest.split_at_mut(n);
    let (o2, rest) = rest.split_at_mut(n);
    let (o3, rest) = rest.split_at_mut(n);
    let (o4, o5) = rest.split_at_mut(n);
    for k in 0..n {
        let (a0, a1, a2, a3, a4, a5) = (d0[k], d1[k], d2[k], d3[k], d4[k], d5[k]);
        o0[k] = 4.0 * a0 - 5.0 * a2 + a4;
        o1[k] = a3 + a4 - 4.0 * (a1 + a2);
        o2[k] = a4 - a3 + 4.0 * (a1 - a2);
        o3[k] = a4 - a2 + 2.0 * (a3 - a1);
        o4[k] = a4 - a2 - 2.0 * (a3 - a1);
        o5[k] = 4.0 * a1 - 5.0 * a3 + a5;
    }
}

/// `A^T` times six channel vectors, into `out` (four vectors of `n`). `A^T`
/// is [[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0],
///     [0, 1, -1, 8, -8, 1]].
fn at6(m: [&[f32]; 6], out: &mut [f32], n: usize) {
    let [m0, m1, m2, m3, m4, m5] = m.map(|v| &v[..n]);
    let (o0, rest) = out[..4 * n].split_at_mut(n);
    let (o1, rest) = rest.split_at_mut(n);
    let (o2, o3) = rest.split_at_mut(n);
    for k in 0..n {
        let (p, q) = (m1[k] + m2[k], m1[k] - m2[k]);
        let (r, t) = (m3[k] + m4[k], m3[k] - m4[k]);
        o0[k] = m0[k] + p + r;
        o1[k] = q + 2.0 * t;
        o2[k] = p + 4.0 * r;
        o3[k] = q + 8.0 * t + m5[k];
    }
}

/// One strip of whole padded rows: transform the input blocks, multiply,
/// transform back, and add bias and activation.
fn wino_strip(at: &Strip, strip: &mut [f32], conv: &Conv, wt: &[f32], act: Act) {
    let (cin, cout) = (conv.cin, conv.cout);
    let (g, wp, hp) = (at.g, at.g.wp(), at.g.h + 2);
    let nrows = strip.len() / (wp * cout);
    let tw = g.w.div_ceil(4);
    let tiles = tw * nrows.div_ceil(4);
    SCRATCH.with_borrow_mut(|(u, m)| {
        u.resize(36 * tiles * cin, 0.0);
        m.resize(36 * tiles * cout, 0.0);
        // Block t's 36 transformed channel vectors sit together at
        // u[t * 36 * cin..], and its products at m[t * 36 * cout..].
        let zero = vec![0f32; cin];
        let mut r = vec![0f32; 36 * cin];
        for t in 0..tiles {
            let (ty, tx) = (t / tw, t % tw);
            let px = |i: usize, j: usize| -> &[f32] {
                let (y, x) = (at.r0 - 1 + 4 * ty + i, 4 * tx + j);
                if y < hp && x < wp {
                    &at.src[(y * wp + x) * at.stride..][..cin]
                } else {
                    &zero
                }
            };
            // B^T d B: first down each column (r[(j * 6 + i) * cin..]) ...
            for j in 0..6 {
                let col = std::array::from_fn(|i| px(i, j));
                bt6(col, &mut r[j * 6 * cin..], cin);
            }
            // ... then along each row.
            let ut = &mut u[t * 36 * cin..(t + 1) * 36 * cin];
            for i in 0..6 {
                let row = std::array::from_fn(|j| &r[(j * 6 + i) * cin..]);
                bt6(row, &mut ut[i * 6 * cin..], cin);
            }
        }

        for k in 0..36 {
            let a = ArrayView2::from_shape(
                (tiles, cin).strides((36 * cin, 1)),
                &u[k * cin..(tiles - 1) * 36 * cin + (k + 1) * cin],
            )
            .expect("input view");
            let b = ArrayView2::from_shape((cin, cout), &wt[k * cin * cout..][..cin * cout])
                .expect("weight view");
            let mut c = ArrayViewMut2::from_shape(
                (tiles, cout).strides((36 * cout, 1)),
                &mut m[k * cout..(tiles - 1) * 36 * cout + (k + 1) * cout],
            )
            .expect("output view");
            general_mat_mul(1.0, &a, &b, 0.0, &mut c);
        }

        // A^T m A: down each column into s[(j * 4 + a) * cout..], then along
        // each of the four output rows.
        let mut s = vec![0f32; 24 * cout];
        let mut q = vec![0f32; 4 * cout];
        for t in 0..tiles {
            let (ty, tx) = (t / tw, t % tw);
            let mt = &m[t * 36 * cout..(t + 1) * 36 * cout];
            for j in 0..6 {
                let col = std::array::from_fn(|i| &mt[(i * 6 + j) * cout..]);
                at6(col, &mut s[j * 4 * cout..], cout);
            }
            let across = (g.w - 4 * tx).min(4);
            for a in 0..4 {
                let oy = 4 * ty + a;
                if oy >= nrows {
                    break;
                }
                let row = std::array::from_fn(|j| &s[(j * 4 + a) * cout..]);
                at6(row, &mut q, cout);
                let base = (oy * wp + 4 * tx + 1) * cout;
                let dst = &mut strip[base..base + across * cout];
                for (o, v) in dst.chunks_exact_mut(cout).zip(q.chunks_exact(cout)) {
                    for ((o, v), b) in o.iter_mut().zip(v).zip(&conv.bias) {
                        *o = v + b;
                    }
                }
                activate(dst, cout, act);
            }
        }
    });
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
pub fn pad(src: &[f32], g: Geo, c: usize) -> Vec<f32> {
    let wp = g.wp();
    let mut out = vec![0f32; g.pixels() * c];
    for y in 0..g.h {
        let dst = ((y + 1) * wp + 1) * c;
        out[dst..dst + g.w * c].copy_from_slice(&src[y * g.w * c..(y + 1) * g.w * c]);
    }
    out
}

/// Nearest-neighbour 2x of a padded buffer of `c` channels.
pub fn up2(src: &[f32], g: Geo, c: usize) -> Vec<f32> {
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
