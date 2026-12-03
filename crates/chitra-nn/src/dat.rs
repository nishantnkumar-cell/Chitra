//! DAT, the Dual Aggregation Transformer (Chen et al., 2023), as trained on
//! faces by Philip Hofmann (4xFFHQDAT, 4xFaceUpDAT; CC BY 4.0).
//!
//! The photo is a grid of tokens of 180 numbers each. Residual groups of six
//! blocks alternate two kinds of attention: spatial attention inside 8x32
//! and 32x8 windows (half the channels each, with every other window grid
//! shifted by half a window), and channel attention across the whole tile.
//! Each attention runs beside a depthwise convolution, and each block ends
//! in a gated feed-forward layer. 3x3 convolutions start and end each
//! group, and two 2x pixel shuffles give the 4x result.
//!
//! Tokens are stored row-major, `n x c`. Matrix products use `ndarray`, the
//! 3x3 convolutions the shared code in `conv`, and the work is split over
//! rows or windows on the AI thread pool. BatchNorm layers are folded into
//! the layers before them when the model loads.

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

use crate::conv::{Act, Conv, Geo, conv3x3, pad};
use crate::pth::Weights;

pub const DIM: usize = 180;
const HEADS: usize = 6;
pub const HEAD_DIM: usize = DIM / HEADS;
/// Spatial windows: 8 rows by 32 columns, and 32 by 8.
pub const SPLIT: (usize, usize) = (8, 32);
pub const FFN: usize = 4 * DIM;
const LN_EPS: f32 = 1e-5;
const BN_EPS: f32 = 1e-5;
/// The training set's mean colour, taken off the input and added back.
pub const MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
/// Rows per piece of work in the per-token layers.
const ROWS: usize = 256;

/// A fully connected layer, `x * w + b` with `w` as `cin x cout`.
pub struct Linear {
    pub cin: usize,
    pub cout: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Linear {
    /// Read `<name>.weight` (`[cout][cin]`, or a 1x1 convolution) and its bias.
    fn load(wts: &Weights, name: &str) -> Result<Linear, String> {
        let shape = wts.shape(&format!("{name}.weight"))?.to_vec();
        let (cout, cin) = match shape[..] {
            [o, i] | [o, i, 1, 1] => (o, i),
            _ => return Err(format!("{name} is not a linear layer")),
        };
        let raw = wts.get(&format!("{name}.weight"), &shape)?;
        let mut w = vec![0f32; cin * cout];
        for o in 0..cout {
            for i in 0..cin {
                w[i * cout + o] = raw[o * cin + i];
            }
        }
        let b = if wts.has(&format!("{name}.bias")) {
            wts.get(&format!("{name}.bias"), &[cout])?
        } else {
            vec![0.0; cout]
        };
        Ok(Linear { cin, cout, w, b })
    }

    /// Fold an inference BatchNorm (`<bn>.*`) that follows this layer into it.
    fn fold_bn(&mut self, wts: &Weights, bn: &str) -> Result<(), String> {
        let (scale, shift) = batch_norm(wts, bn, self.cout)?;
        for row in self.w.chunks_mut(self.cout) {
            row.iter_mut().zip(&scale).for_each(|(w, s)| *w *= s);
        }
        for ((b, s), t) in self.b.iter_mut().zip(&scale).zip(&shift) {
            *b = *b * s + t;
        }
        Ok(())
    }

    /// `x` (`n x cin`) times the weights, plus the bias.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.cin;
        let mut out = vec![0f32; n * self.cout];
        let w = ArrayView2::from_shape((self.cin, self.cout), &self.w).expect("shape");
        out.par_chunks_mut(ROWS * self.cout)
            .zip(x.par_chunks(ROWS * self.cin))
            .for_each(|(o, x)| {
                let r = x.len() / self.cin;
                for row in o.chunks_mut(self.cout) {
                    row.copy_from_slice(&self.b);
                }
                let a = ArrayView2::from_shape((r, self.cin), x).expect("shape");
                let mut c = ArrayViewMut2::from_shape((r, self.cout), o).expect("shape");
                general_mat_mul(1.0, &a, &w, 1.0, &mut c);
            });
        out
    }
}

/// A BatchNorm's running statistics as `x * scale + shift`.
fn batch_norm(wts: &Weights, name: &str, c: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    let g = wts.get(&format!("{name}.weight"), &[c])?;
    let b = wts.get(&format!("{name}.bias"), &[c])?;
    let m = wts.get(&format!("{name}.running_mean"), &[c])?;
    let v = wts.get(&format!("{name}.running_var"), &[c])?;
    let scale: Vec<f32> = (0..c).map(|i| g[i] / (v[i] + BN_EPS).sqrt()).collect();
    let shift = (0..c).map(|i| b[i] - m[i] * scale[i]).collect();
    Ok((scale, shift))
}

pub struct Norm {
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

impl Norm {
    fn load(wts: &Weights, name: &str, c: usize) -> Result<Norm, String> {
        Ok(Norm {
            g: wts.get(&format!("{name}.weight"), &[c])?,
            b: wts.get(&format!("{name}.bias"), &[c])?,
        })
    }

    fn one(&self, x: &[f32], out: &mut [f32]) {
        let c = x.len() as f32;
        let mean = x.iter().sum::<f32>() / c;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for i in 0..x.len() {
            out[i] = (x[i] - mean) * inv * self.g[i] + self.b[i];
        }
    }

    /// LayerNorm over each token's channels.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let c = self.g.len();
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(c)
            .zip(x.par_chunks(c))
            .for_each(|(o, x)| self.one(x, o));
        out
    }
}

/// A depthwise 3x3 convolution with zero padding (BatchNorm folded in).
pub struct DwConv {
    pub c: usize,
    /// `w[k * c + ch]` for kernel position `k`.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl DwConv {
    fn load(wts: &Weights, name: &str, c: usize) -> Result<DwConv, String> {
        let raw = wts.get(&format!("{name}.weight"), &[c, 1, 3, 3])?;
        let mut w = vec![0f32; 9 * c];
        for ch in 0..c {
            for k in 0..9 {
                w[k * c + ch] = raw[ch * 9 + k];
            }
        }
        Ok(DwConv {
            c,
            w,
            b: wts.get(&format!("{name}.bias"), &[c])?,
        })
    }

    fn fold_bn(mut self, wts: &Weights, bn: &str) -> Result<DwConv, String> {
        let (scale, shift) = batch_norm(wts, bn, self.c)?;
        for row in self.w.chunks_mut(self.c) {
            row.iter_mut().zip(&scale).for_each(|(w, s)| *w *= s);
        }
        for ((b, s), t) in self.b.iter_mut().zip(&scale).zip(&shift) {
            *b = *b * s + t;
        }
        Ok(self)
    }

    /// Convolve the `c` channels starting at `off` of `x` (`stride` per
    /// token, `w x h` tokens).
    fn apply(&self, x: &[f32], stride: usize, off: usize, w: usize, h: usize) -> Vec<f32> {
        let c = self.c;
        let mut out = vec![0f32; w * h * c];
        out.par_chunks_mut(w * c).enumerate().for_each(|(y, line)| {
            for (xx, o) in line.chunks_mut(c).enumerate() {
                o.copy_from_slice(&self.b);
                for ky in 0..3 {
                    let sy = y as isize + ky as isize - 1;
                    if sy < 0 || sy >= h as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let sx = xx as isize + kx as isize - 1;
                        if sx < 0 || sx >= w as isize {
                            continue;
                        }
                        let src = &x[(sy as usize * w + sx as usize) * stride + off..][..c];
                        let k = &self.w[(ky * 3 + kx) * c..][..c];
                        for ((o, s), k) in o.iter_mut().zip(src).zip(k) {
                            *o += s * k;
                        }
                    }
                }
            }
        });
        out
    }
}

/// GELU (the exact form, with erf).
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + fast_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// GELU over a whole buffer, in pieces the compiler can vectorise.
fn gelu_all(x: &mut [f32]) {
    x.par_chunks_mut(1 << 12)
        .for_each(|c| c.iter_mut().for_each(|v| *v = gelu(*v)));
}

/// erf as a rational function of x (the fit Eigen and XLA use), within
/// about 2e-7 of the true value and branch-free, so loops over it vectorise.
fn fast_erf(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = -2.726_142_3e-10f32;
    for a in [
        2.770_681_4e-08,
        -2.101_024e-06,
        -5.692_506_4e-05,
        -7.349_906_3e-04,
        -2.954_6e-03,
        -1.609_603_3e-02,
    ] {
        p = p * x2 + a;
    }
    let mut q = -1.456_607_2e-05f32;
    for b in [
        -2.133_740_6e-04,
        -1.682_827e-03,
        -7.373_329_3e-03,
        -1.426_473_9e-02,
    ] {
        q = q * x2 + b;
    }
    x * p / q
}

/// e^x to about 2 units in the last place, branch-free: 2^n by building the
/// float's exponent, times a polynomial on the rest. Inputs below -87 give
/// about 1e-38, which is zero for every use here.
fn fast_exp(x: f32) -> f32 {
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer.
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + MAGIC) - MAGIC;
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// erf from Numerical Recipes' erfc (Chebyshev fit, error below 1.2e-7),
/// worked in f64; the reference for `fast_erf`.
#[cfg(test)]
fn erf(x: f32) -> f32 {
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = t
        * (-x * x - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    (if x >= 0.0 { 1.0 - y } else { y - 1.0 }) as f32
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

/// The small gates beside each attention: `fc -> BN -> GELU -> fc`.
pub struct Gate {
    pub a: Linear,
    pub b: Linear,
}

impl Gate {
    fn load(wts: &Weights, name: &str) -> Result<Gate, String> {
        // channel_interaction: pool, conv(1), bn(2), gelu, conv(4);
        // spatial_interaction: conv(0), bn(1), gelu, conv(3).
        let (a, bn, b) = if name.ends_with("channel_interaction") {
            ("1", "2", "4")
        } else {
            ("0", "1", "3")
        };
        let mut first = Linear::load(wts, &format!("{name}.{a}"))?;
        first.fold_bn(wts, &format!("{name}.{bn}"))?;
        Ok(Gate {
            a: first,
            b: Linear::load(wts, &format!("{name}.{b}"))?,
        })
    }

    fn one(&self, x: &[f32], out: &mut [f32]) {
        let mut mid = self.a.b.clone();
        for (i, v) in x.iter().enumerate() {
            for (m, w) in mid
                .iter_mut()
                .zip(&self.a.w[i * self.a.cout..][..self.a.cout])
            {
                *m += v * w;
            }
        }
        out.copy_from_slice(&self.b.b);
        for (i, m) in mid.iter().enumerate() {
            let g = gelu(*m);
            for (o, w) in out
                .iter_mut()
                .zip(&self.b.w[i * self.b.cout..][..self.b.cout])
            {
                *o += g * w;
            }
        }
        out.iter_mut().for_each(|o| *o = sigmoid(*o));
    }

    /// One gate value per channel, from the mean over all tokens.
    fn channels(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / DIM;
        let mut mean = vec![0f64; DIM];
        for t in x.chunks(DIM) {
            for (m, v) in mean.iter_mut().zip(t) {
                *m += *v as f64;
            }
        }
        let mean: Vec<f32> = mean.iter().map(|m| (m / n as f64) as f32).collect();
        let mut out = vec![0f32; DIM];
        self.one(&mean, &mut out);
        out
    }

    /// One gate value per token.
    fn tokens(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len() / DIM];
        out.par_iter_mut()
            .zip(x.par_chunks(DIM))
            .for_each(|(o, t)| self.one(t, std::slice::from_mut(o)));
        out
    }
}

/// One half of a spatial attention: windows of `hs x ws` tokens over
/// `DIM / 2` channels in 3 heads.
pub struct Windows {
    pub hs: usize,
    pub ws: usize,
    /// `bias[(head * n + i) * n + j]` for tokens `i`, `j` of a window.
    pub bias: Vec<f32>,
    /// The same by offset: `table[(dy * (2 ws - 1) + dx) * 3 + head]`,
    /// with `dy = i_row - j_row + hs - 1` and likewise `dx`.
    pub table: Vec<f32>,
}

impl Windows {
    fn load(wts: &Weights, name: &str, hs: usize, ws: usize) -> Result<Windows, String> {
        let p = |s: &str| format!("{name}.pos.{s}");
        let proj = Linear::load(wts, &p("pos_proj"))?;
        let pd = proj.cout;
        let stage = |i: usize| -> Result<(Norm, Linear), String> {
            Ok((
                Norm::load(wts, &p(&format!("pos{i}.0")), pd)?,
                Linear::load(wts, &p(&format!("pos{i}.2")))?,
            ))
        };
        let stages = [stage(1)?, stage(2)?, stage(3)?];
        let heads = stages[2].1.cout;
        if heads != HEADS / 2 {
            return Err("unexpected model layout".into());
        }
        // The relative-position table: one row per offset (dy, dx).
        let (rh, rw) = (2 * hs - 1, 2 * ws - 1);
        let mut table = vec![0f32; rh * rw * heads];
        for dy in 0..rh {
            for dx in 0..rw {
                let mut v = proj.apply(&[dy as f32 - (hs - 1) as f32, dx as f32 - (ws - 1) as f32]);
                for (norm, lin) in &stages {
                    let mut t = vec![0f32; v.len()];
                    norm.one(&v, &mut t);
                    t.iter_mut().for_each(|x| *x = x.max(0.0));
                    v = lin.apply(&t);
                }
                table[(dy * rw + dx) * heads..][..heads].copy_from_slice(&v);
            }
        }
        let n = hs * ws;
        let mut bias = vec![0f32; heads * n * n];
        for i in 0..n {
            for j in 0..n {
                let dy = i / ws + hs - 1 - j / ws;
                let dx = i % ws + ws - 1 - j % ws;
                for h in 0..heads {
                    bias[(h * n + i) * n + j] = table[(dy * rw + dx) * heads + h];
                }
            }
        }
        Ok(Windows {
            hs,
            ws,
            bias,
            table,
        })
    }

    /// Attend within windows. `qkv` is `w x h` tokens of `3 * DIM`; this half
    /// uses channels `off..off + DIM / 2` of each of q, k and v, and writes
    /// the same channels of `out` (`w x h` tokens of `DIM`).
    fn apply(&self, qkv: &[f32], w: usize, h: usize, off: usize, shifted: bool, out: &mut [f32]) {
        let (hs, ws) = (self.hs, self.ws);
        let n = hs * ws;
        let half = DIM / 2;
        let heads = HEADS / 2;
        // The model pads to whole windows of the larger side.
        let big = SPLIT.1;
        let (ph, pw) = (h.next_multiple_of(big), w.next_multiple_of(big));
        let (sy, sx) = if shifted { (hs / 2, ws / 2) } else { (0, 0) };
        // Region labels of the shifted grid: tokens in one window but from
        // different regions do not see each other.
        let label = |y: usize, x: usize| {
            let r = |v: usize, len: usize, split: usize| {
                if v < len - split {
                    0
                } else if v < len - split / 2 {
                    1
                } else {
                    2
                }
            };
            r(y, ph, hs) * 3 + r(x, pw, ws)
        };
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let (gy, gx) = (ph / hs, pw / ws);
        let results: Vec<(usize, Vec<f32>)> = (0..gy * gx)
            .into_par_iter()
            .map(|win| {
                let (wy, wx) = (win / gx, win % gx);
                // Where each window token comes from in the padded photo.
                let src: Vec<Option<usize>> = (0..n)
                    .map(|i| {
                        let y = (wy * hs + i / ws + sy) % ph;
                        let x = (wx * ws + i % ws + sx) % pw;
                        (y < h && x < w).then_some(y * w + x)
                    })
                    .collect();
                let labels: Vec<usize> = (0..n)
                    .map(|i| label(wy * hs + i / ws, wx * ws + i % ws))
                    .collect();
                let mut res = vec![0f32; n * half];
                let mut q = vec![0f32; n * HEAD_DIM];
                let mut k = vec![0f32; n * HEAD_DIM];
                let mut v = vec![0f32; n * HEAD_DIM];
                let mut att = vec![0f32; n * n];
                let mut o = vec![0f32; n * HEAD_DIM];
                for hd in 0..heads {
                    let ch = off + hd * HEAD_DIM;
                    for (i, s) in src.iter().enumerate() {
                        let row = i * HEAD_DIM..(i + 1) * HEAD_DIM;
                        if let Some(t) = s {
                            let base = t * 3 * DIM + ch;
                            for (d, qv) in q[row.clone()].iter_mut().enumerate() {
                                *qv = qkv[base + d] * scale;
                            }
                            k[row.clone()].copy_from_slice(&qkv[base + DIM..][..HEAD_DIM]);
                            v[row].copy_from_slice(&qkv[base + 2 * DIM..][..HEAD_DIM]);
                        } else {
                            q[row.clone()].fill(0.0);
                            k[row.clone()].fill(0.0);
                            v[row].fill(0.0);
                        }
                    }
                    att.copy_from_slice(&self.bias[hd * n * n..][..n * n]);
                    let qa = ArrayView2::from_shape((n, HEAD_DIM), &q).expect("shape");
                    let ka = ArrayView2::from_shape((n, HEAD_DIM), &k).expect("shape");
                    let mut aa = ArrayViewMut2::from_shape((n, n), &mut att).expect("shape");
                    general_mat_mul(1.0, &qa, &ka.t(), 1.0, &mut aa);
                    for (i, row) in att.chunks_mut(n).enumerate() {
                        if shifted {
                            for (j, a) in row.iter_mut().enumerate() {
                                if labels[i] != labels[j] {
                                    *a -= 100.0;
                                }
                            }
                        }
                        softmax(row);
                    }
                    let pa = ArrayView2::from_shape((n, n), &att).expect("shape");
                    let va = ArrayView2::from_shape((n, HEAD_DIM), &v).expect("shape");
                    let mut oa = ArrayViewMut2::from_shape((n, HEAD_DIM), &mut o).expect("shape");
                    general_mat_mul(1.0, &pa, &va, 0.0, &mut oa);
                    for i in 0..n {
                        res[i * half + hd * HEAD_DIM..][..HEAD_DIM]
                            .copy_from_slice(&o[i * HEAD_DIM..][..HEAD_DIM]);
                    }
                }
                (win, res)
            })
            .collect();
        for (win, res) in results {
            let (wy, wx) = (win / gx, win % gx);
            for i in 0..n {
                let y = (wy * hs + i / ws + sy) % ph;
                let x = (wx * ws + i % ws + sx) % pw;
                if y < h && x < w {
                    out[(y * w + x) * DIM + off..][..half]
                        .copy_from_slice(&res[i * half..][..half]);
                }
            }
        }
    }
}

fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for a in row.iter_mut() {
        *a = fast_exp(*a - max);
    }
    let sum: f32 = row.iter().sum();
    let inv = 1.0 / sum;
    row.iter_mut().for_each(|a| *a *= inv);
}

pub enum Attention {
    /// Window attention in two halves, the second with the windows turned.
    Spatial { halves: [Windows; 2], shifted: bool },
    /// Attention between channels over the whole tile, per head.
    Channel { temperature: Vec<f32> },
}

pub struct Block {
    pub norm1: Norm,
    pub qkv: Linear,
    pub attention: Attention,
    pub dwconv: DwConv,
    pub channel_gate: Gate,
    pub spatial_gate: Gate,
    pub proj: Linear,
    pub norm2: Norm,
    pub fc1: Linear,
    pub sg_norm: Norm,
    pub sg_conv: DwConv,
    pub fc2: Linear,
}

impl Block {
    fn load(wts: &Weights, name: &str, group: usize, index: usize) -> Result<Block, String> {
        let a = |s: &str| format!("{name}.attn.{s}");
        let attention = if index.is_multiple_of(2) {
            // Which spatial blocks shift their windows, as the original code
            // decides it.
            let shifted = if group.is_multiple_of(2) {
                index >= 2 && (index - 2).is_multiple_of(4)
            } else {
                index.is_multiple_of(4)
            };
            Attention::Spatial {
                halves: [
                    Windows::load(wts, &a("attns.0"), SPLIT.0, SPLIT.1)?,
                    Windows::load(wts, &a("attns.1"), SPLIT.1, SPLIT.0)?,
                ],
                shifted,
            }
        } else {
            Attention::Channel {
                temperature: wts.get(&a("temperature"), &[HEADS, 1, 1])?,
            }
        };
        let qkv = Linear::load(wts, &a("qkv"))?;
        let fc1 = Linear::load(wts, &format!("{name}.ffn.fc1"))?;
        let fc2 = Linear::load(wts, &format!("{name}.ffn.fc2"))?;
        if (qkv.cin, qkv.cout, fc1.cout, fc2.cin) != (DIM, 3 * DIM, FFN, FFN / 2) {
            return Err("unexpected model layout".into());
        }
        Ok(Block {
            norm1: Norm::load(wts, &format!("{name}.norm1"), DIM)?,
            qkv,
            attention,
            dwconv: DwConv::load(wts, &a("dwconv.0"), DIM)?.fold_bn(wts, &a("dwconv.1"))?,
            channel_gate: Gate::load(wts, &a("channel_interaction"))?,
            spatial_gate: Gate::load(wts, &a("spatial_interaction"))?,
            proj: Linear::load(wts, &a("proj"))?,
            norm2: Norm::load(wts, &format!("{name}.norm2"), DIM)?,
            fc1,
            sg_norm: Norm::load(wts, &format!("{name}.ffn.sg.norm"), FFN / 2)?,
            sg_conv: DwConv::load(wts, &format!("{name}.ffn.sg.conv"), FFN / 2)?,
            fc2,
        })
    }

    fn run(&self, x: &mut [f32], w: usize, h: usize) {
        let n = w * h;
        let qkv = self.qkv.apply(&self.norm1.apply(x));
        let mut att = vec![0f32; n * DIM];
        match &self.attention {
            Attention::Spatial { halves, shifted } => {
                for (i, half) in halves.iter().enumerate() {
                    half.apply(&qkv, w, h, i * DIM / 2, *shifted, &mut att);
                }
            }
            Attention::Channel { temperature } => channel_attention(&qkv, n, temperature, &mut att),
        }
        let mut conv = self.dwconv.apply(&qkv, 3 * DIM, 2 * DIM, w, h);
        gelu_all(&mut conv);
        let mixed: Vec<f32> = match self.attention {
            Attention::Spatial { .. } => {
                let ch = self.channel_gate.channels(&conv);
                let sp = self.spatial_gate.tokens(&att);
                mix(&att, &ch, &conv, &sp)
            }
            Attention::Channel { .. } => {
                let ch = self.channel_gate.channels(&att);
                let sp = self.spatial_gate.tokens(&conv);
                mix(&conv, &ch, &att, &sp)
            }
        };
        add_into(x, &self.proj.apply(&mixed));

        // The spatial-gate feed-forward layer.
        let mut hidden = self.fc1.apply(&self.norm2.apply(x));
        gelu_all(&mut hidden);
        let half = FFN / 2;
        let mut second = vec![0f32; n * half];
        second
            .par_chunks_mut(half)
            .zip(hidden.par_chunks(FFN))
            .for_each(|(o, t)| self.sg_norm.one(&t[half..], o));
        let gate = self.sg_conv.apply(&second, half, 0, w, h);
        let mut gated = vec![0f32; n * half];
        gated
            .par_chunks_mut(half)
            .zip(hidden.par_chunks(FFN).zip(gate.par_chunks(half)))
            .for_each(|(o, (t, g))| {
                for i in 0..half {
                    o[i] = t[i] * g[i];
                }
            });
        add_into(x, &self.fc2.apply(&gated));
    }
}

/// `a * ch[channel] + b * sp[token]`, token by token.
fn mix(a: &[f32], ch: &[f32], b: &[f32], sp: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; a.len()];
    out.par_chunks_mut(DIM)
        .zip(a.par_chunks(DIM).zip(b.par_chunks(DIM)))
        .zip(sp.par_iter())
        .for_each(|((o, (a, b)), s)| {
            for i in 0..DIM {
                o[i] = a[i] * ch[i] + b[i] * s;
            }
        });
    out
}

fn channel_attention(qkv: &[f32], n: usize, temperature: &[f32], out: &mut [f32]) {
    // Each head: q and k as HEAD_DIM x n, each row scaled to length 1.
    let per_head: Vec<Vec<f32>> = (0..HEADS)
        .into_par_iter()
        .map(|hd| {
            let take = |part: usize| {
                let mut m = vec![0f32; HEAD_DIM * n];
                for t in 0..n {
                    let s = &qkv[t * 3 * DIM + part * DIM + hd * HEAD_DIM..][..HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        m[d * n + t] = s[d];
                    }
                }
                m
            };
            let unit = |mut m: Vec<f32>| {
                for row in m.chunks_mut(n) {
                    let len = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                    row.iter_mut().for_each(|v| *v /= len);
                }
                m
            };
            let (q, k, v) = (unit(take(0)), unit(take(1)), take(2));
            let mut att = vec![0f32; HEAD_DIM * HEAD_DIM];
            let qa = ArrayView2::from_shape((HEAD_DIM, n), &q).expect("shape");
            let ka = ArrayView2::from_shape((HEAD_DIM, n), &k).expect("shape");
            let mut aa = ArrayViewMut2::from_shape((HEAD_DIM, HEAD_DIM), &mut att).expect("shape");
            general_mat_mul(temperature[hd], &qa, &ka.t(), 0.0, &mut aa);
            att.chunks_mut(HEAD_DIM).for_each(softmax);
            let mut o = vec![0f32; HEAD_DIM * n];
            let pa = ArrayView2::from_shape((HEAD_DIM, HEAD_DIM), &att).expect("shape");
            let va = ArrayView2::from_shape((HEAD_DIM, n), &v).expect("shape");
            let mut oa = ArrayViewMut2::from_shape((HEAD_DIM, n), &mut o).expect("shape");
            general_mat_mul(1.0, &pa, &va, 0.0, &mut oa);
            o
        })
        .collect();
    out.par_chunks_mut(DIM).enumerate().for_each(|(t, row)| {
        for (hd, o) in per_head.iter().enumerate() {
            for d in 0..HEAD_DIM {
                row[hd * HEAD_DIM + d] = o[d * n + t];
            }
        }
    });
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    dst.par_chunks_mut(1 << 14)
        .zip(src.par_chunks(1 << 14))
        .for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, s)| *d += s));
}

pub struct Group {
    pub blocks: Vec<Block>,
    pub conv: Conv,
}

pub struct Net {
    pub first: Conv,
    pub before: Norm,
    pub groups: Vec<Group>,
    pub norm: Norm,
    pub after_body: Conv,
    pub before_up: Conv,
    pub up: [Conv; 2],
    pub last: Conv,
}

impl Net {
    pub fn load(w: &Weights) -> Result<Net, String> {
        let first = Conv::load(w, "conv_first")?;
        if (first.cin, first.cout) != (3, DIM) {
            return Err("unexpected model layout".into());
        }
        let mut groups = Vec::new();
        while w.has(&format!("layers.{}.conv.weight", groups.len())) {
            let g = groups.len();
            let mut blocks = Vec::new();
            while w.has(&format!("layers.{g}.blocks.{}.norm1.weight", blocks.len())) {
                let b = blocks.len();
                blocks.push(Block::load(w, &format!("layers.{g}.blocks.{b}"), g, b)?);
            }
            groups.push(Group {
                blocks,
                conv: Conv::load(w, &format!("layers.{g}.conv"))?,
            });
        }
        let up = [Conv::load(w, "upsample.0")?, Conv::load(w, "upsample.2")?];
        let net = Net {
            first,
            before: Norm::load(w, "before_RG.1", DIM)?,
            norm: Norm::load(w, "norm", DIM)?,
            after_body: Conv::load(w, "conv_after_body")?,
            before_up: Conv::load(w, "conv_before_upsample.0")?,
            last: Conv::load(w, "conv_last")?,
            groups,
            up,
        };
        let ok = !net.groups.is_empty()
            && net.before_up.cout == 64
            && net.up.iter().all(|c| c.cin == 64 && c.cout == 256)
            && net.last.cout == 3;
        if !ok {
            return Err("unexpected model layout".into());
        }
        Ok(net)
    }

    /// Run on one `w x h` RGB tile (0..1, row-major), giving the 4x result.
    pub fn run(&self, rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
        let g = Geo { w, h };
        let centred: Vec<f32> = rgb
            .chunks(3)
            .flat_map(|p| [p[0] - MEAN[0], p[1] - MEAN[1], p[2] - MEAN[2]])
            .collect();
        let first = unpad(
            &conv3x3(&pad(&centred, g, 3), 3, g, &self.first, Act::None),
            g,
            DIM,
        );
        let mut x = self.before.apply(&first);
        for group in &self.groups {
            let start = x.clone();
            for block in &group.blocks {
                block.run(&mut x, w, h);
            }
            x = conv_tokens(&x, g, &group.conv, Act::None);
            add_into(&mut x, &start);
        }
        let mut x = conv_tokens(&self.norm.apply(&x), g, &self.after_body, Act::None);
        add_into(&mut x, &first);
        let mut cur = conv3x3(&pad(&x, g, DIM), DIM, g, &self.before_up, Act::Leaky(0.01));
        let mut geo = g;
        for conv in &self.up {
            let t = conv3x3(&cur, 64, geo, conv, Act::None);
            (cur, geo) = shuffle2(&t, geo);
        }
        let out = unpad(&conv3x3(&cur, 64, geo, &self.last, Act::None), geo, 3);
        out.chunks(3)
            .flat_map(|p| [p[0] + MEAN[0], p[1] + MEAN[1], p[2] + MEAN[2]])
            .collect()
    }
}

/// A 3x3 convolution of tokens, giving tokens.
fn conv_tokens(x: &[f32], g: Geo, conv: &Conv, act: Act) -> Vec<f32> {
    unpad(
        &conv3x3(&pad(x, g, conv.cin), conv.cin, g, conv, act),
        g,
        conv.cout,
    )
}

/// The image inside a padded buffer of `c` channels.
fn unpad(src: &[f32], g: Geo, c: usize) -> Vec<f32> {
    let wp = g.wp();
    let mut out = Vec::with_capacity(g.w * g.h * c);
    for y in 0..g.h {
        out.extend_from_slice(&src[((y + 1) * wp + 1) * c..][..g.w * c]);
    }
    out
}

/// PixelShuffle(2) of a padded 256-channel buffer into a padded 64-channel
/// buffer twice the size.
fn shuffle2(src: &[f32], g: Geo) -> (Vec<f32>, Geo) {
    let big = Geo {
        w: 2 * g.w,
        h: 2 * g.h,
    };
    let (wp, bwp) = (g.wp(), big.wp());
    let mut out = vec![0f32; big.pixels() * 64];
    out.par_chunks_mut(bwp * 64)
        .enumerate()
        .for_each(|(by, line)| {
            if by == 0 || by > big.h {
                return;
            }
            let (y, i) = ((by - 1) / 2, (by - 1) % 2);
            for bx in 0..big.w {
                let (x, j) = (bx / 2, bx % 2);
                let s = &src[((y + 1) * wp + x + 1) * 256..][..256];
                let o = &mut line[(bx + 1) * 64..][..64];
                for (c, o) in o.iter_mut().enumerate() {
                    *o = s[c * 4 + i * 2 + j];
                }
            }
        });
    (out, big)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_functions_are_accurate() {
        for i in -8000..=8000 {
            let x = i as f32 / 1000.0;
            assert!((fast_erf(x) - erf(x)).abs() < 5e-7, "erf({x})");
            let y = x * 10.0;
            let (got, want) = (fast_exp(y) as f64, (y as f64).exp());
            assert!(((got - want) / want).abs() < 5e-7, "exp({y})");
        }
        assert!(fast_exp(-200.0) < 1e-37);
    }

    #[test]
    fn erf_is_accurate() {
        for (x, want) in [
            (0.0f32, 0.0f32),
            (0.1, 0.112_462_92),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
        ] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x}) = {}", erf(x));
        }
    }

    #[test]
    fn shuffle_moves_channels_into_place() {
        let g = Geo { w: 1, h: 1 };
        let mut src = vec![0f32; g.pixels() * 256];
        for c in 0..256 {
            src[(g.wp() + 1) * 256 + c] = c as f32;
        }
        let (out, big) = shuffle2(&src, g);
        // Output channel 5 at (i, j) comes from input channel 5 * 4 + i * 2 + j.
        for i in 0..2 {
            for j in 0..2 {
                let at = ((i + 1) * big.wp() + j + 1) * 64 + 5;
                assert_eq!(out[at], (20 + i * 2 + j) as f32);
            }
        }
    }
}
