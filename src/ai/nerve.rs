//! NERVE (Philip Hofmann, Apache-2.0): a 5x5 convolution, residual blocks of
//! two 3x3 convolutions of 64 channels with ReLU between, a 4x pixel shuffle,
//! and the input enlarged bicubically added back. No normalisation and no
//! biases.
//!
//! The 5x5 first layer runs as a 3x3 convolution over 27 channels: each
//! pixel's 3x3 neighbourhood of RGB values (`expand`). Every 5x5 offset is
//! the sum of one neighbourhood offset and one 3x3 kernel offset, so the
//! 5x5 weights map onto the 3x3 kernel exactly and both the processor and
//! the graphics card use their ordinary 3x3 code.

use rayon::prelude::*;

use super::conv::{Act, Conv, Geo, conv3x3};
use super::pth::Weights;

pub(super) const RELU: Act<'static> = Act::Leaky(0.0);

pub(super) struct Net {
    /// The 5x5 first layer as 3x3 over `expand`'s 27 channels.
    pub stem: Conv,
    pub blocks: Vec<[Conv; 2]>,
    /// 64 to 48 channels for the pixel shuffle.
    pub head: Conv,
}

impl Net {
    pub fn load(w: &Weights) -> Result<Net, String> {
        let shape = w.shape("stem.weight")?.to_vec();
        let [64, 3, 5, 5] = shape[..] else {
            return Err("unexpected model layout".into());
        };
        let stem = stem_from_5x5(&w.get("stem.weight", &shape)?);
        let mut blocks = Vec::new();
        while w.has(&format!("blocks.{}.conv1.weight", blocks.len())) {
            let b = blocks.len();
            blocks.push([
                Conv::load(w, &format!("blocks.{b}.conv1"))?,
                Conv::load(w, &format!("blocks.{b}.conv2"))?,
            ]);
        }
        let head = Conv::load(w, "upsampler.0")?;
        let ok = !blocks.is_empty()
            && blocks.iter().flatten().all(|c| c.cin == 64 && c.cout == 64)
            && head.cin == 64
            && head.cout == 48;
        if !ok {
            return Err("unexpected model layout".into());
        }
        Ok(Net { stem, blocks, head })
    }

    /// Run on one `w x h` RGB tile (0..1, row-major), giving the 4x result.
    pub fn run(&self, rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
        let g = Geo { w, h };
        let feat = conv3x3(&expand(rgb, w, h), 27, g, &self.stem, Act::None);
        let mut cur = feat.clone();
        for [c1, c2] in &self.blocks {
            let t = conv3x3(&cur, 64, g, c1, RELU);
            let u = conv3x3(&t, 64, g, c2, Act::None);
            add_into(&mut cur, &u);
        }
        add_into(&mut cur, &feat);
        let last = conv3x3(&cur, 64, g, &self.head, Act::None);
        shuffle(&last, rgb, w, h)
    }
}

/// The 5x5 layer's weights (`[64][3][5][5]`) as a 3x3 convolution over
/// `expand`'s channels.
fn stem_from_5x5(raw: &[f32]) -> Conv {
    let mut sw = vec![0f32; 9 * 27 * 64];
    for co in 0..64 {
        for c in 0..3 {
            for oy in 0..5 {
                for ox in 0..5 {
                    // Offset (dy, dx) in -2..=2 = neighbourhood a + kernel b.
                    let (dy, dx) = (oy as isize - 2, ox as isize - 2);
                    let (by, bx) = (dy.clamp(-1, 1), dx.clamp(-1, 1));
                    let (ay, ax) = (dy - by, dx - bx);
                    let k = ((by + 1) * 3 + bx + 1) as usize;
                    let ci = (((ay + 1) * 3 + ax + 1) * 3) as usize + c;
                    sw[(k * 27 + ci) * 64 + co] = raw[((co * 3 + c) * 5 + oy) * 5 + ox];
                }
            }
        }
    }
    Conv::new(27, 64, sw, vec![0.0; 64])
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    dst.par_chunks_mut(1 << 14)
        .zip(src.par_chunks(1 << 14))
        .for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, s)| *d += s));
}

/// The padded 27-channel map of 3x3 RGB neighbourhoods, including its
/// border ring (the 3x3 convolution reads the ring as real data here).
/// Pixels outside the tile count as zero, like the network's own padding.
pub(super) fn expand(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    let wp = w + 2;
    let mut out = vec![0f32; wp * (h + 2) * 27];
    out.par_chunks_mut(wp * 27)
        .enumerate()
        .for_each(|(py, line)| {
            for px in 0..wp {
                for a in 0..9 {
                    let sy = py as isize - 1 + a / 3 - 1;
                    let sx = px as isize - 1 + a % 3 - 1;
                    if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                        continue;
                    }
                    let s = (sy as usize * w + sx as usize) * 3;
                    line[(px * 9 + a as usize) * 3..][..3].copy_from_slice(&rgb[s..s + 3]);
                }
            }
        });
    out
}

/// PyTorch's bicubic weights (a = -0.75) for a sample `t` past the left
/// neighbour, for neighbours -1, 0, 1, 2.
fn cubic(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// The last layer's 48 channels (padded) to the 4x image: pixel shuffle
/// (channel c * 16 + i * 4 + j goes to sub-pixel (j, i) of colour c) plus the
/// bicubic 4x enlargement of the input (as `F.interpolate(..., "bicubic")`).
pub(super) fn shuffle(cur: &[f32], rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (wp, ow, oh) = (w + 2, w * 4, h * 4);
    // Each output column's four source columns and weights (the same for rows).
    let taps = |n: usize, o: usize| -> ([usize; 4], [f32; 4]) {
        let src = (o as f32 + 0.5) / 4.0 - 0.5;
        let x0 = src.floor();
        let at = |d: isize| (x0 as isize + d).clamp(0, n as isize - 1) as usize;
        ([at(-1), at(0), at(1), at(2)], cubic(src - x0))
    };
    let cols: Vec<_> = (0..ow).map(|ox| taps(w, ox)).collect();
    let mut out = vec![0f32; ow * oh * 3];
    out.par_chunks_mut(ow * 3)
        .enumerate()
        .for_each(|(oy, line)| {
            let (rows, wy) = taps(h, oy);
            // The four source rows blended for this output row.
            let mut mixed = vec![0f32; w * 3];
            for (r, k) in rows.iter().zip(wy) {
                for (m, v) in mixed.iter_mut().zip(&rgb[r * w * 3..(r + 1) * w * 3]) {
                    *m += k * v;
                }
            }
            let (y, i) = (oy / 4, oy % 4);
            for ox in 0..ow {
                let (x, j) = (ox / 4, ox % 4);
                let feat = &cur[((y + 1) * wp + x + 1) * 48..][..48];
                let (cx, wx) = &cols[ox];
                for c in 0..3 {
                    let base: f32 = (0..4).map(|t| wx[t] * mixed[cx[t] * 3 + c]).sum();
                    line[ox * 3 + c] = (feat[c * 16 + i * 4 + j] + base).clamp(0.0, 1.0);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_weights_sum_to_one() {
        for t in [0.0, 0.125, 0.375, 0.5, 0.875] {
            let s: f32 = cubic(t).iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        assert_eq!(cubic(0.0), [0.0, 1.0, 0.0, 0.0]);
    }

    /// The 5x5 layer done through `expand` and a 3x3 convolution must equal
    /// a direct 5x5 convolution with zero padding.
    #[test]
    fn expanded_stem_matches_a_5x5_convolution() {
        let (w, h) = (9, 7);
        let val = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        let rgb: Vec<f32> = (0..w * h * 3).map(val).collect();
        let raw: Vec<f32> = (0..64 * 3 * 25).map(|i| val(i * 7 + 3)).collect();
        let stem = stem_from_5x5(&raw);
        let got = conv3x3(&expand(&rgb, w, h), 27, Geo { w, h }, &stem, Act::None);
        for y in 0..h {
            for x in 0..w {
                for co in 0..64 {
                    let mut s = 0.0;
                    for c in 0..3 {
                        for oy in 0..5 {
                            for ox in 0..5 {
                                let (sy, sx) = (y as isize + oy - 2, x as isize + ox - 2);
                                if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                                    continue;
                                }
                                s += raw[((co * 3 + c) * 5 + oy as usize) * 5 + ox as usize]
                                    * rgb[(sy as usize * w + sx as usize) * 3 + c];
                            }
                        }
                    }
                    let g = got[((y + 1) * (w + 2) + x + 1) * 64 + co];
                    assert!((g - s).abs() < 1e-4, "({x}, {y}, {co}): {g} vs {s}");
                }
            }
        }
    }
}
