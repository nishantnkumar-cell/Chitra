//! Reading PyTorch `.pth` and `.safetensors` weight files without PyTorch.
//!
//! A `.safetensors` file is a little-endian length, a JSON header naming
//! every tensor with its type, shape and byte range, then the raw data.
//!
//! A `.pth` file is an uncompressed zip holding `data.pkl`, a pickle that
//! names every tensor and points at its raw storage, and one `data/<key>`
//! entry of little-endian floats per storage. The pickle is read by a small
//! interpreter that understands only what `torch.save` writes for a plain
//! state dict and builds no objects: tensors become (storage key, offset,
//! shape) and every other class is opaque. Nothing in the file is executed.

use std::collections::HashMap;

/// How a tensor's numbers are stored.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Dtype {
    F32,
    F16,
    Bf16,
}

impl Dtype {
    fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::Bf16 => 2,
        }
    }
}

/// A named tensor's place in the archive: its storage, the element where it
/// starts, its shape and number type.
struct Tensor {
    key: String,
    offset: usize,
    shape: Vec<usize>,
    dtype: Dtype,
}

/// All tensors of a state dict, by name.
pub struct Weights<'a> {
    file: &'a str,
    tensors: HashMap<String, Tensor>,
    storages: HashMap<String, &'a [u8]>,
}

impl<'a> Weights<'a> {
    pub fn parse(file: &'a str, bytes: &'a [u8]) -> Result<Self, String> {
        let mut w = if is_safetensors(bytes) {
            safetensors(file, bytes)?
        } else {
            Self::parse_pth(file, bytes)?
        };
        w.tensors = esrgan_names(std::mem::take(&mut w.tensors));
        Ok(w)
    }

    fn parse_pth(file: &'a str, bytes: &'a [u8]) -> Result<Self, String> {
        let entries = zip_entries(bytes)?;
        let (prefix, pkl) = entries
            .iter()
            .find_map(|(n, d)| n.strip_suffix("data.pkl").map(|p| (p.to_string(), *d)))
            .ok_or_else(|| format!("{file}: not a PyTorch weights file"))?;
        let root = unpickle(pkl).map_err(|e| format!("{file}: {e}"))?;
        let dict = match root {
            V::Dict(items) => {
                // Training checkpoints keep the averaged weights ("params_ema")
                // beside the raw ones; the averaged ones are the ones to use.
                let inner = ["params_ema", "params"].into_iter().find_map(|want| {
                    items.iter().find_map(|(k, v)| match (k, v) {
                        (V::Str(k), V::Dict(_)) if k == want => Some(v),
                        _ => None,
                    })
                });
                match inner {
                    Some(V::Dict(i)) => i.clone(),
                    _ => items,
                }
            }
            _ => return Err(format!("{file}: unexpected contents")),
        };
        let mut tensors = HashMap::new();
        for (k, v) in dict {
            if let (V::Str(name), V::Tensor(t)) = (k, v) {
                tensors.insert(name, t);
            }
        }
        let storages = entries
            .into_iter()
            .filter_map(|(n, d)| {
                n.strip_prefix(&prefix)
                    .and_then(|r| r.strip_prefix("data/"))
                    .map(|k| (k.to_string(), d))
            })
            .collect();
        Ok(Weights {
            file,
            tensors,
            storages,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        self.tensors
            .get(name)
            .map(|t| t.shape.as_slice())
            .ok_or_else(|| format!("{}: {name} missing", self.file))
    }

    /// The tensor's values; fails unless it has exactly `shape`.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("{}: {name} missing", self.file))?;
        if t.shape != shape {
            return Err(format!(
                "{}: {name} is {:?}, expected {shape:?}",
                self.file, t.shape
            ));
        }
        let n: usize = shape.iter().product();
        let size = t.dtype.size();
        // The offset comes from the file: no arithmetic on it may wrap.
        let range = t
            .offset
            .checked_mul(size)
            .zip(t.offset.checked_add(n).and_then(|e| e.checked_mul(size)));
        let data = self
            .storages
            .get(&t.key)
            .zip(range)
            .and_then(|(d, (a, b))| d.get(a..b))
            .ok_or_else(|| format!("{}: data of {name} missing", self.file))?;
        Ok(match t.dtype {
            Dtype::F32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::F16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            Dtype::Bf16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                .collect(),
        })
    }
}

/// Models trained with the original ESRGAN code name their layers by
/// position (`model.0`, `model.1.sub.0.RDB1.conv1.0`, ...); give them the
/// Real-ESRGAN names the networks look for. Other files are left as they are.
fn esrgan_names(tensors: HashMap<String, Tensor>) -> HashMap<String, Tensor> {
    if !tensors.contains_key("model.0.weight") || tensors.contains_key("conv_first.weight") {
        return tensors;
    }
    // The trunk's closing convolution is the `sub` entry with the highest number.
    let body = tensors
        .keys()
        .filter_map(|k| k.strip_prefix("model.1.sub.")?.strip_suffix(".weight"))
        .filter_map(|n| n.parse::<usize>().ok())
        .max();
    tensors
        .into_iter()
        .map(|(k, t)| {
            let (stem, kind) = match k.rsplit_once('.') {
                Some((s, w)) if w == "weight" || w == "bias" => (s, w),
                _ => return (k, t),
            };
            let name = match stem {
                "model.0" => "conv_first".to_string(),
                "model.3" => "conv_up1".to_string(),
                "model.6" => "conv_up2".to_string(),
                "model.8" => "conv_hr".to_string(),
                "model.10" => "conv_last".to_string(),
                _ => match stem.strip_prefix("model.1.sub.") {
                    Some(n) if n.parse::<usize>().ok() == body => "conv_body".to_string(),
                    // `<b>.RDB<r>.conv<i>.0`
                    Some(rest) => match rest.strip_suffix(".0").map(|r| r.split('.')) {
                        Some(mut p) => match (p.next(), p.next(), p.next(), p.next()) {
                            (Some(b), Some(r), Some(c), None) => {
                                format!("body.{b}.{}.{c}", r.to_lowercase())
                            }
                            _ => return (k, t),
                        },
                        None => return (k, t),
                    },
                    None => return (k, t),
                },
            };
            (format!("{name}.{kind}"), t)
        })
        .collect()
}

// ----- safetensors ----------------------------------------------------------------

/// A header length, then a JSON object.
fn is_safetensors(b: &[u8]) -> bool {
    b.len() > 9 && b[8] == b'{'
}

fn safetensors<'a>(file: &'a str, b: &'a [u8]) -> Result<Weights<'a>, String> {
    let bad = |why: &str| format!("{file}: {why}");
    let len = u64::from_le_bytes(b[..8].try_into().map_err(|_| bad("truncated"))?);
    // Real headers are a few hundred kilobytes at most.
    let len = usize::try_from(len)
        .ok()
        .filter(|&n| n <= 16 << 20)
        .ok_or_else(|| bad("header too large"))?;
    let head = b.get(8..8 + len).ok_or_else(|| bad("truncated"))?;
    let head = std::str::from_utf8(head).map_err(|_| bad("header is not text"))?;
    let root = crate::json::parse(head).map_err(|e| bad(&e))?;
    let crate::json::Value::Object(members) = root else {
        return Err(bad("header is not an object"));
    };
    let data = &b[8 + len..];
    let mut tensors = HashMap::new();
    for (name, v) in members {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match v.get("dtype").and_then(|d| d.as_str()) {
            Some("F32") => Dtype::F32,
            Some("F16") => Dtype::F16,
            Some("BF16") => Dtype::Bf16,
            // Integer buffers (index tables, counters) are never read.
            Some("I64" | "I32" | "I16" | "I8" | "U8" | "BOOL") => continue,
            _ => return Err(bad(&format!("{name} has an unsupported number type"))),
        };
        let num = |x: &crate::json::Value| {
            x.as_f64()
                .filter(|n| *n >= 0.0 && n.fract() == 0.0 && *n < 1e15)
                .map(|n| n as usize)
        };
        let shape: Option<Vec<usize>> = v
            .get("shape")
            .map(|s| s.as_array().iter().map(num).collect())
            .unwrap_or(None);
        let offsets: Option<Vec<usize>> = v
            .get("data_offsets")
            .map(|s| s.as_array().iter().map(num).collect())
            .unwrap_or(None);
        let (Some(shape), Some([start, end])) = (shape, offsets.as_deref()) else {
            return Err(bad(&format!("{name} is malformed")));
        };
        let count = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|n| n.checked_mul(dtype.size()));
        if *start % dtype.size() != 0 || Some(end.wrapping_sub(*start)) != count || end < start {
            return Err(bad(&format!("{name} has the wrong size")));
        }
        tensors.insert(
            name,
            Tensor {
                key: String::new(),
                offset: start / dtype.size(),
                shape,
                dtype,
            },
        );
    }
    Ok(Weights {
        file,
        tensors,
        storages: HashMap::from([(String::new(), data)]),
    })
}

/// IEEE half precision to single.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        // Subnormal: value is man * 2^-24.
        (0, m) => {
            let v = m as f32 * f32::powi(2.0, -24);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

// ----- zip --------------------------------------------------------------------

fn u16_at(b: &[u8], i: usize) -> Result<usize, String> {
    b.get(i..i + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
        .ok_or_else(|| "model file is truncated".to_string())
}

fn u32_at(b: &[u8], i: usize) -> Result<usize, String> {
    b.get(i..i + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
        .ok_or_else(|| "model file is truncated".to_string())
}

/// The entries of an uncompressed zip, by name.
fn zip_entries(b: &[u8]) -> Result<Vec<(String, &[u8])>, String> {
    let bad = || "model file is not a PyTorch archive".to_string();
    let eocd = (0..b.len().saturating_sub(21))
        .rev()
        .take(70_000)
        .find(|&i| b[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(bad)?;
    let count = u16_at(b, eocd + 10)?;
    let mut p = u32_at(b, eocd + 16)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if b.get(p..p + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(bad());
        }
        let method = u16_at(b, p + 10)?;
        let size = u32_at(b, p + 20)?;
        let name_len = u16_at(b, p + 28)?;
        let extra_len = u16_at(b, p + 30)?;
        let comment_len = u16_at(b, p + 32)?;
        let local = u32_at(b, p + 42)?;
        let name = b.get(p + 46..p + 46 + name_len).ok_or_else(bad)?;
        let name = String::from_utf8_lossy(name).into_owned();
        p += 46 + name_len + extra_len + comment_len;
        if method != 0 {
            return Err(bad());
        }
        if b.get(local..local + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(bad());
        }
        let start = local + 30 + u16_at(b, local + 26)? + u16_at(b, local + 28)?;
        let data = b.get(start..start + size).ok_or_else(bad)?;
        out.push((name, data));
    }
    Ok(out)
}

// ----- pickle -----------------------------------------------------------------

#[derive(Clone)]
enum V {
    Mark,
    None,
    Int(i64),
    Float,
    Str(String),
    Tuple(Vec<V>),
    List(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String),
    Persistent(Vec<V>),
    Tensor(Tensor),
    Opaque,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Tensor {
            key: self.key.clone(),
            offset: self.offset,
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let s = self
            .b
            .get(self.p..self.p + n)
            .ok_or("pickle is truncated")?;
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<usize, String> {
        Ok(self.take(1)?[0] as usize)
    }
    fn u16(&mut self) -> Result<usize, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]) as usize)
    }
    fn u32(&mut self) -> Result<usize, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    }
    fn line(&mut self) -> Result<String, String> {
        let rest = self.b.get(self.p..).ok_or("pickle is truncated")?;
        let n = rest
            .iter()
            .position(|&c| c == b'\n')
            .ok_or("pickle is truncated")?;
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.p += n + 1;
        Ok(s)
    }
    fn text(&mut self, n: usize) -> Result<V, String> {
        Ok(V::Str(String::from_utf8_lossy(self.take(n)?).into_owned()))
    }
}

fn pop(stack: &mut Vec<V>) -> Result<V, String> {
    stack
        .pop()
        .ok_or_else(|| "pickle stack underflow".to_string())
}

fn pop_mark(stack: &mut Vec<V>) -> Result<Vec<V>, String> {
    let at = stack
        .iter()
        .rposition(|v| matches!(v, V::Mark))
        .ok_or("pickle mark missing")?;
    let items = stack.split_off(at + 1);
    stack.pop();
    Ok(items)
}

fn as_int(v: &V) -> Option<usize> {
    match v {
        V::Int(i) if *i >= 0 => Some(*i as usize),
        _ => None,
    }
}

/// What `callable(*args)` stands for. Only tensors and ordered dicts matter.
fn reduce(callable: V, args: V) -> V {
    let (V::Global(name), V::Tuple(args)) = (callable, args) else {
        return V::Opaque;
    };
    match name.as_str() {
        "collections OrderedDict" => V::Dict(Vec::new()),
        "torch._utils _rebuild_tensor_v2" => {
            let (Some(V::Persistent(pid)), Some(off), Some(V::Tuple(shape))) =
                (args.first(), args.get(1).and_then(as_int), args.get(2))
            else {
                return V::Opaque;
            };
            let Some(V::Str(key)) = pid.get(2) else {
                return V::Opaque;
            };
            let dtype = match pid.get(1) {
                Some(V::Global(g)) if g == "torch HalfStorage" => Dtype::F16,
                Some(V::Global(g)) if g == "torch BFloat16Storage" => Dtype::Bf16,
                _ => Dtype::F32,
            };
            let shape: Option<Vec<usize>> = shape.iter().map(as_int).collect();
            match shape {
                Some(shape) => V::Tensor(Tensor {
                    key: key.clone(),
                    offset: off,
                    shape,
                    dtype,
                }),
                None => V::Opaque,
            }
        }
        _ => V::Opaque,
    }
}

fn unpickle(b: &[u8]) -> Result<V, String> {
    let mut r = Reader { b, p: 0 };
    let mut stack: Vec<V> = Vec::new();
    let mut memo: HashMap<usize, V> = HashMap::new();
    loop {
        let op = r.take(1)?[0];
        match op {
            0x80 => {
                r.u8()?;
            }
            0x95 => {
                r.take(8)?;
            }
            b'.' => return pop(&mut stack),
            b'(' => stack.push(V::Mark),
            b'N' => stack.push(V::None),
            0x88 => stack.push(V::Int(1)),
            0x89 => stack.push(V::Int(0)),
            b'K' => {
                let v = r.u8()?;
                stack.push(V::Int(v as i64));
            }
            b'M' => {
                let v = r.u16()?;
                stack.push(V::Int(v as i64));
            }
            b'J' => {
                let v = r.u32()? as u32 as i32;
                stack.push(V::Int(v as i64));
            }
            0x8a => {
                let n = r.u8()?;
                let s = r.take(n)?;
                let mut v: i64 = 0;
                for (i, &byte) in s.iter().enumerate().take(8) {
                    v |= (byte as i64) << (8 * i);
                }
                if n > 0 && n < 8 && s[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(V::Int(v));
            }
            b'G' => {
                r.take(8)?;
                stack.push(V::Float);
            }
            b'X' => {
                let n = r.u32()?;
                let v = r.text(n)?;
                stack.push(v);
            }
            0x8c => {
                let n = r.u8()?;
                let v = r.text(n)?;
                stack.push(v);
            }
            b'c' => {
                let module = r.line()?;
                let name = r.line()?;
                stack.push(V::Global(format!("{module} {name}")));
            }
            b'}' => stack.push(V::Dict(Vec::new())),
            b']' => stack.push(V::List(Vec::new())),
            b')' => stack.push(V::Tuple(Vec::new())),
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(V::Tuple(items));
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                if stack.len() < n {
                    return Err("pickle stack underflow".into());
                }
                let items = stack.split_off(stack.len() - n);
                stack.push(V::Tuple(items));
            }
            b'q' => {
                let i = r.u8()?;
                memo.insert(i, stack.last().cloned().ok_or("pickle stack underflow")?);
            }
            b'r' => {
                let i = r.u32()?;
                memo.insert(i, stack.last().cloned().ok_or("pickle stack underflow")?);
            }
            0x94 => {
                let i = memo.len();
                memo.insert(i, stack.last().cloned().ok_or("pickle stack underflow")?);
            }
            b'h' | b'j' => {
                let i = if op == b'h' { r.u8()? } else { r.u32()? };
                stack.push(memo.get(&i).cloned().ok_or("pickle memo missing")?);
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                stack.push(match pid {
                    V::Tuple(t) => V::Persistent(t),
                    _ => V::Opaque,
                });
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(reduce(callable, args));
            }
            b'b' => {
                pop(&mut stack)?;
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                if let Some(V::Dict(d)) = stack.last_mut() {
                    d.push((k, v));
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                if let Some(V::Dict(d)) = stack.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        d.push((k, v));
                    }
                }
            }
            b'a' => {
                let v = pop(&mut stack)?;
                if let Some(V::List(l)) = stack.last_mut() {
                    l.push(v);
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                if let Some(V::List(l)) = stack.last_mut() {
                    l.extend(items);
                }
            }
            _ => return Err(format!("unsupported pickle operation 0x{op:02x}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn safetensors_file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn reads_safetensors_in_every_number_type() {
        let mut data = Vec::new();
        for v in [1.5f32, -2.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        // 1.5 and -2.0 as half and bfloat16.
        for h in [0x3e00u16, 0xc000, 0x3fc0, 0xc000] {
            data.extend_from_slice(&h.to_le_bytes());
        }
        let head = r#"{"__metadata__":{"x":"y"},
            "a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
            "b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},
            "c":{"dtype":"BF16","shape":[2,1],"data_offsets":[12,16]}}"#;
        let file = safetensors_file(head, &data);
        let w = Weights::parse("t", &file).unwrap();
        assert_eq!(w.get("a", &[2]).unwrap(), [1.5, -2.0]);
        assert_eq!(w.get("b", &[2]).unwrap(), [1.5, -2.0]);
        assert_eq!(w.get("c", &[2, 1]).unwrap(), [1.5, -2.0]);
        assert!(w.get("a", &[1, 2]).is_err());
    }

    #[test]
    fn refuses_safetensors_with_bad_ranges() {
        for head in [
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#,
            r#"{"a":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#,
        ] {
            assert!(Weights::parse("t", &safetensors_file(head, &[0; 8])).is_err());
        }
        // Integer buffers (DAT's index tables) are skipped, not refused.
        let head = r#"{"i":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#;
        assert!(
            !Weights::parse("t", &safetensors_file(head, &[0; 8]))
                .unwrap()
                .has("i")
        );
        // In range by the header but past the end of the data.
        let head = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let file = safetensors_file(head, &[0; 8]);
        assert!(Weights::parse("t", &file).unwrap().get("a", &[4]).is_err());
    }

    #[test]
    fn half_precision_converts_exactly() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), f32::powi(2.0, -24));
        assert_eq!(f16_to_f32(0x8001), -f32::powi(2.0, -24));
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn renames_original_esrgan_layers() {
        let names = [
            "model.0.weight",
            "model.1.sub.0.RDB1.conv1.0.weight",
            "model.1.sub.22.RDB3.conv5.0.bias",
            "model.1.sub.23.weight",
            "model.3.bias",
            "model.6.weight",
            "model.8.weight",
            "model.10.bias",
        ];
        let tensors = names
            .iter()
            .map(|n| {
                let t = Tensor {
                    key: String::new(),
                    offset: 0,
                    shape: vec![],
                    dtype: Dtype::F32,
                };
                (n.to_string(), t)
            })
            .collect();
        let mut got: Vec<String> = esrgan_names(tensors).into_keys().collect();
        got.sort();
        let mut want = [
            "conv_first.weight",
            "body.0.rdb1.conv1.weight",
            "body.22.rdb3.conv5.bias",
            "conv_body.weight",
            "conv_up1.bias",
            "conv_up2.weight",
            "conv_hr.weight",
            "conv_last.bias",
        ];
        want.sort();
        assert_eq!(got, want);
    }

    /// A pickle as `torch.save({"params": OrderedDict(w=tensor)})` writes it.
    #[test]
    fn reads_a_torch_state_dict() {
        let mut p = vec![0x80, 2, b'}', b'q', 0];
        let s = |p: &mut Vec<u8>, t: &str| {
            p.push(b'X');
            p.extend_from_slice(&(t.len() as u32).to_le_bytes());
            p.extend_from_slice(t.as_bytes());
        };
        s(&mut p, "params");
        p.extend_from_slice(b"ccollections\nOrderedDict\nq\x01)R(");
        s(&mut p, "w");
        p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        s(&mut p, "storage");
        p.extend_from_slice(b"ctorch\nFloatStorage\n");
        s(&mut p, "7");
        s(&mut p, "cpu");
        p.extend_from_slice(b"K\x06tQK\x02K\x02K\x02\x86K\x02K\x01\x86\x89h\x01)Rtq\x02Ru");
        p.extend_from_slice(b"s.");
        let V::Dict(top) = unpickle(&p).unwrap() else {
            panic!("not a dict")
        };
        let V::Dict(inner) = &top[0].1 else {
            panic!("no inner dict")
        };
        let V::Tensor(t) = &inner[0].1 else {
            panic!("no tensor")
        };
        assert_eq!(
            (t.key.as_str(), t.offset, t.shape.as_slice()),
            ("7", 2, &[2, 2][..])
        );
    }

    #[test]
    fn refuses_unknown_operations() {
        // Calls to anything but the tensor and dict builders stay inert.
        let call = unpickle(b"\x80\x02cos\nsystem\n(X\x02\x00\x00\x00lstR.").unwrap();
        assert!(matches!(call, V::Opaque));
        assert!(unpickle(b"\x80\x02\xff.").is_err());
    }
}
