// Compute shaders for the DAT face models on the graphics card; see dat.rs.
// Tokens are stored row-major (`n x stride` floats, a token's channels
// together), as on the processor. All weights are in one read-only buffer.

struct Params {
    v: array<vec4<u32>, 4>,
}

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<storage, read> wts: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;

fn p(i: u32) -> u32 {
    return pr.v[i / 4u][i % 4u];
}

fn pf(i: u32) -> f32 {
    return bitcast<f32>(p(i));
}

// erf as a rational function (as `fast_erf` on the processor).
fn erf(v: f32) -> f32 {
    let x = clamp(v, -4.0, 4.0);
    let x2 = x * x;
    var q = -2.7261423e-10;
    q = q * x2 + 2.7706814e-08;
    q = q * x2 - 2.101024e-06;
    q = q * x2 - 5.6925064e-05;
    q = q * x2 - 7.3499063e-04;
    q = q * x2 - 2.9546e-03;
    q = q * x2 - 1.6096033e-02;
    var r = -1.4566072e-05;
    r = r * x2 - 2.1337406e-04;
    r = r * x2 - 1.682827e-03;
    r = r * x2 - 7.3733293e-03;
    r = r * x2 - 1.4264739e-02;
    return x * q / r;
}

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf(x * 0.70710678));
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

// ----- fully connected layer ------------------------------------------------------
// Params: n, cin, cout, src, src_stride, dst, dst_stride, w (cin x cout),
// b, act (0 none, 1 GELU), accumulate (add to dst).
// A workgroup makes 64 tokens x 64 outputs, 4 x 4 per thread, taking the
// inputs 16 at a time through workgroup memory.

var<workgroup> la: array<f32, 1024>; // [16][64]: k, token
var<workgroup> lb: array<f32, 1024>; // [16][64]: k, output

@compute @workgroup_size(16, 16, 1)
fn linear(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let n = p(0u);
    let cin = p(1u);
    let cout = p(2u);
    let src = p(3u);
    let ss = p(4u);
    let dst = p(5u);
    let ds = p(6u);
    let wo = p(7u);
    let bo = p(8u);
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) {
        acc[i] = 0.0;
    }
    for (var k0 = 0u; k0 < cin; k0 += 16u) {
        for (var e = 0u; e < 4u; e++) {
            let idx = li + e * 256u;
            // Inputs: 64 tokens x 16 k, read along k.
            let r = idx / 16u;
            let k = idx % 16u;
            var a = 0.0;
            if (row0 + r < n && k0 + k < cin) {
                a = arena[src + (row0 + r) * ss + k0 + k];
            }
            la[k * 64u + r] = a;
            // Weights: 16 k x 64 outputs, read along the outputs.
            let kk = idx / 64u;
            let c = idx % 64u;
            var b = 0.0;
            if (k0 + kk < cin && col0 + c < cout) {
                b = wts[wo + (k0 + kk) * cout + col0 + c];
            }
            lb[kk * 64u + c] = b;
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k++) {
            var av: array<f32, 4>;
            var bv: array<f32, 4>;
            for (var i = 0u; i < 4u; i++) {
                av[i] = la[k * 64u + lid.y * 4u + i];
                bv[i] = lb[k * 64u + lid.x * 4u + i];
            }
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acc[i * 4u + j] += av[i] * bv[j];
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + lid.y * 4u + i;
        if (r >= n) {
            continue;
        }
        for (var j = 0u; j < 4u; j++) {
            let c = col0 + lid.x * 4u + j;
            if (c >= cout) {
                continue;
            }
            var v = acc[i * 4u + j] + wts[bo + c];
            if (p(9u) == 1u) {
                v = gelu(v);
            }
            let at = dst + r * ds + c;
            if (p(10u) == 1u) {
                arena[at] += v;
            } else {
                arena[at] = v;
            }
        }
    }
}

// ----- LayerNorm ------------------------------------------------------------------
// Params: n, c, src, src_stride, dst, dst_stride, gamma, beta.

@compute @workgroup_size(64, 1, 1)
fn layer_norm(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let t = gid.x + gid.y * nw.x * 64u;
    if (t >= p(0u)) {
        return;
    }
    let c = p(1u);
    let s = p(2u) + t * p(3u);
    let d = p(4u) + t * p(5u);
    var mean = 0.0;
    for (var i = 0u; i < c; i++) {
        mean += arena[s + i];
    }
    mean /= f32(c);
    var var_ = 0.0;
    for (var i = 0u; i < c; i++) {
        let x = arena[s + i] - mean;
        var_ += x * x;
    }
    let inv = inverseSqrt(var_ / f32(c) + 1e-5);
    for (var i = 0u; i < c; i++) {
        arena[d + i] = (arena[s + i] - mean) * inv * wts[p(6u) + i] + wts[p(7u) + i];
    }
}

// ----- depthwise 3x3 convolution -------------------------------------------------
// Params: w, h, c, src, src_stride, dst, dst_stride, weights ([9][c]), bias,
// act (0 none, 1 GELU). Grid: x channels, y column, z row.

@compute @workgroup_size(64, 1, 1)
fn dwconv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p(0u);
    let h = p(1u);
    let c = p(2u);
    let ch = gid.x;
    let x = gid.y;
    let y = gid.z;
    if (ch >= c) {
        return;
    }
    var v = wts[p(8u) + ch];
    for (var ky = 0u; ky < 3u; ky++) {
        let sy = i32(y) + i32(ky) - 1;
        if (sy < 0 || sy >= i32(h)) {
            continue;
        }
        for (var kx = 0u; kx < 3u; kx++) {
            let sx = i32(x) + i32(kx) - 1;
            if (sx < 0 || sx >= i32(w)) {
                continue;
            }
            let t = u32(sy) * w + u32(sx);
            v += arena[p(3u) + t * p(4u) + ch] * wts[p(7u) + (ky * 3u + kx) * c + ch];
        }
    }
    if (p(9u) == 1u) {
        v = gelu(v);
    }
    arena[p(5u) + (y * w + x) * p(6u) + ch] = v;
}

// ----- window attention ----------------------------------------------------------
// Params: w, h, padded h, padded w, window h, window w, channel offset,
// shifted, qkv (stride 540), out (stride 180), position table ([dy][dx][3]),
// scale (f32 bits). Grid: x window, y head (3), z query block.
// One thread per query, with a running softmax; keys and values come 64 at
// a time through workgroup memory.

const HD: u32 = 30u;

var<workgroup> wk: array<f32, 1920>; // [64][30]
var<workgroup> wv: array<f32, 1920>;
var<workgroup> wpos: array<u32, 64>; // row << 16 | column, in the window
var<workgroup> wlab: array<u32, 64>;

fn region(v: u32, len: u32, split: u32) -> u32 {
    if (v < len - split) {
        return 0u;
    }
    if (v < len - split / 2u) {
        return 1u;
    }
    return 2u;
}

@compute @workgroup_size(64, 1, 1)
fn window_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let w = p(0u);
    let h = p(1u);
    let ph = p(2u);
    let pw = p(3u);
    let hs = p(4u);
    let ws = p(5u);
    let ch = p(6u) + wg.y * HD;
    let shifted = p(7u) == 1u;
    let qkv = p(8u);
    let out = p(9u);
    let table = p(10u);
    let scale = pf(11u);
    let n = hs * ws;
    let gx = pw / ws;
    let wy = wg.x / gx;
    let wx = wg.x % gx;
    var sy = 0u;
    var sx = 0u;
    if (shifted) {
        sy = hs / 2u;
        sx = ws / 2u;
    }

    // This thread's query.
    let qi = wg.z * 64u + li;
    let qr = qi / ws;
    let qc = qi % ws;
    let qy = (wy * hs + qr + sy) % ph;
    let qx = (wx * ws + qc + sx) % pw;
    let inside = qi < n && qy < h && qx < w;
    var q: array<f32, 30>;
    for (var d = 0u; d < HD; d++) {
        q[d] = 0.0;
        if (inside) {
            q[d] = arena[qkv + (qy * w + qx) * 540u + ch + d] * scale;
        }
    }
    let qlab = region(wy * hs + qr, ph, hs) * 3u + region(wx * ws + qc, pw, ws);
    var m = -1e30;
    var l = 0.0;
    var acc: array<f32, 30>;
    for (var d = 0u; d < HD; d++) {
        acc[d] = 0.0;
    }
    let rw = 2u * ws - 1u;
    for (var j0 = 0u; j0 < n; j0 += 64u) {
        // Load 64 keys and values.
        let j = j0 + li;
        let kr = j / ws;
        let kc = j % ws;
        let ky = (wy * hs + kr + sy) % ph;
        let kx = (wx * ws + kc + sx) % pw;
        let kin = j < n && ky < h && kx < w;
        for (var d = 0u; d < HD; d++) {
            var kv = 0.0;
            var vv = 0.0;
            if (kin) {
                let base = qkv + (ky * w + kx) * 540u + ch + d;
                kv = arena[base + 180u];
                vv = arena[base + 360u];
            }
            wk[li * HD + d] = kv;
            wv[li * HD + d] = vv;
        }
        wpos[li] = (kr << 16u) | kc;
        wlab[li] = region(wy * hs + kr, ph, hs) * 3u + region(wx * ws + kc, pw, ws);
        workgroupBarrier();
        let count = min(64u, n - j0);
        for (var t = 0u; t < count; t++) {
            var s = 0.0;
            for (var d = 0u; d < HD; d++) {
                s += q[d] * wk[t * HD + d];
            }
            let kr2 = wpos[t] >> 16u;
            let kc2 = wpos[t] & 0xffffu;
            let dy = qr + hs - 1u - kr2;
            let dx = qc + ws - 1u - kc2;
            s += wts[table + (dy * rw + dx) * 3u + wg.y];
            if (shifted && wlab[t] != qlab) {
                s -= 100.0;
            }
            let mn = max(m, s);
            let corr = exp(m - mn);
            let e = exp(s - mn);
            l = l * corr + e;
            for (var d = 0u; d < HD; d++) {
                acc[d] = acc[d] * corr + e * wv[t * HD + d];
            }
            m = mn;
        }
        workgroupBarrier();
    }
    if (inside) {
        let o = out + (qy * w + qx) * 180u + ch;
        for (var d = 0u; d < HD; d++) {
            arena[o + d] = acc[d] / l;
        }
    }
}

// ----- sums over all tokens -------------------------------------------------------
// Params: n, src, src_stride, dst, square (1: sum of squares), scale.
// One workgroup per channel (x).

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn column_sum(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = p(0u);
    let c = wg.x;
    var s = 0.0;
    for (var t = li; t < n; t += 256u) {
        let v = arena[p(1u) + t * p(2u) + c];
        if (p(4u) == 1u) {
            s += v * v;
        } else {
            s += v;
        }
    }
    red[li] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
        if (li < k) {
            red[li] += red[li + k];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        arena[p(3u) + c] = red[0] * pf(5u);
    }
}

// ----- channel attention ----------------------------------------------------------
// gram: params n, qkv (stride 540), dst (6 x 30 x 30). One workgroup per
// (head, d1, d2) as x.

@compute @workgroup_size(256, 1, 1)
fn gram(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = p(0u);
    let hd = wg.x / 900u;
    let d1 = (wg.x / 30u) % 30u;
    let d2 = wg.x % 30u;
    let qc = hd * HD + d1;
    let kc = 180u + hd * HD + d2;
    var s = 0.0;
    for (var t = li; t < n; t += 256u) {
        let b = p(1u) + t * 540u;
        s += arena[b + qc] * arena[b + kc];
    }
    red[li] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
        if (li < k) {
            red[li] += red[li + k];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        arena[p(2u) + wg.x] = red[0];
    }
}

// Scale the 6 x 30 x 30 products by the row lengths and temperature, then
// softmax each row. Params: gram, sums of squares (360: q then k),
// temperature (6). One thread per row (180).
@compute @workgroup_size(64, 1, 1)
fn channel_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= 180u) {
        return;
    }
    let hd = row / 30u;
    let nq = max(sqrt(arena[p(1u) + row]), 1e-12);
    let base = p(0u) + row * 30u;
    var m = -1e30;
    for (var j = 0u; j < 30u; j++) {
        let nk = max(sqrt(arena[p(1u) + 180u + hd * HD + j]), 1e-12);
        let v = arena[base + j] / (nq * nk) * wts[p(2u) + hd];
        arena[base + j] = v;
        m = max(m, v);
    }
    var s = 0.0;
    for (var j = 0u; j < 30u; j++) {
        let e = exp(arena[base + j] - m);
        arena[base + j] = e;
        s += e;
    }
    for (var j = 0u; j < 30u; j++) {
        arena[base + j] /= s;
    }
}

// out[t][hd * 30 + d1] = sum over d2 of att[hd][d1][d2] * v[t][hd * 30 + d2].
// Params: w, att, qkv (stride 540), out (stride 180). Grid: x channel,
// y column, z row.
@compute @workgroup_size(64, 1, 1)
fn channel_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= 180u) {
        return;
    }
    let t = gid.z * p(0u) + gid.y;
    let hd = c / 30u;
    let a = p(1u) + c * 30u;
    let v = p(2u) + t * 540u + 360u + hd * HD;
    var s = 0.0;
    for (var d = 0u; d < HD; d++) {
        s += arena[a + d] * arena[v + d];
    }
    arena[p(3u) + t * 180u + c] = s;
}

// ----- the gates beside each attention -------------------------------------------
// One value per channel from the token mean: params mean (180), w1, b1, mid,
// w2, b2, dst (180). A single workgroup.

var<workgroup> gmid: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn channel_gate(@builtin(local_invocation_index) li: u32) {
    let mid = p(3u);
    if (li < mid) {
        var s = wts[p(2u) + li];
        for (var i = 0u; i < 180u; i++) {
            s += arena[p(0u) + i] * wts[p(1u) + i * mid + li];
        }
        gmid[li] = gelu(s);
    }
    workgroupBarrier();
    for (var c = li; c < 180u; c += 64u) {
        var s = wts[p(5u) + c];
        for (var i = 0u; i < mid; i++) {
            s += gmid[i] * wts[p(4u) + i * 180u + c];
        }
        arena[p(6u) + c] = sigmoid(s);
    }
}

// One value per token: params n, src (stride 180), w1, b1, mid, w2, b2, dst.
@compute @workgroup_size(64, 1, 1)
fn spatial_gate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let t = gid.x + gid.y * nw.x * 64u;
    if (t >= p(0u)) {
        return;
    }
    let mid = p(4u);
    let src = p(1u) + t * 180u;
    var out = wts[p(6u)];
    for (var j = 0u; j < mid; j++) {
        var s = wts[p(3u) + j];
        for (var i = 0u; i < 180u; i++) {
            s += arena[src + i] * wts[p(2u) + i * mid + j];
        }
        out += gelu(s) * wts[p(5u) + j];
    }
    arena[p(7u) + t] = sigmoid(out);
}

// dst = a * channel_gate + b * token_gate, all stride 180. Params: w, a, b,
// channel gate, token gate, dst. Grid: x channel, y column, z row.
@compute @workgroup_size(64, 1, 1)
fn gate_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= 180u) {
        return;
    }
    let t = gid.z * p(0u) + gid.y;
    let i = t * 180u + c;
    arena[p(5u) + i] = arena[p(1u) + i] * arena[p(3u) + c] + arena[p(2u) + i] * arena[p(4u) + t];
}

// dst[t][c] = a[t][c] * b[t][c]. Params: w, c, a, a_stride, b, b_stride,
// dst, dst_stride. Grid: x channel, y column, z row.
@compute @workgroup_size(64, 1, 1)
fn multiply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p(1u)) {
        return;
    }
    let t = gid.z * p(0u) + gid.y;
    arena[p(6u) + t * p(7u) + c] = arena[p(2u) + t * p(3u) + c] * arena[p(4u) + t * p(5u) + c];
}

// ----- moving maps ----------------------------------------------------------------
// dst = src (+ add), between token maps and padded maps. Params: w, h, c,
// src, src_stride, src_padded, dst, dst_stride, dst_padded, add,
// add_stride, add_padded, use_add. Grid: x channel, y column, z row.

fn at(base: u32, stride: u32, padded: u32, x: u32, y: u32) -> u32 {
    if (padded == 1u) {
        return base + ((y + 1u) * (p(0u) + 2u) + x + 1u) * stride;
    }
    return base + (y * p(0u) + x) * stride;
}

@compute @workgroup_size(64, 1, 1)
fn transfer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p(2u)) {
        return;
    }
    let x = gid.y;
    let y = gid.z;
    var v = arena[at(p(3u), p(4u), p(5u), x, y) + c];
    if (p(12u) == 1u) {
        v += arena[at(p(9u), p(10u), p(11u), x, y) + c];
    }
    arena[at(p(6u), p(7u), p(8u), x, y) + c] = v;
}

// PixelShuffle(2): a padded `w x h` map of 256 channels into a padded
// 2w x 2h map of 64. Params: w, h, src, dst. Grid: x channel, y column,
// z row (of the output).
@compute @workgroup_size(64, 1, 1)
fn shuffle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let bx = gid.y;
    let by = gid.z;
    let w = p(0u);
    let x = bx / 2u;
    let y = by / 2u;
    let k = c * 4u + (by % 2u) * 2u + bx % 2u;
    let s = p(2u) + ((y + 1u) * (w + 2u) + x + 1u) * 256u + k;
    arena[p(3u) + ((by + 1u) * (2u * w + 2u) + bx + 1u) * 64u + c] = arena[s];
}
