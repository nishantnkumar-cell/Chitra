// Compute shaders for the AI upscaler; see gpu.rs. Feature maps are padded
// HWC regions of one storage buffer: a `w x h` map is (w + 2) x (h + 2)
// pixels with a zero border, `stride` floats per pixel. Shaders only write
// the inside of a map, so borders stay as cleared.

// One parameter block of 12 words; field meanings differ per shader.
struct Params {
    w: u32,
    h: u32,
    c0: u32,
    c1: u32,
    u4: u32,
    u5: u32,
    u6: u32,
    u7: u32,
    u8: u32,
    u9: u32,
    u10: u32,
    u11: u32,
}

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<storage, read> wts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> slopes: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

// ----- 3x3 convolution ----------------------------------------------------------
// Params: w, h, cin, cout, in_base, in_stride, out_base, out_stride,
// act (0 none, 1 leaky, 2 PReLU), leaky slope (f32 bits), cout rounded up to 4.
//
// A workgroup of 8 x 8 threads makes a block of 32 x 8 pixels for 16 output
// channels; each thread makes four neighbouring pixels of one row, so the
// six input values it needs per kernel row are read once and used for all
// four. Input channels are taken 8 at a time through workgroup memory,
// stored channel-major with a row pitch of 35 so that the threads of a
// subgroup read different banks. Weights are read by every thread at once
// (a broadcast).

const BW: u32 = 32u;              // block width in pixels
const BH: u32 = 8u;               // block height
const PW: u32 = BW + 2u;          // patch width read
const PH: u32 = BH + 2u;          // patch height read
const PITCH: u32 = 35u;           // patch row pitch in workgroup memory
const PLANE: u32 = PITCH * PH;    // one channel of the patch
const CI: u32 = 8u;               // input channels per step
const CO: u32 = 16u;              // output channels per workgroup

var<workgroup> tin: array<f32, 2800>;       // [CI][PH][PITCH]
var<workgroup> tw: array<vec4<f32>, 288>;   // [9][CI][CO / 4]

@compute @workgroup_size(8, 8, 1)
fn conv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let w = p.w;
    let h = p.h;
    let cin = p.c0;
    let cout = p.c1;
    let in_base = p.u4;
    let in_stride = p.u5;
    let out_base = p.u6;
    let out_stride = p.u7;
    let act = p.u8;
    let leaky = bitcast<f32>(p.u9);
    let c4 = p.u10 / 4u;
    let wp = w + 2u;
    let hp = h + 2u;
    // Padded coordinates: the patch starts one pixel up and left of the block.
    let ox = wg.x * BW;
    let oy = wg.y * BH;
    let co0 = wg.z * CO;
    let lx = lid.x * 4u;

    // aJQ: pixel J, output channels co0 + 4Q .. 4Q + 3. Written out so
    // every compiler keeps them in registers.
    var a00 = vec4<f32>(0.0);
    var a01 = vec4<f32>(0.0);
    var a02 = vec4<f32>(0.0);
    var a03 = vec4<f32>(0.0);
    var a10 = vec4<f32>(0.0);
    var a11 = vec4<f32>(0.0);
    var a12 = vec4<f32>(0.0);
    var a13 = vec4<f32>(0.0);
    var a20 = vec4<f32>(0.0);
    var a21 = vec4<f32>(0.0);
    var a22 = vec4<f32>(0.0);
    var a23 = vec4<f32>(0.0);
    var a30 = vec4<f32>(0.0);
    var a31 = vec4<f32>(0.0);
    var a32 = vec4<f32>(0.0);
    var a33 = vec4<f32>(0.0);

    for (var cb = 0u; cb < cin; cb += CI) {
        // Channel-fastest reads keep each pixel's channels together in memory.
        for (var e = li; e < PW * PH * CI; e += 64u) {
            let ci = e % CI;
            let pix = e / CI;
            let px = pix % PW;
            let py = pix / PW;
            let gx = ox + px;
            let gy = oy + py;
            var v = 0.0;
            if (gx < wp && gy < hp && cb + ci < cin) {
                v = arena[in_base + (gy * wp + gx) * in_stride + cb + ci];
            }
            tin[ci * PLANE + py * PITCH + px] = v;
        }
        for (var e = li; e < 9u * CI * 4u; e += 64u) {
            let q = e % 4u;
            let ci = (e / 4u) % CI;
            let k = e / (4u * CI);
            let col = co0 / 4u + q;
            var v = vec4<f32>(0.0);
            if (cb + ci < cin && col < c4) {
                v = wts[(k * cin + cb + ci) * c4 + col];
            }
            tw[e] = v;
        }
        workgroupBarrier();
        let steps = min(CI, cin - cb);
        for (var ci = 0u; ci < steps; ci++) {
            for (var ky = 0u; ky < 3u; ky++) {
                let rb = ci * PLANE + (lid.y + ky) * PITCH + lx;
                let r0 = tin[rb];
                let r1 = tin[rb + 1u];
                let r2 = tin[rb + 2u];
                let r3 = tin[rb + 3u];
                let r4 = tin[rb + 4u];
                let r5 = tin[rb + 5u];
                {
                    let wb = ((ky * 3u + 0u) * CI + ci) * 4u;
                    let w0 = tw[wb];
                    let w1 = tw[wb + 1u];
                    let w2 = tw[wb + 2u];
                    let w3 = tw[wb + 3u];
                    a00 += r0 * w0;
                    a01 += r0 * w1;
                    a02 += r0 * w2;
                    a03 += r0 * w3;
                    a10 += r1 * w0;
                    a11 += r1 * w1;
                    a12 += r1 * w2;
                    a13 += r1 * w3;
                    a20 += r2 * w0;
                    a21 += r2 * w1;
                    a22 += r2 * w2;
                    a23 += r2 * w3;
                    a30 += r3 * w0;
                    a31 += r3 * w1;
                    a32 += r3 * w2;
                    a33 += r3 * w3;
                }
                {
                    let wb = ((ky * 3u + 1u) * CI + ci) * 4u;
                    let w0 = tw[wb];
                    let w1 = tw[wb + 1u];
                    let w2 = tw[wb + 2u];
                    let w3 = tw[wb + 3u];
                    a00 += r1 * w0;
                    a01 += r1 * w1;
                    a02 += r1 * w2;
                    a03 += r1 * w3;
                    a10 += r2 * w0;
                    a11 += r2 * w1;
                    a12 += r2 * w2;
                    a13 += r2 * w3;
                    a20 += r3 * w0;
                    a21 += r3 * w1;
                    a22 += r3 * w2;
                    a23 += r3 * w3;
                    a30 += r4 * w0;
                    a31 += r4 * w1;
                    a32 += r4 * w2;
                    a33 += r4 * w3;
                }
                {
                    let wb = ((ky * 3u + 2u) * CI + ci) * 4u;
                    let w0 = tw[wb];
                    let w1 = tw[wb + 1u];
                    let w2 = tw[wb + 2u];
                    let w3 = tw[wb + 3u];
                    a00 += r2 * w0;
                    a01 += r2 * w1;
                    a02 += r2 * w2;
                    a03 += r2 * w3;
                    a10 += r3 * w0;
                    a11 += r3 * w1;
                    a12 += r3 * w2;
                    a13 += r3 * w3;
                    a20 += r4 * w0;
                    a21 += r4 * w1;
                    a22 += r4 * w2;
                    a23 += r4 * w3;
                    a30 += r5 * w0;
                    a31 += r5 * w1;
                    a32 += r5 * w2;
                    a33 += r5 * w3;
                }
            }
        }
        workgroupBarrier();
    }

    let y = oy + lid.y + 1u;
    if (y > h) {
        return;
    }
    let acc = array<vec4<f32>, 16>(
        a00, a01, a02, a03, a10, a11, a12, a13,
        a20, a21, a22, a23, a30, a31, a32, a33,
    );
    for (var j = 0u; j < 4u; j++) {
        let x = ox + lx + j + 1u;
        if (x > w) {
            break;
        }
        let dst = out_base + (y * wp + x) * out_stride;
        for (var q = 0u; q < 4u; q++) {
            let a = acc[j * 4u + q];
            for (var e = 0u; e < 4u; e++) {
                let co = co0 + q * 4u + e;
                if (co >= cout) {
                    break;
                }
                var v = a[e] + bias[co];
                if (v < 0.0) {
                    if (act == 1u) {
                        v *= leaky;
                    } else if (act == 2u) {
                        v *= slopes[co];
                    }
                }
                arena[dst + co] = v;
            }
        }
    }
}

// ----- dst = a * dst + b * src ------------------------------------------------------
// Params: w, h, c, dst_base, dst_stride, src_base, src_stride, a, b (f32 bits).

@compute @workgroup_size(64, 1, 1)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = p.c0;
    if (id.x >= p.w * c || id.y >= p.h) {
        return;
    }
    let pix = (id.y + 1u) * (p.w + 2u) + id.x / c + 1u;
    let ch = id.x % c;
    let a = bitcast<f32>(p.u7);
    let b = bitcast<f32>(p.u8);
    let s = arena[p.u5 + pix * p.u6 + ch];
    let di = p.c1 + pix * p.u4 + ch;
    var d = 0.0;
    if (a != 0.0) {
        d = a * arena[di];
    }
    arena[di] = d + b * s;
}

// ----- nearest-neighbour 2x ------------------------------------------------------------
// Params: w, h (of the source), c, src_base, dst_base; both maps have c
// channels per pixel.

@compute @workgroup_size(64, 1, 1)
fn up(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = p.c0;
    let ow = p.w * 2u;
    if (id.x >= ow * c || id.y >= p.h * 2u) {
        return;
    }
    let bx = id.x / c;
    let ch = id.x % c;
    let by = id.y;
    let src = ((by / 2u + 1u) * (p.w + 2u) + bx / 2u + 1u) * c + ch;
    let dst = ((by + 1u) * (ow + 2u) + bx + 1u) * c + ch;
    arena[p.u4 + dst] = arena[p.c1 + src];
}
