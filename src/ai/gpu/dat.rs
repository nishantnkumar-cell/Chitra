//! The DAT face models on the graphics card: the transformer layers as the
//! kernels in `dat.wgsl`, the 3x3 convolutions as the shared `conv` shader.
//!
//! Tokens live in the arena row-major like on the processor. Maps that a 3x3
//! convolution reads are padded with a zero border, and are only ever
//! written inside, so the border stays as the arena was cleared.

use wgpu::util::DeviceExt;

use super::{Gpu, GpuConv, Op, bytes, upload};
use chitra_nn::conv::Act;
use chitra_nn::dat::{self, Attention, DIM, FFN, HEAD_DIM, SPLIT};

const SHADER: &str = include_str!("dat.wgsl");

/// The kernels of `dat.wgsl`, in the order of `KERNELS`.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Linear,
    LayerNorm,
    DwConv,
    Window,
    ColumnSum,
    Gram,
    ChannelSoftmax,
    ChannelOut,
    ChannelGate,
    SpatialGate,
    GateMix,
    Multiply,
    Transfer,
    Shuffle,
}

const KERNELS: [&str; 14] = [
    "linear",
    "layer_norm",
    "dwconv",
    "window_attention",
    "column_sum",
    "gram",
    "channel_softmax",
    "channel_out",
    "channel_gate",
    "spatial_gate",
    "gate_mix",
    "multiply",
    "transfer",
    "shuffle",
];

/// Offsets (in floats) of a layer's arrays in the weights buffer.
struct Lin {
    cin: usize,
    cout: usize,
    w: usize,
    b: usize,
}

struct Nrm {
    g: usize,
    b: usize,
}

struct Dw {
    c: usize,
    w: usize,
    b: usize,
}

struct GateW {
    mid: usize,
    a: Lin,
    b: Lin,
}

enum Att {
    /// Position tables of the two halves.
    Spatial {
        tables: [usize; 2],
        shifted: bool,
    },
    Channel {
        temperature: usize,
    },
}

struct BlockW {
    norm1: Nrm,
    qkv: Lin,
    att: Att,
    dwconv: Dw,
    channel_gate: GateW,
    spatial_gate: GateW,
    proj: Lin,
    norm2: Nrm,
    fc1: Lin,
    sg_norm: Nrm,
    sg_conv: Dw,
    fc2: Lin,
}

pub(super) struct DatNet {
    wts: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipes: Vec<wgpu::ComputePipeline>,
    first: GpuConv,
    before: Nrm,
    groups: Vec<(Vec<BlockW>, GpuConv)>,
    norm: Nrm,
    after_body: GpuConv,
    before_up: GpuConv,
    up: [GpuConv; 2],
    last: GpuConv,
}

/// Collects every array into one buffer.
struct Packer(Vec<f32>);

impl Packer {
    fn put(&mut self, v: &[f32]) -> usize {
        // Keep arrays 16-byte aligned; nothing needs it, but it is cheap.
        while !self.0.len().is_multiple_of(4) {
            self.0.push(0.0);
        }
        let at = self.0.len();
        self.0.extend_from_slice(v);
        at
    }

    fn lin(&mut self, l: &dat::Linear) -> Lin {
        Lin {
            cin: l.cin,
            cout: l.cout,
            w: self.put(&l.w),
            b: self.put(&l.b),
        }
    }

    fn norm(&mut self, n: &dat::Norm) -> Nrm {
        Nrm {
            g: self.put(&n.g),
            b: self.put(&n.b),
        }
    }

    fn dw(&mut self, d: &dat::DwConv) -> Dw {
        Dw {
            c: d.c,
            w: self.put(&d.w),
            b: self.put(&d.b),
        }
    }

    fn gate(&mut self, g: &dat::Gate) -> GateW {
        GateW {
            mid: g.a.cout,
            a: self.lin(&g.a),
            b: self.lin(&g.b),
        }
    }
}

/// Upload a DAT network; `None` when its shape does not suit the kernels.
pub(super) fn upload_net(g: &Gpu, net: &dat::Net) -> Option<DatNet> {
    let mut p = Packer(Vec::new());
    let before = p.norm(&net.before);
    let norm = p.norm(&net.norm);
    let mut groups = Vec::new();
    for group in &net.groups {
        let mut blocks = Vec::new();
        for b in &group.blocks {
            // The gates' middle layers must fit one workgroup.
            if b.channel_gate.a.cout > 64 || b.spatial_gate.a.cout > 64 {
                return None;
            }
            let att = match &b.attention {
                Attention::Spatial { halves, shifted } => Att::Spatial {
                    tables: [p.put(&halves[0].table), p.put(&halves[1].table)],
                    shifted: *shifted,
                },
                Attention::Channel { temperature } => Att::Channel {
                    temperature: p.put(temperature),
                },
            };
            blocks.push(BlockW {
                norm1: p.norm(&b.norm1),
                qkv: p.lin(&b.qkv),
                att,
                dwconv: p.dw(&b.dwconv),
                channel_gate: p.gate(&b.channel_gate),
                spatial_gate: p.gate(&b.spatial_gate),
                proj: p.lin(&b.proj),
                norm2: p.norm(&b.norm2),
                fc1: p.lin(&b.fc1),
                sg_norm: p.norm(&b.sg_norm),
                sg_conv: p.dw(&b.sg_conv),
                fc2: p.lin(&b.fc2),
            });
        }
        groups.push((blocks, upload(g, &group.conv, None)));
    }
    if (p.0.len() as u64) * 4 > g.max_binding {
        return None;
    }
    let wts = g
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dat weights"),
            contents: &bytes(&p.0),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let (layout, pipes) = pipelines(g);
    Some(DatNet {
        wts,
        layout,
        pipes,
        first: upload(g, &net.first, None),
        before,
        groups,
        norm,
        after_body: upload(g, &net.after_body, None),
        before_up: upload(g, &net.before_up, None),
        up: net.up.each_ref().map(|c| upload(g, c, None)),
        last: upload(g, &net.last, None),
    })
}

fn pipelines(g: &Gpu) -> (wgpu::BindGroupLayout, Vec<wgpu::ComputePipeline>) {
    let device = &g.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("chitra-dat"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dat"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Storage { read_only: false }),
            entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(2, wgpu::BufferBindingType::Uniform),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dat"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipes = KERNELS
        .iter()
        .map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .collect();
    (layout, pipes)
}

impl DatNet {
    pub(super) fn pipe(&self, k: Kernel) -> &wgpu::ComputePipeline {
        &self.pipes[k as usize]
    }

    pub(super) fn bind_group(
        &self,
        g: &Gpu,
        arena: &wgpu::Buffer,
        params: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                super::entry(0, arena.as_entire_binding()),
                super::entry(1, self.wts.as_entire_binding()),
                super::entry(2, wgpu::BindingResource::Buffer(params)),
            ],
        })
    }
}

// ----- the arena ------------------------------------------------------------------

/// Where each map of one `w x h` tile starts, in floats.
#[derive(Default, Clone, Copy)]
pub(super) struct Layout {
    /// Padded RGB with the mean taken off.
    pub input: usize,
    /// Tokens: the running value, the first convolution's output, a
    /// group's input, and work space.
    x: usize,
    f: usize,
    g: usize,
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    /// Per-token spatial gate; per-channel sums, gate and the 6 x 30 x 30
    /// channel attention.
    s: usize,
    sums: usize,
    mean: usize,
    cg: usize,
    gram: usize,
    /// The up0 output (padded 256 at 2x) goes over the token work space.
    t: usize,
    /// Padded maps read by 3x3 convolutions.
    p1: usize,
    u0: usize,
    u1: usize,
    u2: usize,
    pub out: usize,
    pub out_len: usize,
    pub total: usize,
}

fn px(w: usize, h: usize) -> usize {
    (w + 2) * (h + 2)
}

impl Layout {
    pub(super) fn new(w: usize, h: usize) -> Layout {
        let n = w * h;
        let (n1, n2, n4) = (px(w, h), px(2 * w, 2 * h), px(4 * w, 4 * h));
        let mut l = Layout::default();
        let mut at = 0;
        // Regions are kept 16-byte aligned.
        let mut take = |len: usize| {
            let s = at;
            at += len.next_multiple_of(4);
            s
        };
        l.input = take(n1 * 3);
        // Token work space, later reused for the 2x enlargement's output.
        let base = take(0);
        l.x = take(n * DIM);
        l.f = take(n * DIM);
        l.g = take(n * DIM);
        // qkv (540), the hidden layer (720), or a padded conv output.
        l.a = take((n * FFN).max(n1 * 256));
        l.b = take(n * DIM);
        l.c = take(n * DIM);
        l.d = take(n * FFN / 2);
        l.s = take(n);
        l.sums = take(2 * DIM);
        l.mean = take(DIM);
        l.cg = take(DIM);
        l.gram = take(6 * HEAD_DIM * HEAD_DIM);
        l.t = base;
        let end = take(0);
        take((base + n2 * 256).saturating_sub(end));
        l.p1 = take(n1 * DIM);
        l.u0 = take(n1 * 64);
        l.u1 = take(n2 * 64);
        l.u2 = take(n4 * 64);
        l.out_len = n4 * 3;
        l.out = take(l.out_len);
        l.total = at;
        l
    }
}

// ----- operations -----------------------------------------------------------------

fn op<'a>(
    net: &'a DatNet,
    kernel: Kernel,
    words: &[usize],
    groups: [usize; 3],
    flops: f64,
) -> Op<'a> {
    let mut params = [0u32; 16];
    for (p, w) in params.iter_mut().zip(words) {
        *p = *w as u32;
    }
    Op::Dat {
        net,
        kernel,
        params,
        groups: groups.map(|g| g as u32),
        flops,
    }
}

/// Copy `c` channels of a `w x h` map (`(base, stride, padded)` for each
/// side), optionally adding a third.
fn transfer<'a>(
    net: &'a DatNet,
    (w, h, c): (usize, usize, usize),
    src: (usize, usize, bool),
    dst: (usize, usize, bool),
    add: Option<(usize, usize, bool)>,
) -> Op<'a> {
    let (ab, ast, ap) = add.unwrap_or((0, 0, false));
    op(
        net,
        Kernel::Transfer,
        &[
            w,
            h,
            c,
            src.0,
            src.1,
            src.2 as usize,
            dst.0,
            dst.1,
            dst.2 as usize,
            ab,
            ast,
            ap as usize,
            add.is_some() as usize,
        ],
        [c.div_ceil(64), w, h],
        0.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn linear<'a>(
    net: &'a DatNet,
    l: &Lin,
    n: usize,
    src: usize,
    src_stride: usize,
    dst: usize,
    dst_stride: usize,
    gelu: bool,
    accumulate: bool,
) -> Op<'a> {
    op(
        net,
        Kernel::Linear,
        &[
            n,
            l.cin,
            l.cout,
            src,
            src_stride,
            dst,
            dst_stride,
            l.w,
            l.b,
            gelu as usize,
            accumulate as usize,
        ],
        [l.cout.div_ceil(64), n.div_ceil(64), 1],
        (2 * n * l.cin * l.cout) as f64,
    )
}

#[allow(clippy::too_many_arguments)]
fn layer_norm<'a>(
    net: &'a DatNet,
    norm: &Nrm,
    n: usize,
    c: usize,
    src: usize,
    src_stride: usize,
    dst: usize,
    dst_stride: usize,
) -> Op<'a> {
    op(
        net,
        Kernel::LayerNorm,
        &[n, c, src, src_stride, dst, dst_stride, norm.g, norm.b],
        [n.div_ceil(64), 1, 1],
        (n * c * 8) as f64,
    )
}

#[allow(clippy::too_many_arguments)]
fn dwconv<'a>(
    net: &'a DatNet,
    d: &Dw,
    (w, h): (usize, usize),
    src: usize,
    src_stride: usize,
    dst: usize,
    dst_stride: usize,
    gelu: bool,
) -> Op<'a> {
    op(
        net,
        Kernel::DwConv,
        &[
            w,
            h,
            d.c,
            src,
            src_stride,
            dst,
            dst_stride,
            d.w,
            d.b,
            gelu as usize,
        ],
        [d.c.div_ceil(64), w, h],
        (w * h * d.c * 18) as f64,
    )
}

fn conv<'a>(
    c: &'a GpuConv,
    act: Act<'static>,
    (w, h): (usize, usize),
    (input, in_stride): (usize, usize),
    (out, out_stride): (usize, usize),
) -> Op<'a> {
    Op::Conv {
        conv: c,
        act,
        w,
        h,
        input,
        in_stride,
        out,
        out_stride,
    }
}

/// The whole network for one `w x h` tile.
pub(super) fn ops<'a>(net: &'a DatNet, l: &Layout, w: usize, h: usize) -> Vec<Op<'a>> {
    let n = w * h;
    let geo = (w, h);
    let mut v = Vec::new();
    let tok = |at: usize| (at, DIM, false);
    let padded = |at: usize, stride: usize| (at, stride, true);

    // conv_first, then LayerNorm.
    v.push(conv(&net.first, Act::None, geo, (l.input, 3), (l.a, DIM)));
    v.push(transfer(net, (w, h, DIM), padded(l.a, DIM), tok(l.f), None));
    v.push(layer_norm(net, &net.before, n, DIM, l.f, DIM, l.x, DIM));

    for (blocks, gconv) in &net.groups {
        v.push(transfer(net, (w, h, DIM), tok(l.x), tok(l.g), None));
        for b in blocks {
            block(net, b, l, w, h, &mut v);
        }
        v.push(transfer(
            net,
            (w, h, DIM),
            tok(l.x),
            padded(l.p1, DIM),
            None,
        ));
        v.push(conv(gconv, Act::None, geo, (l.p1, DIM), (l.a, DIM)));
        v.push(transfer(
            net,
            (w, h, DIM),
            padded(l.a, DIM),
            tok(l.x),
            Some(tok(l.g)),
        ));
    }

    // norm, conv_after_body plus the first convolution's output.
    v.push(layer_norm(net, &net.norm, n, DIM, l.x, DIM, l.b, DIM));
    v.push(transfer(
        net,
        (w, h, DIM),
        tok(l.b),
        padded(l.p1, DIM),
        None,
    ));
    v.push(conv(
        &net.after_body,
        Act::None,
        geo,
        (l.p1, DIM),
        (l.a, DIM),
    ));
    v.push(transfer(
        net,
        (w, h, DIM),
        padded(l.a, DIM),
        padded(l.p1, DIM),
        Some(tok(l.f)),
    ));

    // Enlarge: conv, then twice conv and PixelShuffle(2), then conv_last.
    v.push(conv(
        &net.before_up,
        Act::Leaky(0.01),
        geo,
        (l.p1, DIM),
        (l.u0, 64),
    ));
    v.push(conv(&net.up[0], Act::None, geo, (l.u0, 64), (l.a, 256)));
    v.push(op(
        net,
        Kernel::Shuffle,
        &[w, h, l.a, l.u1],
        [1, 2 * w, 2 * h],
        0.0,
    ));
    let geo2 = (2 * w, 2 * h);
    v.push(conv(&net.up[1], Act::None, geo2, (l.u1, 64), (l.t, 256)));
    v.push(op(
        net,
        Kernel::Shuffle,
        &[2 * w, 2 * h, l.t, l.u2],
        [1, 4 * w, 4 * h],
        0.0,
    ));
    v.push(conv(
        &net.last,
        Act::None,
        (4 * w, 4 * h),
        (l.u2, 64),
        (l.out, 3),
    ));
    v
}

/// One transformer block, as `dat::Block::run`.
fn block<'a>(net: &'a DatNet, b: &BlockW, l: &Layout, w: usize, h: usize, v: &mut Vec<Op<'a>>) {
    let n = w * h;
    let qkv = 3 * DIM;
    v.push(layer_norm(net, &b.norm1, n, DIM, l.x, DIM, l.b, DIM));
    v.push(linear(net, &b.qkv, n, l.b, DIM, l.a, qkv, false, false));

    // Attention into c.
    match &b.att {
        Att::Spatial { tables, shifted } => {
            let big = SPLIT.1;
            let (ph, pw) = (h.next_multiple_of(big), w.next_multiple_of(big));
            let scale = (HEAD_DIM as f32).powf(-0.5).to_bits() as usize;
            for (i, &table) in tables.iter().enumerate() {
                let (hs, ws) = if i == 0 { SPLIT } else { (SPLIT.1, SPLIT.0) };
                let windows = (ph / hs) * (pw / ws);
                let per = hs * ws;
                v.push(op(
                    net,
                    Kernel::Window,
                    &[
                        w,
                        h,
                        ph,
                        pw,
                        hs,
                        ws,
                        i * DIM / 2,
                        *shifted as usize,
                        l.a,
                        l.c,
                        table,
                        scale,
                    ],
                    [windows, 3, per.div_ceil(64)],
                    (windows * 3 * per * per * HEAD_DIM * 4) as f64,
                ));
            }
        }
        Att::Channel { temperature } => {
            // Squared lengths of q and k over the tokens, the q.k products,
            // then softmax and the values.
            v.push(op(
                net,
                Kernel::ColumnSum,
                &[n, l.a, qkv, l.sums, 1, 1f32.to_bits() as usize],
                [2 * DIM, 1, 1],
                (n * 2 * DIM * 2) as f64,
            ));
            v.push(op(
                net,
                Kernel::Gram,
                &[n, l.a, l.gram],
                [6 * HEAD_DIM * HEAD_DIM, 1, 1],
                (n * DIM * HEAD_DIM * 2) as f64,
            ));
            v.push(op(
                net,
                Kernel::ChannelSoftmax,
                &[l.gram, l.sums, *temperature],
                [DIM.div_ceil(64), 1, 1],
                0.0,
            ));
            v.push(op(
                net,
                Kernel::ChannelOut,
                &[w, l.gram, l.a, l.c],
                [DIM.div_ceil(64), w, h],
                (n * DIM * HEAD_DIM * 2) as f64,
            ));
        }
    }

    // The depthwise convolution of v, with GELU, into b.
    v.push(dwconv(
        net,
        &b.dwconv,
        (w, h),
        l.a + 2 * DIM,
        qkv,
        l.b,
        DIM,
        true,
    ));

    // Gates: a channel gate from one branch, a token gate from the other.
    let (att, cv) = (l.c, l.b);
    let (cg_in, sg_in, first, second) = match b.att {
        Att::Spatial { .. } => (cv, att, att, cv),
        Att::Channel { .. } => (att, cv, cv, att),
    };
    let inv_n = (1.0 / n as f32).to_bits() as usize;
    v.push(op(
        net,
        Kernel::ColumnSum,
        &[n, cg_in, DIM, l.mean, 0, inv_n],
        [DIM, 1, 1],
        (n * DIM) as f64,
    ));
    let cg = &b.channel_gate;
    v.push(op(
        net,
        Kernel::ChannelGate,
        &[l.mean, cg.a.w, cg.a.b, cg.mid, cg.b.w, cg.b.b, l.cg],
        [1, 1, 1],
        0.0,
    ));
    let sg = &b.spatial_gate;
    v.push(op(
        net,
        Kernel::SpatialGate,
        &[n, sg_in, sg.a.w, sg.a.b, sg.mid, sg.b.w, sg.b.b, l.s],
        [n.div_ceil(64), 1, 1],
        (n * DIM * sg.mid * 2) as f64,
    ));
    v.push(op(
        net,
        Kernel::GateMix,
        &[w, first, second, l.cg, l.s, l.d],
        [DIM.div_ceil(64), w, h],
        0.0,
    ));
    v.push(linear(net, &b.proj, n, l.d, DIM, l.x, DIM, false, true));

    // The gated feed-forward layer: fc1 with GELU into a (720 per token);
    // LayerNorm of the second half into d, its depthwise convolution back
    // over that half, the halves multiplied, then fc2.
    let half = FFN / 2;
    v.push(layer_norm(net, &b.norm2, n, DIM, l.x, DIM, l.b, DIM));
    v.push(linear(net, &b.fc1, n, l.b, DIM, l.a, FFN, true, false));
    v.push(layer_norm(
        net,
        &b.sg_norm,
        n,
        half,
        l.a + half,
        FFN,
        l.d,
        half,
    ));
    v.push(dwconv(
        net,
        &b.sg_conv,
        (w, h),
        l.d,
        half,
        l.a + half,
        FFN,
        false,
    ));
    v.push(op(
        net,
        Kernel::Multiply,
        &[w, half, l.a, FFN, l.a + half, FFN, l.a, FFN],
        [half.div_ceil(64), w, h],
        0.0,
    ));
    v.push(linear(net, &b.fc2, n, l.a, FFN, l.x, DIM, false, true));
}

/// The padded, mean-free RGB input of a tile.
pub(super) fn input(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    let centred: Vec<f32> = rgb
        .chunks(3)
        .flat_map(|p| {
            [
                p[0] - dat::MEAN[0],
                p[1] - dat::MEAN[1],
                p[2] - dat::MEAN[2],
            ]
        })
        .collect();
    chitra_nn::conv::pad(&centred, chitra_nn::conv::Geo { w, h }, 3)
}

/// The enlarged RGB tile from the padded output, with the mean put back.
pub(super) fn output(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (ow, oh) = (4 * w, 4 * h);
    let wp = ow + 2;
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        for p in data[((y + 1) * wp + 1) * 3..][..ow * 3].chunks(3) {
            for (v, m) in p.iter().zip(dat::MEAN) {
                out.push((v + m).clamp(0.0, 1.0));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_regions_do_not_overlap() {
        for (w, h) in [(1, 1), (17, 9), (96, 96), (224, 160)] {
            let l = Layout::new(w, h);
            let (n, n1, n2, n4) = (w * h, px(w, h), px(2 * w, 2 * h), px(4 * w, 4 * h));
            let mut spans = [
                (l.input, n1 * 3),
                (l.x, n * DIM),
                (l.f, n * DIM),
                (l.g, n * DIM),
                (l.a, (n * FFN).max(n1 * 256)),
                (l.b, n * DIM),
                (l.c, n * DIM),
                (l.d, n * FFN / 2),
                (l.s, n),
                (l.sums, 2 * DIM),
                (l.mean, DIM),
                (l.cg, DIM),
                (l.gram, 6 * HEAD_DIM * HEAD_DIM),
                (l.p1, n1 * DIM),
                (l.u0, n1 * 64),
                (l.u1, n2 * 64),
                (l.u2, n4 * 64),
                (l.out, l.out_len),
            ];
            spans.sort();
            for p in spans.windows(2) {
                assert!(p[0].0 + p[0].1 <= p[1].0, "{w}x{h}: {p:?}");
            }
            assert!(spans[spans.len() - 1].0 + spans[spans.len() - 1].1 <= l.total);
            // The 2x enlargement's output reuses the token space only.
            assert!(l.t + n2 * 256 <= l.p1, "{w}x{h}");
        }
    }
}
