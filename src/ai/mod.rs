//! Optional AI upscaling. The models are separate downloads: NERVE
//! (Apache-2.0) and the LSDIRCompact and Nomos8kSC models (CC-BY-4.0), all
//! by Philip Hofmann, and the Real-ESRGAN models (BSD-3-Clause, by Xintao
//! Wang et al.).
//!
//! The model files are not part of Chitra: each is downloaded on first use
//! into the config folder, or picked by hand, and only ever accepted when its
//! SHA-256 matches the published file. The networks run in plain Rust, on
//! the graphics card when one is available (see `gpu`) and otherwise on the
//! processor, where the convolutions are matrix products (`chitra_nn::conv`). The photo
//! is processed in overlapping tiles.

#[cfg(feature = "gpu")]
mod gpu;

use chitra_nn::{compact, dat, nerve, pth, rrdb, sha};

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use image::{DynamicImage, ImageBuffer, Rgb, Rgb32FImage, Rgba};
use rayon::prelude::*;

pub use sha::{file_sha256, sha256_hex};

/// One model file: name in the models folder, where to get it, its SHA-256.
pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

pub const GENERAL: ModelFile = ModelFile {
    name: "realesr-general-x4v3.pth",
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    sha256: "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    bytes: 4_885_111,
};

pub const WEAK_DENOISE: ModelFile = ModelFile {
    name: "realesr-general-wdn-x4v3.pth",
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    sha256: "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
    bytes: 4_885_111,
};

pub const NERVE: ModelFile = ModelFile {
    name: "4x_NERVE_OTF_fidelity.safetensors",
    url: "https://huggingface.co/Phips/NERVE/resolve/main/models/4x_NERVE_OTF_fidelity.safetensors",
    sha256: "e05f589bde0ba0bb18b55e881b0160b52986df71ce472a6fa28c1e81179adae7",
    bytes: 7_212_448,
};

pub const LSDIR_C3: ModelFile = ModelFile {
    name: "4xLSDIRCompactC3.safetensors",
    url: "https://huggingface.co/Phips/4xLSDIRCompactC3/resolve/main/4xLSDIRCompactC3.safetensors",
    sha256: "8828f49814650bf2a3fe3f347b126323e9e2f2b35eaff5d9bdb0a3e6f16fbd18",
    bytes: 1_247_008,
};

pub const NOMOS8K_SC: ModelFile = ModelFile {
    name: "4xNomos8kSC.safetensors",
    url: "https://huggingface.co/Phips/4xNomos8kSC/resolve/main/4xNomos8kSC.safetensors",
    sha256: "9e158a603ceb1a21de7159cbdf32c402d1d68d03397f3d6d473d0152fc12122c",
    bytes: 33_467_822,
};

pub const FACEUP: ModelFile = ModelFile {
    name: "4xFaceUpDAT.safetensors",
    url: "https://huggingface.co/Phips/4xFaceUpDAT/resolve/main/4xFaceUpDAT.safetensors",
    sha256: "1b2b269509ca58b99c282a4158fb05e58dfa87bb3453f00c0ad178c762c04c5a",
    bytes: 154_152_604,
};

pub const FFHQ: ModelFile = ModelFile {
    name: "4xFFHQDAT.safetensors",
    url: "https://huggingface.co/Phips/4xFFHQDAT/resolve/main/4xFFHQDAT.safetensors",
    sha256: "fa91faa8c1f72c32646d71abf51e952c81b4984948e89e6e5a8c40822a6cf3cc",
    bytes: 154_152_604,
};

pub const X2PLUS: ModelFile = ModelFile {
    name: "RealESRGAN_x2plus.pth",
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    sha256: "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    bytes: 67_061_725,
};

pub const NET_X4PLUS: ModelFile = ModelFile {
    name: "RealESRNet_x4plus.pth",
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
    sha256: "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
    bytes: 67_040_989,
};

pub const ANIME: ModelFile = ModelFile {
    name: "RealESRGAN_x4plus_anime_6B.pth",
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    sha256: "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
    bytes: 17_938_799,
};

/// Every file any model uses, for recognising hand-downloaded copies.
const ALL_FILES: [&ModelFile; 10] = [
    &FACEUP,
    &FFHQ,
    &GENERAL,
    &WEAK_DENOISE,
    &NERVE,
    &LSDIR_C3,
    &NOMOS8K_SC,
    &X2PLUS,
    &NET_X4PLUS,
    &ANIME,
];

/// The AI models Chitra can use. Each is a separate, optional download.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Model {
    /// realesr-general-x4v3 mixed half and half with its weak-denoise twin,
    /// as Chitra 0.5 did by default: small and quick, clean on faces.
    #[default]
    Fast,
    /// NERVE (OTF fidelity): natural skin and texture, cleans up JPEG damage,
    /// without the streaks the GAN version draws on soft faces.
    Natural,
    /// 4xLSDIRCompactC3: the quickest, for photos in good condition.
    Quick,
    /// 4xNomos8kSC: the full ESRGAN network trained on Nomos8k, most detail
    /// without invented texture. Much slower.
    Best,
    /// 4xFaceUpDAT: a transformer trained on faces; sharp eyes, lashes and
    /// lips, adding some detail that was not in the photo. Very slow.
    FacesSharp,
    /// 4xFFHQDAT: the same network trained on FFHQ faces; stays closer to
    /// the photo. Very slow.
    FacesFaithful,
    /// RealESRGAN_x2plus: the full Real-ESRGAN model trained for 2x.
    Best2x,
    /// RealESRNet_x4plus: Real-ESRGAN before its sharpening (GAN) training,
    /// so it invents less texture and looks softer.
    Faithful,
    /// RealESRGAN_x4plus_anime_6B: a smaller full model for drawings,
    /// cartoons and anime.
    Drawings,
}

impl Model {
    pub const ALL: [Model; 9] = [
        Model::Fast,
        Model::Natural,
        Model::Quick,
        Model::Best,
        Model::FacesSharp,
        Model::FacesFaithful,
        Model::Best2x,
        Model::Faithful,
        Model::Drawings,
    ];

    /// The name used on the command line.
    pub fn id(self) -> &'static str {
        match self {
            Model::Fast => "fast",
            Model::Natural => "natural",
            Model::Quick => "quick",
            Model::Best => "best",
            Model::FacesSharp => "faces",
            Model::FacesFaithful => "faces-faithful",
            Model::Best2x => "best-2x",
            Model::Faithful => "faithful",
            Model::Drawings => "drawings",
        }
    }

    pub fn from_id(id: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.id() == id)
    }

    pub fn label(self) -> &'static str {
        match self {
            Model::Fast => "Fast",
            Model::Natural => "Natural",
            Model::Quick => "Quick",
            Model::Best => "Best",
            Model::FacesSharp => "Faces",
            Model::FacesFaithful => "Faces (faithful)",
            Model::Best2x => "Best 2x",
            Model::Faithful => "Faithful",
            Model::Drawings => "Drawings",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Model::Fast => "Quick and clean; good all-rounder, also for faces.",
            Model::Natural => "Natural skin and texture; cleans up JPEG damage and old photos.",
            Model::Quick => "Quickest; for photos in good condition.",
            Model::Best => "Most detail without invented texture. Much slower.",
            Model::FacesSharp => {
                "Portraits: sharp eyes, lashes and lips; adds some detail. Very slow."
            }
            Model::FacesFaithful => "Portraits, staying closer to the photo. Very slow.",
            Model::Best2x => "A full model trained for 2x: quicker than Best for 2x results.",
            Model::Faithful => "Invents less texture; softer, closer to the photo.",
            Model::Drawings => "For drawings, cartoons and anime: clean lines and flat colour.",
        }
    }

    /// Who made the model and under which licence, for the window and README.
    pub fn credit(self) -> &'static str {
        match self {
            Model::Fast => "Real-ESRGAN by Xintao Wang et al. (BSD-3-Clause)",
            Model::Natural => "NERVE by Philip Hofmann (Apache-2.0)",
            Model::Quick => "4xLSDIRCompactC3 by Philip Hofmann (CC BY 4.0)",
            Model::Best => "4xNomos8kSC by Philip Hofmann (CC BY 4.0)",
            Model::FacesSharp => "4xFaceUpDAT by Philip Hofmann (CC BY 4.0)",
            Model::FacesFaithful => "4xFFHQDAT by Philip Hofmann (CC BY 4.0)",
            _ => "Real-ESRGAN by Xintao Wang et al. (BSD-3-Clause)",
        }
    }

    /// How much the model enlarges; other sizes are resampled from it.
    /// The slow face models, which can be limited to a face area.
    pub fn is_face(self) -> bool {
        matches!(self, Model::FacesSharp | Model::FacesFaithful)
    }

    pub fn scale(self) -> u32 {
        match self {
            Model::Best2x => 2,
            _ => 4,
        }
    }

    pub fn files(self) -> &'static [&'static ModelFile] {
        match self {
            Model::Fast => &[&GENERAL, &WEAK_DENOISE],
            Model::Natural => &[&NERVE],
            Model::Quick => &[&LSDIR_C3],
            Model::Best => &[&NOMOS8K_SC],
            Model::FacesSharp => &[&FACEUP],
            Model::FacesFaithful => &[&FFHQ],
            Model::Best2x => &[&X2PLUS],
            Model::Faithful => &[&NET_X4PLUS],
            Model::Drawings => &[&ANIME],
        }
    }

    pub fn download_bytes(self) -> u64 {
        self.files().iter().map(|f| f.bytes).sum()
    }

    /// Input pixels per tile side, and the overlap read around each tile.
    /// The large models keep tiles small to bound memory; NERVE sees further
    /// (50 layers) so it reads a wider overlap.
    fn tiling(self) -> (usize, usize) {
        match self {
            Model::Quick | Model::Fast => (256, 20),
            Model::Natural => (320, 24),
            // DAT pads to 32-token windows and attends across the whole
            // tile, so tiles are large with a wide overlap.
            Model::FacesSharp | Model::FacesFaithful => (160, 32),
            _ => (128, 20),
        }
    }

    /// How far beyond an area the model reads, in input pixels, so a crop
    /// with this margin gives the same result inside as the whole photo.
    pub fn reach(self) -> u32 {
        self.tiling().1 as u32
    }
}

/// Chitra's config folder: `%APPDATA%\Chitra`, `~/Library/Application
/// Support/Chitra` or `$XDG_CONFIG_HOME/Chitra`.
pub fn config_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        PathBuf::from(std::env::var_os("APPDATA")?)
    } else if cfg!(target_os = "macos") {
        PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support")
    } else if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        PathBuf::from(xdg)
    } else {
        PathBuf::from(std::env::var_os("HOME")?).join(".config")
    };
    Some(base.join("Chitra"))
}

/// Where the model files live. `CHITRA_MODELS` overrides it (for tests).
pub fn models_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("CHITRA_MODELS") {
        return Some(PathBuf::from(d));
    }
    config_dir().map(|d| d.join("models"))
}

/// True when the model's files are in place (their contents are checked on load).
pub fn installed(model: Model) -> bool {
    missing(model).is_empty()
}

/// The model's files that are not in place yet.
pub fn missing(model: Model) -> Vec<&'static ModelFile> {
    let dir = models_dir();
    model
        .files()
        .iter()
        .copied()
        .filter(|f| !dir.as_ref().is_some_and(|d| d.join(f.name).is_file()))
        .collect()
}

/// Download a model's files with the system's `curl` (part of Windows 10 and
/// later, macOS and most Linux desktops), checking each one's SHA-256.
/// Chitra itself has no network code.
pub fn download(model: Model) -> Result<(), String> {
    let dir = models_dir().ok_or("no config folder")?;
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for f in model.files() {
        let dest = dir.join(f.name);
        if dest.is_file() && file_sha256(&dest).ok().as_deref() == Some(f.sha256) {
            continue;
        }
        let part = dir.join(format!("{}.part", f.name));
        let status = crate::net::curl()
            .arg("-o")
            .arg(&part)
            .arg(f.url)
            .status()
            .map_err(|e| {
                format!("cannot run curl ({e}); download the files by hand and choose them instead")
            })?;
        if !status.success() {
            let _ = fs::remove_file(&part);
            return Err(format!("download of {} failed ({status})", f.name));
        }
        let got = file_sha256(&part)?;
        if got != f.sha256 {
            let _ = fs::remove_file(&part);
            return Err(format!("{} did not match its checksum; not used", f.name));
        }
        fs::rename(&part, &dest).map_err(|e| format!("cannot save {}: {e}", dest.display()))?;
    }
    forget_loaded();
    Ok(())
}

/// Copy model files the user downloaded themselves into the models folder.
/// Files are recognised by checksum, whatever their name. Returns how many
/// were taken.
pub fn import(paths: &[PathBuf]) -> Result<usize, String> {
    let dir = models_dir().ok_or("no config folder")?;
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let mut taken = 0;
    for p in paths {
        let sum = file_sha256(p)?;
        let Some(f) = ALL_FILES.iter().find(|f| f.sha256 == sum) else {
            return Err(format!(
                "{} is not one of the expected model files",
                p.file_name().unwrap_or_default().to_string_lossy()
            ));
        };
        fs::copy(p, dir.join(f.name)).map_err(|e| format!("cannot copy: {e}"))?;
        taken += 1;
    }
    forget_loaded();
    Ok(taken)
}

/// Parses `bytes` as model weights and asks for a few tensors, for fuzzing.
#[doc(hidden)]
pub fn fuzz_pth(bytes: &[u8]) {
    if let Ok(w) = pth::Weights::parse("fuzz", bytes) {
        let _ = w.has("conv_first.weight");
        let _ = w.shape("conv_first.weight");
        let _ = w.get("conv_first.weight", &[64, 3, 3, 3]);
    }
}

// ----- where to run -------------------------------------------------------------

/// Where the AI runs: the best graphics card if there is one, the processor,
/// or one named graphics card. Saved in the settings as [`Compute::key`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum Compute {
    #[default]
    Auto,
    Processor,
    Adapter(String),
}

impl Compute {
    /// The text kept in the settings file.
    pub fn key(&self) -> String {
        match self {
            Compute::Auto => "auto".into(),
            Compute::Processor => "cpu".into(),
            Compute::Adapter(n) => format!("gpu:{n}"),
        }
    }

    /// Reads [`Compute::key`]; anything else means Automatic.
    pub fn from_key(s: &str) -> Compute {
        match s.trim() {
            "cpu" => Compute::Processor,
            t => match t.strip_prefix("gpu:") {
                Some(n) if !n.is_empty() => Compute::Adapter(n.to_string()),
                _ => Compute::Auto,
            },
        }
    }
}

static COMPUTE: Mutex<Compute> = Mutex::new(Compute::Auto);

/// The choice in force.
pub fn compute() -> Compute {
    COMPUTE.lock().map(|c| c.clone()).unwrap_or_default()
}

/// Choose where the AI runs; takes effect with the next run.
pub fn set_compute(c: Compute) {
    if let Ok(mut g) = COMPUTE.lock() {
        *g = c;
    }
}

/// One graphics card (or software renderer) the system offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterEntry {
    pub name: String,
    /// "discrete", "integrated", "virtual", "software" or "other".
    pub kind: String,
    /// "Vulkan", "Dx12" or "Metal".
    pub backend: String,
}

/// What this computer can run the AI on.
#[derive(Clone, Debug, Default)]
pub struct ComputeReport {
    /// This build of Chitra can use a graphics card at all.
    pub gpu_built: bool,
    pub adapters: Vec<AdapterEntry>,
    /// The card Automatic uses; `None` means the processor.
    pub auto_pick: Option<String>,
    /// Why the graphics card is not in use, if it is not.
    pub why_not: String,
}

static REPORT: Mutex<Option<ComputeReport>> = Mutex::new(None);

/// The cards found (looked up once; `rescan` looks again, for example after
/// a driver install) and why the card is not used, if it is not.
pub fn compute_report(rescan: bool) -> ComputeReport {
    #[cfg(feature = "gpu")]
    {
        let mut slot = REPORT.lock().unwrap_or_else(|e| e.into_inner());
        if rescan {
            gpu::reset();
            *slot = None;
        }
        let mut r = slot
            .get_or_insert_with(|| {
                let (adapters, auto_pick) = gpu::adapters();
                ComputeReport {
                    gpu_built: true,
                    adapters,
                    auto_pick,
                    why_not: String::new(),
                }
            })
            .clone();
        r.why_not = if std::env::var_os("CHITRA_AI_CPU").is_some() {
            "the CHITRA_AI_CPU setting keeps the AI on the processor".into()
        } else {
            gpu::why_not()
        };
        r
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (rescan, &REPORT);
        ComputeReport {
            why_not: "this build of Chitra has no graphics card support".into(),
            ..Default::default()
        }
    }
}

/// Where the last run went: "graphics card (name)" or "processor".
pub fn last_device() -> String {
    LAST_DEVICE.lock().map(|d| d.clone()).unwrap_or_default()
}

static LAST_DEVICE: Mutex<String> = Mutex::new(String::new());

// ----- loaded networks ----------------------------------------------------------

#[derive(Clone)]
enum Ready {
    Compact(Arc<compact::Net>),
    Dat(Arc<dat::Net>),
    Nerve(Arc<nerve::Net>),
    Rrdb(Arc<rrdb::Net>),
}

/// Only one model is kept in memory: the large ones are 64 MB each.
static LOADED: Mutex<Option<(Model, Ready)>> = Mutex::new(None);

fn forget_loaded() {
    *LOADED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    #[cfg(feature = "gpu")]
    gpu::forget();
}

fn not_installed(model: Model) -> String {
    format!(
        "the AI model '{}' is not installed: choose Download in the Upscale and sharpen \
         window, or run chitra-cli ai-model download {}",
        model.label(),
        model.id()
    )
}

fn read_weights(model: Model, file: &ModelFile) -> Result<Vec<u8>, String> {
    let dir = models_dir().ok_or("no config folder")?;
    let bytes = fs::read(dir.join(file.name)).map_err(|_| not_installed(model))?;
    if sha256_hex(&bytes) != file.sha256 {
        return Err(format!("{} is damaged; download it again", file.name));
    }
    Ok(bytes)
}

fn load(model: Model) -> Result<Ready, String> {
    let file = model.files()[0];
    let bytes = read_weights(model, file)?;
    let w = pth::Weights::parse(file.name, &bytes)?;
    Ok(match model {
        Model::Natural => Ready::Nerve(Arc::new(nerve::Net::load(&w)?)),
        Model::FacesSharp | Model::FacesFaithful => Ready::Dat(Arc::new(dat::Net::load(&w)?)),
        Model::Quick => Ready::Compact(Arc::new(compact::Net::load(&w)?)),
        Model::Fast => {
            let twin = model.files()[1];
            let b = read_weights(model, twin)?;
            let weak = compact::Net::load(&pth::Weights::parse(twin.name, &b)?)?;
            let general = compact::Net::load(&w)?;
            Ready::Compact(Arc::new(compact::Net::halfway(&general, &weak)?))
        }
        _ => {
            let net = rrdb::Net::load(&w)?;
            if net.scale() as u32 != model.scale() {
                return Err(format!("{} has the wrong scale", file.name));
            }
            Ready::Rrdb(Arc::new(net))
        }
    })
}

/// The network for `model`, loading it if needed.
fn ready(model: Model) -> Result<Ready, String> {
    let mut guard = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((m, net)) = guard.as_ref()
        && *m == model
    {
        return Ok(net.clone());
    }
    *guard = None;
    let net = load(model)?;
    *guard = Some((model, net.clone()));
    Ok(net)
}

impl Ready {
    fn scale(&self) -> usize {
        match self {
            Ready::Compact(_) | Ready::Nerve(_) | Ready::Dat(_) => 4,
            Ready::Rrdb(n) => n.scale(),
        }
    }

    /// Run on one tile on the processor.
    fn run_cpu(&self, rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
        match self {
            Ready::Compact(n) => n.run(rgb, w, h),
            Ready::Nerve(n) => n.run(rgb, w, h),
            Ready::Dat(n) => n.run(rgb, w, h),
            Ready::Rrdb(n) => n.run(rgb, w, h),
        }
    }
}

// ----- upscaling ----------------------------------------------------------------

/// Enlarge by the model's own scale (see `Model::scale`). `strength` 1 gives
/// the model's result; lower values blend it with a plain Lanczos3
/// enlargement, keeping more of the photo as it was. Alpha is enlarged
/// separately.
pub fn upscale(image: &DynamicImage, model: Model, strength: f32) -> Result<DynamicImage, String> {
    let rgb = enlarge(image.to_rgb32f(), model, strength)?;
    finish(image, DynamicImage::ImageRgb32F(rgb))
}

/// Enlarge with `model` only inside `area` (x, y, width, height in `image`
/// pixels), for the slow face models: the rest of the photo is enlarged with
/// Fast (or Lanczos3 when Fast is not installed), and the two are blended
/// across a margin around the area so no edge shows.
pub fn upscale_area(
    image: &DynamicImage,
    model: Model,
    area: (u32, u32, u32, u32),
    strength: f32,
) -> Result<DynamicImage, String> {
    if !installed(model) {
        return Err(not_installed(model));
    }
    let (w, h) = (image.width(), image.height());
    let s = model.scale();
    // The area, clipped to the photo.
    let (ax, ay) = (area.0.min(w), area.1.min(h));
    let (ax1, ay1) = (
        area.0.saturating_add(area.2).min(w),
        area.1.saturating_add(area.3).min(h),
    );
    let src = image.to_rgb32f();
    let rest = if Model::Fast.scale() == s && installed(Model::Fast) {
        enlarge(src.clone(), Model::Fast, strength)?
    } else {
        crate::resize::resize_with(
            &DynamicImage::ImageRgb32F(src.clone()),
            w * s,
            h * s,
            crate::resize::FilterType::Lanczos3,
        )
        .into_rgb32f()
    };
    if ax1 <= ax || ay1 <= ay {
        return finish(image, DynamicImage::ImageRgb32F(rest));
    }
    // The area with room around it: the model sees what is next to the
    // edges, and the blend has somewhere to go.
    let reach = AREA_FEATHER + AREA_CONTEXT;
    let (x0, y0) = (ax.saturating_sub(reach), ay.saturating_sub(reach));
    let (x1, y1) = ((ax1 + reach).min(w), (ay1 + reach).min(h));
    let crop = image::imageops::crop_imm(&src, x0, y0, x1 - x0, y1 - y0).to_image();
    let face = enlarge(crop, model, strength)?;
    let mut out = rest;
    let fw = face.width();
    // How much of the face result to use along one axis at output pixel
    // `v`: all of it inside the area, fading out across the feather.
    let weight = |v: u32, lo: u32, hi: u32| {
        let u = (v as f32 + 0.5) / s as f32;
        let d = (lo as f32 - u).max(u - hi as f32).max(0.0) / AREA_FEATHER as f32;
        let t = (1.0 - d).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let row = (w * s * 3) as usize;
    out.par_chunks_mut(row)
        .enumerate()
        .skip((y0 * s) as usize)
        .take(((y1 - y0) * s) as usize)
        .for_each(|(oy, line)| {
            let wy = weight(oy as u32, ay, ay1);
            if wy == 0.0 {
                return;
            }
            let fy = oy as u32 - y0 * s;
            for fx in 0..fw {
                let ox = x0 * s + fx;
                let k = wy * weight(ox, ax, ax1);
                if k == 0.0 {
                    continue;
                }
                let f = face.get_pixel(fx, fy).0;
                let o = &mut line[(ox * 3) as usize..][..3];
                for c in 0..3 {
                    o[c] += k * (f[c] - o[c]);
                }
            }
        });
    finish(image, DynamicImage::ImageRgb32F(out))
}

/// Input pixels over which a face area fades into the rest.
const AREA_FEATHER: u32 = 12;
/// Further input pixels the face model sees around the area.
const AREA_CONTEXT: u32 = 16;

/// Enlarge RGB with `model`, `strength` of the way from Lanczos3.
fn enlarge(src: Rgb32FImage, model: Model, strength: f32) -> Result<Rgb32FImage, String> {
    if !installed(model) {
        return Err(not_installed(model));
    }
    let net = ready(model)?;
    let (w, h) = (src.width() as usize, src.height() as usize);
    let s = net.scale();
    let (tile, pad) = tile_override().unwrap_or(model.tiling());

    #[cfg(feature = "gpu")]
    let gpu_out = if std::env::var_os("CHITRA_AI_CPU").is_none() && compute() != Compute::Processor
    {
        // wgpu panics on some driver failures (a lost device, for one);
        // treat that like any other GPU failure and use the processor.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu::upscale(&net, src.as_raw(), w, h, tile_override().map(|t| t.0), pad)
        }))
        .unwrap_or_else(|e| {
            let why = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("unknown error");
            gpu::give_up(why);
            None
        })
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_out: Option<(Vec<f32>, String)> = None;

    let out = match gpu_out {
        Some((out, name)) => {
            set_device(format!("graphics card ({name})"));
            out
        }
        None => {
            set_device("processor".into());
            pool().install(|| {
                tiled(src.as_raw(), w, h, s, tile, pad, model, |crop, pw, ph| {
                    net.run_cpu(crop, pw, ph)
                })
            })
        }
    };
    let (ow, oh) = (w * s, h * s);
    let mut rgb = ImageBuffer::<Rgb<f32>, _>::from_raw(ow as u32, oh as u32, out)
        .ok_or("internal size error")?;
    let strength = strength.clamp(0.0, 1.0);
    if strength < 1.0 {
        let plain = crate::resize::resize_with(
            &DynamicImage::ImageRgb32F(src),
            ow as u32,
            oh as u32,
            crate::resize::FilterType::Lanczos3,
        )
        .into_rgb32f();
        blend(&mut rgb, &plain, strength);
    }
    Ok(rgb)
}

/// `strength * ai + (1 - strength) * plain`, in place.
fn blend(ai: &mut [f32], plain: &[f32], strength: f32) {
    ai.par_chunks_mut(1 << 14)
        .zip(plain.par_chunks(1 << 14))
        .for_each(|(a, p)| {
            for (a, p) in a.iter_mut().zip(p) {
                *a = (strength * *a + (1.0 - strength) * p).clamp(0.0, 1.0);
            }
        });
}

/// Most cores the processor path uses. More rarely helps: on chips with
/// several core groups (chiplets), cores beyond one group mostly wait on
/// memory.
const MAX_THREADS: usize = 4;

/// The processor path's own threads, at most `MAX_THREADS`, at low priority.
/// Kept apart from the global pool so photo loading and thumbnails, which
/// use that pool, never wait behind a long upscale, and below everything
/// else so the rest of the computer stays responsive while it runs.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = std::env::var("CHITRA_AI_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(cores.min(MAX_THREADS));
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("chitra-ai-{i}"))
            .start_handler(|_| lower_priority())
            .build()
            .expect("AI thread pool")
    })
}

/// Run the calling thread at the lowest priority (Linux nice 19). Elsewhere
/// the system's own scheduling is left as it is.
fn lower_priority() {
    #[cfg(target_os = "linux")]
    {
        let _ = rustix::process::setpriority_process(Some(rustix::thread::gettid()), 19);
    }
}

fn set_device(d: String) {
    if let Ok(mut g) = LAST_DEVICE.lock() {
        *g = d;
    }
}

/// `CHITRA_AI_TILE=tile,pad` (for tests and tuning).
fn tile_override() -> Option<(usize, usize)> {
    let v = std::env::var("CHITRA_AI_TILE").ok()?;
    let (t, p) = v.split_once(',')?;
    Some((t.parse::<usize>().ok()?.max(16), p.parse().ok()?))
}

/// One tile of the work: its place in the input, and the padded area read.
pub(crate) struct Tile {
    /// The tile, in input pixels.
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    /// The area read around it (clipped to the photo, widened to a multiple
    /// of `fold` when the model folds its input).
    pub x0: usize,
    pub y0: usize,
    pub pw: usize,
    pub ph: usize,
}

pub(crate) fn tiles(w: usize, h: usize, tile: usize, pad: usize, fold: usize) -> Vec<Tile> {
    let mut out = Vec::new();
    for ty in 0..h.div_ceil(tile) {
        for tx in 0..w.div_ceil(tile) {
            let (x, y) = (tx * tile, ty * tile);
            let (tw, th) = (tile.min(w - x), tile.min(h - y));
            let x0 = x.saturating_sub(pad);
            let y0 = y.saturating_sub(pad);
            let pw = ((x + tw + pad).min(w) - x0).next_multiple_of(fold);
            let ph = ((y + th + pad).min(h) - y0).next_multiple_of(fold);
            out.push(Tile {
                x,
                y,
                w: tw,
                h: th,
                x0,
                y0,
                pw,
                ph,
            });
        }
    }
    out
}

/// The padded area of a tile as RGB, repeating the last row and column
/// where it reaches past the photo (only for folding models).
pub(crate) fn crop(src: &[f32], w: usize, h: usize, t: &Tile) -> Vec<f32> {
    let mut out = Vec::with_capacity(t.pw * t.ph * 3);
    for yy in 0..t.ph {
        let sy = (t.y0 + yy).min(h - 1);
        for xx in 0..t.pw {
            let sx = (t.x0 + xx).min(w - 1);
            out.extend_from_slice(&src[(sy * w + sx) * 3..][..3]);
        }
    }
    out
}

/// Copy a tile's own area out of its enlarged padded result into `out`.
pub(crate) fn place(out: &mut [f32], ow: usize, s: usize, t: &Tile, big: &[f32]) {
    let (bx, by, bw) = ((t.x - t.x0) * s, (t.y - t.y0) * s, t.pw * s);
    for yy in 0..t.h * s {
        let src = ((by + yy) * bw + bx) * 3;
        let dst = ((t.y * s + yy) * ow + t.x * s) * 3;
        out[dst..dst + t.w * s * 3].copy_from_slice(&big[src..src + t.w * s * 3]);
    }
}

#[allow(clippy::too_many_arguments)]
fn tiled(
    src: &[f32],
    w: usize,
    h: usize,
    s: usize,
    tile: usize,
    pad: usize,
    model: Model,
    run: impl Fn(&[f32], usize, usize) -> Vec<f32> + Sync,
) -> Vec<f32> {
    let fold = if model == Model::Best2x { 2 } else { 1 };
    let list = tiles(w, h, tile, pad, fold);
    let one = |t: &Tile| run(&crop(src, w, h, t), t.pw, t.ph);
    let (ow, oh) = (w * s, h * s);
    let mut out = vec![0f32; ow * oh * 3];
    // A large model's tile needs about 300 MB while it runs, so only two run
    // at once; each tile already uses every AI thread.
    // The face models need about half a gigabyte per tile; one at a time.
    let at_once = match model {
        Model::Quick | Model::Fast => usize::MAX,
        Model::FacesSharp | Model::FacesFaithful => 1,
        _ => 2,
    };
    for chunk in list.chunks(at_once.min(list.len().max(1))) {
        let done: Vec<Vec<f32>> = chunk.par_iter().map(one).collect();
        for (t, big) in chunk.iter().zip(done) {
            place(&mut out, ow, s, t, &big);
        }
    }
    out
}

/// The RGB result in the source's depth, with its alpha enlarged by Lanczos3.
fn finish(image: &DynamicImage, rgb: DynamicImage) -> Result<DynamicImage, String> {
    let (ow, oh) = (rgb.width(), rgb.height());
    let deep = matches!(
        image.color(),
        image::ColorType::L16
            | image::ColorType::La16
            | image::ColorType::Rgb16
            | image::ColorType::Rgba16
            | image::ColorType::Rgb32F
            | image::ColorType::Rgba32F
    );
    if image.color().has_alpha() {
        let rgba = image.to_rgba8();
        let alpha = image::GrayImage::from_fn(image.width(), image.height(), |x, y| {
            image::Luma([rgba.get_pixel(x, y)[3]])
        });
        let alpha = crate::resize::resize_with(
            &DynamicImage::ImageLuma8(alpha),
            ow,
            oh,
            crate::resize::FilterType::Lanczos3,
        )
        .to_luma8();
        let rgb8 = rgb.to_rgb8();
        let out = ImageBuffer::<Rgba<u8>, _>::from_fn(ow, oh, |x, y| {
            let p = rgb8.get_pixel(x, y);
            Rgba([p[0], p[1], p[2], alpha.get_pixel(x, y)[0]])
        });
        return Ok(DynamicImage::ImageRgba8(out));
    }
    Ok(if deep {
        DynamicImage::ImageRgb16(rgb.to_rgb16())
    } else {
        DynamicImage::ImageRgb8(rgb.to_rgb8())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_choice_round_trips() {
        for c in [
            Compute::Auto,
            Compute::Processor,
            Compute::Adapter("NVIDIA GeForce RTX 4070 Ti".into()),
        ] {
            assert_eq!(Compute::from_key(&c.key()), c);
        }
        // Anything unknown or empty means Automatic.
        assert_eq!(Compute::from_key(""), Compute::Auto);
        assert_eq!(Compute::from_key("gpu:"), Compute::Auto);
        assert_eq!(Compute::from_key("tpu"), Compute::Auto);
    }

    #[test]
    fn model_ids_round_trip() {
        for m in Model::ALL {
            assert_eq!(Model::from_id(m.id()), Some(m));
            assert!(!m.files().is_empty());
        }
        assert_eq!(Model::from_id("nope"), None);
    }

    #[test]
    fn tiles_cover_the_photo_once() {
        for fold in [1, 2] {
            let (w, h) = (301, 157);
            let list = tiles(w, h, 64, 10, fold);
            let mut hits = vec![0u8; w * h];
            for t in &list {
                assert!(t.pw % fold == 0 && t.ph % fold == 0);
                assert!(t.x0 <= t.x && t.y0 <= t.y);
                assert!(t.x0 + t.pw >= t.x + t.w && t.y0 + t.ph >= t.y + t.h);
                for y in t.y..t.y + t.h {
                    for x in t.x..t.x + t.w {
                        hits[y * w + x] += 1;
                    }
                }
            }
            assert!(hits.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn tiling_with_identity_matches_the_source() {
        let (w, h) = (37, 23);
        let src: Vec<f32> = (0..w * h * 3).map(|i| (i % 13) as f32 / 13.0).collect();
        // A 1x "model" that returns its crop: the tiles must reassemble it.
        let out = tiled(&src, w, h, 1, 8, 3, Model::Best2x, |c, _, _| c.to_vec());
        assert_eq!(out, src);
    }
}
