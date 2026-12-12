//! Decoding files into pixels. Everything here is pure Rust: `image` (with
//! `zune-jpeg` for JPEG) for the classic formats, Google's `jxl-rs` for JPEG XL
//! `heifer` for HEIF/HEIC and `oxideav-avif` for AVIF.

use std::fmt;
use std::io::{self, Cursor};
use std::path::Path;
use std::time::Duration;

use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::codecs::webp::WebPDecoder;
use image::metadata::Orientation;
use image::{
    AnimationDecoder, DynamicImage, ImageBuffer, ImageDecoder, ImageReader, Limits, RgbaImage,
};

use crate::format::Format;
use crate::metadata;

/// Largest single allocation a decoder may make (2 GiB, enough for ~500 MP RGBA).
pub(crate) const MAX_ALLOC: u64 = 2 << 30;
/// Animated files with more frames than this are shown as a still image.
const MAX_FRAMES: usize = 2000;
/// Bytes of all the frames of one animation together (each frame is a full
/// canvas in RGBA). Past this the file is shown as a still image: 2,000 frames
/// of a big canvas would otherwise use all the memory. It also caps one frame.
const MAX_ANIMATION_BYTES: usize = 768 << 20;

/// One frame of an animation, already composited onto the full canvas.
#[derive(Clone)]
pub struct Frame {
    pub image: RgbaImage,
    pub delay: Duration,
}

/// A decoded image plus the metadata Chitra cares about.
pub struct Decoded {
    pub format: Format,
    /// The still image (first frame for animations), with EXIF orientation applied.
    pub image: DynamicImage,
    /// All frames when the file is animated and animation was requested; otherwise empty.
    pub frames: Vec<Frame>,
    /// EXIF block in TIFF form, if the file has one.
    pub exif: Option<Vec<u8>>,
    /// Embedded ICC colour profile, if any.
    pub icc: Option<Vec<u8>>,
}

impl Decoded {
    pub fn is_animated(&self) -> bool {
        self.frames.len() > 1
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeOptions {
    /// Decode every frame of animated GIF, WebP, APNG and JPEG XL files.
    pub animation: bool,
}

#[derive(Debug)]
pub enum DecodeError {
    Io(io::Error),
    UnknownFormat,
    Invalid(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Io(e) => write!(f, "cannot read file: {e}"),
            DecodeError::UnknownFormat => f.write_str("not a supported image format"),
            DecodeError::Invalid(e) => write!(f, "cannot decode image: {e}"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<io::Error> for DecodeError {
    fn from(e: io::Error) -> Self {
        DecodeError::Io(e)
    }
}

impl From<image::ImageError> for DecodeError {
    fn from(e: image::ImageError) -> Self {
        DecodeError::Invalid(e.to_string())
    }
}

/// Work out the format of some bytes, trusting the content over the file name.
pub fn detect_format(data: &[u8], path: Option<&Path>) -> Option<Format> {
    Format::from_magic(data).or_else(|| path.and_then(Format::from_path))
}

pub fn decode_file(path: &Path, opts: DecodeOptions) -> Result<Decoded, DecodeError> {
    let data = std::fs::read(path)?;
    let format = detect_format(&data, Some(path)).ok_or(DecodeError::UnknownFormat)?;
    decode_bytes(&data, format, opts)
}

/// [`decode_bytes`] without the panic net: for fuzzing and tests, where a panic
/// inside a codec is a bug to find, not something to absorb.
#[doc(hidden)]
pub fn decode_unisolated(
    data: &[u8],
    format: Format,
    opts: DecodeOptions,
) -> Result<Decoded, DecodeError> {
    decode_unchecked(data, format, opts)
}

pub fn decode_bytes(
    data: &[u8],
    format: Format,
    opts: DecodeOptions,
) -> Result<Decoded, DecodeError> {
    crate::isolate(|| decode_unchecked(data, format, opts)).map_err(DecodeError::Invalid)?
}

fn decode_unchecked(
    data: &[u8],
    format: Format,
    opts: DecodeOptions,
) -> Result<Decoded, DecodeError> {
    match format {
        Format::JpegXl => decode_jxl(data, opts),
        Format::Heif => decode_heif(data),
        Format::Avif => decode_avif(data),
        _ => decode_with_image(data, format, opts),
    }
}

fn image_format(format: Format) -> image::ImageFormat {
    match format {
        Format::Jpeg => image::ImageFormat::Jpeg,
        Format::Png => image::ImageFormat::Png,
        Format::Gif => image::ImageFormat::Gif,
        Format::Bmp => image::ImageFormat::Bmp,
        Format::WebP => image::ImageFormat::WebP,
        Format::JpegXl => unreachable!("JPEG XL is decoded by jxl-rs"),
        Format::Heif => unreachable!("HEIF is decoded by heifer"),
        Format::Avif => unreachable!("AVIF is decoded by oxideav-avif"),
    }
}

fn animation_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_ANIMATION_BYTES as u64);
    limits
}

fn limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_ALLOC);
    limits
}

/// The size a GIF header declares for its screen (bytes 6..10, little-endian).
fn gif_screen(data: &[u8]) -> Option<(u32, u32)> {
    let h = data.get(6..10)?;
    Some((
        u32::from(u16::from_le_bytes([h[0], h[1]])),
        u32::from(u16::from_le_bytes([h[2], h[3]])),
    ))
}

fn decode_with_image(
    data: &[u8],
    format: Format,
    opts: DecodeOptions,
) -> Result<Decoded, DecodeError> {
    // The GIF decoder allocates its whole screen when it is created, before any
    // limit can apply, so a header claiming a huge screen is refused up front.
    if format == Format::Gif
        && let Some((w, h)) = gif_screen(data)
        && u64::from(w) * u64::from(h) * 4 > MAX_ALLOC
    {
        return Err(DecodeError::Invalid("image too large".into()));
    }
    let frames = if opts.animation {
        decode_animation(data, format)?
    } else {
        Vec::new()
    };

    let mut reader = ImageReader::with_format(Cursor::new(data), image_format(format));
    reader.limits(limits());
    let mut decoder = reader.into_decoder()?;
    let exif = decoder
        .exif_metadata()
        .ok()
        .flatten()
        .and_then(metadata::normalize_exif);
    let icc = decoder.icc_profile().ok().flatten();
    let orientation = match &exif {
        Some(exif) => metadata::orientation(exif),
        None => decoder.orientation().unwrap_or(Orientation::NoTransforms),
    };

    let image = if frames.len() > 1 {
        DynamicImage::ImageRgba8(frames[0].image.clone())
    } else {
        // `from_decoder` allocates the whole image without checking the
        // limits (a 34-byte BMP header can ask for 4 GB), so check here.
        if decoder.total_bytes() > MAX_ALLOC {
            return Err(DecodeError::Invalid("image too large".into()));
        }
        let mut image = DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        image
    };

    Ok(Decoded {
        format,
        image,
        frames: if frames.len() > 1 { frames } else { Vec::new() },
        exif,
        icc,
    })
}

/// HEIF/HEIC via `heifer` (pure Rust, no unsafe). The file's own crop,
/// rotation and mirror boxes are already applied, so the EXIF orientation tag
/// is ignored, as Apple and libheif do.
fn decode_heif(data: &[u8]) -> Result<Decoded, DecodeError> {
    // Same ceiling as the other decoders: MAX_ALLOC bytes of 8-bit RGBA.
    let options = heifer::Options::new()
        .with_max_threads(0)
        .with_max_pixels(MAX_ALLOC / 4);
    let heif = heifer::decode_with_options(data, &options)
        .map_err(|e| DecodeError::Invalid(e.to_string()))?;
    let (w, h) = (heif.width, heif.height);
    let invalid = || DecodeError::Invalid("decoded HEIF image has the wrong size".into());
    let image = if heif.bit_depth <= 8 {
        if heif.has_alpha {
            DynamicImage::ImageRgba8(
                ImageBuffer::from_raw(w, h, heif.to_rgba8()).ok_or_else(invalid)?,
            )
        } else {
            DynamicImage::ImageRgb8(
                ImageBuffer::from_raw(w, h, heif.to_rgb8()).ok_or_else(invalid)?,
            )
        }
    } else {
        // 10- and 12-bit photos keep their precision as 16-bit.
        let max = u32::from(heif.max_value()).max(1);
        let scale = |v: u16| (u32::from(v) * 65535 / max) as u16;
        if heif.has_alpha {
            let px = heif.data.iter().map(|&v| scale(v)).collect();
            DynamicImage::ImageRgba16(ImageBuffer::from_raw(w, h, px).ok_or_else(invalid)?)
        } else {
            let px = heif
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [scale(p[0]), scale(p[1]), scale(p[2])])
                .collect();
            DynamicImage::ImageRgb16(ImageBuffer::from_raw(w, h, px).ok_or_else(invalid)?)
        }
    };
    let meta = heifer::read_metadata(data).ok();
    let (exif, icc) = match meta {
        Some(m) => (m.exif.and_then(metadata::normalize_exif), m.icc_profile),
        None => (None, None),
    };
    Ok(Decoded {
        format: Format::Heif,
        image,
        frames: Vec::new(),
        exif,
        icc,
    })
}

/// AVIF via `oxideav-avif` (pure Rust, no unsafe, with its own AV1 decoder).
/// Alpha, grids and the crop, rotation and mirror boxes are applied by the
/// crate; higher bit depths are reduced to 8 bits.
fn decode_avif(data: &[u8]) -> Result<Decoded, DecodeError> {
    // The decoder can spread tiles over several threads; by default it uses one.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let options = oxideav_avif::DecodeOptions::default().with_threads(Some(threads));
    let avif = oxideav_avif::decode_with(data, &options)
        .map_err(|e| DecodeError::Invalid(e.to_string()))?;
    let (w, h) = (avif.width(), avif.height());
    if u64::from(w) * u64::from(h) * 4 > MAX_ALLOC {
        return Err(DecodeError::Invalid("image too large".into()));
    }
    let invalid = || DecodeError::Invalid("decoded AVIF image has the wrong size".into());
    let rgba = ImageBuffer::from_raw(w, h, avif.to_rgba8()).ok_or_else(invalid)?;
    let image = if avif.has_alpha() {
        DynamicImage::ImageRgba8(rgba)
    } else {
        DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba).to_rgb8())
    };
    Ok(Decoded {
        format: Format::Avif,
        image,
        frames: Vec::new(),
        exif: avif
            .metadata
            .exif
            .clone()
            .and_then(metadata::normalize_exif),
        icc: avif.metadata.icc.clone(),
    })
}

fn decode_animation(data: &[u8], format: Format) -> Result<Vec<Frame>, DecodeError> {
    let frames = match format {
        Format::Gif => {
            let mut decoder = GifDecoder::new(Cursor::new(data))?;
            decoder.set_limits(animation_limits())?;
            collect_frames(decoder.into_frames())
        }
        Format::WebP => {
            let mut decoder = WebPDecoder::new(Cursor::new(data))?;
            decoder.set_limits(animation_limits())?;
            if !decoder.has_animation() {
                return Ok(Vec::new());
            }
            collect_frames(decoder.into_frames())
        }
        Format::Png => {
            let mut decoder = PngDecoder::new(Cursor::new(data))?;
            decoder.set_limits(animation_limits())?;
            if !decoder.is_apng()? {
                return Ok(Vec::new());
            }
            collect_frames(decoder.apng()?.into_frames())
        }
        _ => return Ok(Vec::new()),
    };
    // A broken animation still shows its first frame via the still-image path.
    Ok(frames.unwrap_or_default())
}

fn collect_frames(frames: image::Frames<'_>) -> Result<Vec<Frame>, DecodeError> {
    collect_frames_within(frames, MAX_ANIMATION_BYTES)
}

/// The frames, or none at all (so the file shows as a still image) when they
/// would together take more than `budget` bytes.
fn collect_frames_within(
    frames: image::Frames<'_>,
    budget: usize,
) -> Result<Vec<Frame>, DecodeError> {
    let mut out = Vec::new();
    let mut total = 0usize;
    for frame in frames.take(MAX_FRAMES + 1) {
        let frame = frame?;
        let (num, den) = frame.delay().numer_denom_ms();
        let ms = num.checked_div(den).unwrap_or(0);
        let image = frame.into_buffer();
        total = total.saturating_add(image.as_raw().len());
        if total > budget {
            return Ok(Vec::new());
        }
        out.push(Frame {
            delay: normalize_delay(ms),
            image,
        });
    }
    if out.len() > MAX_FRAMES {
        out.truncate(1);
    }
    Ok(out)
}

/// Browsers treat very short delays as 100 ms; do the same so old GIFs play at
/// their intended speed.
fn normalize_delay(ms: u32) -> Duration {
    Duration::from_millis(if ms <= 10 { 100 } else { ms as u64 })
}

/// Lets jxl-rs spread its work over the rayon thread pool; single-threaded it
/// is about 4x slower on large photos.
struct RayonRunner;

impl jxl::api::JxlParallelRunner for RayonRunner {
    fn run(
        &mut self,
        num: usize,
        fun: &jxl::api::JxlParallelRunnerFun<'_>,
    ) -> jxl::error::Result<()> {
        use rayon::prelude::*;
        (0..num).into_par_iter().try_for_each(fun)
    }

    fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

fn jxl_err(e: jxl::error::Error) -> DecodeError {
    DecodeError::Invalid(e.to_string())
}

fn truncated() -> DecodeError {
    DecodeError::Invalid("truncated JPEG XL file".into())
}

fn decode_jxl(data: &[u8], opts: DecodeOptions) -> Result<Decoded, DecodeError> {
    use jxl::api::{
        Endianness, Event, ExtraChannel, JxlAuxBoxType, JxlBitDepth, JxlColorType, JxlDataFormat,
        JxlDecoder, JxlDecoderOptions, JxlPixelFormat,
    };

    let mut input: &[u8] = data;
    let mut runner = RayonRunner;
    let mut options = JxlDecoderOptions::default();
    options.request_aux_boxes = vec![JxlAuxBoxType::EXIF];
    // Refuse images over ~1 gigasample so a hostile file cannot exhaust memory.
    options.sample_limit = Some(1 << 30);

    let mut decoder = JxlDecoder::new(options);
    // Read the headers: basic info and the color profiles.
    loop {
        if jxl_event(&mut decoder, &mut input, &mut runner, None)? == Event::BasicInfo {
            break;
        }
    }

    let info = decoder
        .basic_info()
        .ok_or_else(|| DecodeError::Invalid("JPEG XL header is incomplete".into()))?
        .clone();
    let (w, h) = info.size;
    let (w32, h32) = (
        u32::try_from(w).map_err(|_| DecodeError::Invalid("image too large".into()))?,
        u32::try_from(h).map_err(|_| DecodeError::Invalid("image too large".into()))?,
    );
    let grayscale = decoder
        .current_pixel_format()
        .is_some_and(|f| f.color_type.is_grayscale());
    let alpha = info
        .extra_channels
        .iter()
        .any(|c| c.ec_type == ExtraChannel::Alpha);
    let animated = opts.animation && info.animation.is_some();

    // Pick the output layout: RGBA8 for animations, otherwise keep bit depth.
    #[derive(Clone, Copy, PartialEq)]
    enum Out {
        U8,
        U16,
        F32,
    }
    let depth = match info.bit_depth {
        _ if animated => Out::U8,
        JxlBitDepth::Float { .. } => Out::F32,
        JxlBitDepth::Int { bits_per_sample } if bits_per_sample <= 8 => Out::U8,
        JxlBitDepth::Int { .. } => Out::U16,
    };
    let (grayscale, alpha) = if animated || depth == Out::F32 {
        (false, true)
    } else {
        (grayscale, alpha)
    };
    let color_type = match (grayscale, alpha) {
        (true, false) => JxlColorType::Grayscale,
        (true, true) => JxlColorType::GrayscaleAlpha,
        (false, false) => JxlColorType::Rgb,
        (false, true) => JxlColorType::Rgba,
    };
    let channels = color_type.samples_per_pixel();
    let data_format = match depth {
        Out::U8 => JxlDataFormat::U8 { bit_depth: 8 },
        Out::U16 => JxlDataFormat::U16 {
            endianness: Endianness::native(),
            bit_depth: 16,
        },
        Out::F32 => JxlDataFormat::F32 {
            endianness: Endianness::native(),
        },
    };
    decoder
        .set_pixel_format(JxlPixelFormat {
            color_type,
            color_data_format: Some(data_format),
            extra_channel_format: vec![None; info.extra_channels.len()],
        })
        .map_err(jxl_err)?;
    // Only report a profile when it is not plain sRGB, so sRGB files don't
    // gain a synthesized ICC block when converted.
    let icc = {
        use jxl::api::{JxlColorEncoding, JxlColorProfile};
        let srgb = |gray| JxlColorProfile::Simple(JxlColorEncoding::srgb(gray));
        match decoder.output_color_profile() {
            Some(profile) if *profile != srgb(true) && *profile != srgb(false) => {
                profile.try_as_icc().map(|p| p.into_owned())
            }
            _ => None,
        }
    };

    let samples = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| DecodeError::Invalid("image too large".into()))?;
    let bytes_per_sample = match depth {
        Out::U8 => 1,
        Out::U16 => 2,
        Out::F32 => 4,
    };
    // Decoding writes raw bytes; 16-bit and float samples are converted after.
    if (samples * bytes_per_sample) as u64 > MAX_ALLOC {
        return Err(DecodeError::Invalid("image too large".into()));
    }

    let mut frames: Vec<Frame> = Vec::new();
    let mut still: Option<DynamicImage> = None;
    let mut more_frames = true;
    while more_frames {
        // Up to the next frame's header (or the end of the file).
        loop {
            match jxl_event(&mut decoder, &mut input, &mut runner, None)? {
                Event::FrameHeader => break,
                Event::Complete => {
                    more_frames = false;
                    break;
                }
                _ => {}
            }
        }
        if !more_frames {
            break;
        }
        let duration_ms = decoder
            .frame_header()
            .and_then(|f| f.duration)
            .unwrap_or(0.0);

        let (image, more) = match depth {
            Out::U8 => {
                let mut buf = vec![0u8; samples];
                let more = decode_jxl_frame(&mut decoder, &mut input, &mut runner, &mut buf, h)?;
                (buffer_to_dynamic(w32, h32, channels, buf)?, more)
            }
            Out::U16 => {
                let mut raw = vec![0u8; samples * 2];
                let more = decode_jxl_frame(&mut decoder, &mut input, &mut runner, &mut raw, h)?;
                let buf: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                (buffer16_to_dynamic(w32, h32, channels, buf)?, more)
            }
            Out::F32 => {
                let mut raw = vec![0u8; samples * 4];
                let more = decode_jxl_frame(&mut decoder, &mut input, &mut runner, &mut raw, h)?;
                let buf: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let img = image::Rgba32FImage::from_raw(w32, h32, buf)
                    .ok_or_else(|| DecodeError::Invalid("unexpected JPEG XL buffer size".into()))?;
                (DynamicImage::ImageRgba32F(img), more)
            }
        };
        more_frames = more;

        if animated {
            frames.push(Frame {
                image: image.into_rgba8(),
                delay: normalize_delay(duration_ms.round().max(0.0) as u32),
            });
            if !more_frames || frames.len() > MAX_FRAMES {
                break;
            }
        } else {
            still = Some(image);
            break;
        }
    }
    // EXIF may sit after the image in the container: tell the decoder the
    // input is all here and read on to the end, unless it is already found.
    let mut exif = jxl_exif(decoder.aux_boxes(JxlAuxBoxType::EXIF));
    if exif.is_none() && !more_frames {
        decoder.close_input();
        while !matches!(
            jxl_event(&mut decoder, &mut input, &mut runner, None),
            Ok(Event::Complete) | Err(_)
        ) {}
        exif = jxl_exif(decoder.aux_boxes(JxlAuxBoxType::EXIF));
    }
    if frames.len() > MAX_FRAMES {
        frames.truncate(1);
    }

    let image = match still {
        Some(img) => img,
        None => DynamicImage::ImageRgba8(
            frames
                .first()
                .map(|f| f.image.clone())
                .ok_or_else(|| DecodeError::Invalid("JPEG XL file has no frames".into()))?,
        ),
    };
    if frames.len() <= 1 {
        frames.clear();
    }
    Ok(Decoded {
        format: Format::JpegXl,
        image,
        frames,
        exif,
        icc,
    })
}

/// One step of the decoder. It stops at the next event; when it needs input
/// that is not there (the whole file is in `input`), the file is truncated.
fn jxl_event(
    decoder: &mut jxl::api::JxlDecoder,
    input: &mut &[u8],
    runner: &mut RayonRunner,
    mut buffers: Option<&mut [jxl::api::JxlOutputBuffer]>,
) -> Result<jxl::api::Event, DecodeError> {
    use jxl::api::Event;
    let mut left = input.len();
    loop {
        match decoder
            .process(input, buffers.as_deref_mut(), Some(&mut *runner))
            .map_err(jxl_err)?
        {
            // It asked for more and took nothing: nothing more will come.
            Event::NeedMoreInput { .. } if input.is_empty() || input.len() == left => {
                return Err(truncated());
            }
            Event::NeedMoreInput { .. } => left = input.len(),
            event => return Ok(event),
        }
    }
}

/// Decodes the current frame (after its header) into `buf`; whether more
/// frames follow.
fn decode_jxl_frame(
    decoder: &mut jxl::api::JxlDecoder,
    input: &mut &[u8],
    runner: &mut RayonRunner,
    buf: &mut [u8],
    height: usize,
) -> Result<bool, DecodeError> {
    use jxl::api::{Event, JxlOutputBuffer};

    let bytes_per_row = buf.len() / height.max(1);
    let mut output = JxlOutputBuffer::new(buf, height, bytes_per_row);
    loop {
        match jxl_event(
            decoder,
            input,
            runner,
            Some(std::slice::from_mut(&mut output)),
        )? {
            Event::FrameComplete { has_more_frames } => return Ok(has_more_frames),
            Event::Complete => {
                return Err(DecodeError::Invalid("JPEG XL frame ended early".into()));
            }
            _ => {}
        }
    }
}

/// EXIF box payload is a 4-byte offset followed by the TIFF data.
fn jxl_exif(boxes: &[jxl::api::JxlAuxBox]) -> Option<Vec<u8>> {
    let b = boxes.iter().find(|b| !b.is_compressed())?;
    let raw = b.raw_data();
    let offset = u32::from_be_bytes(raw.get(..4)?.try_into().ok()?) as usize;
    let tiff = raw.get(4usize.checked_add(offset)?..)?;
    metadata::normalize_exif(tiff.to_vec())
}

fn buffer_to_dynamic(
    w: u32,
    h: u32,
    channels: usize,
    buf: Vec<u8>,
) -> Result<DynamicImage, DecodeError> {
    let bad = || DecodeError::Invalid("unexpected JPEG XL buffer size".into());
    Ok(match channels {
        1 => DynamicImage::ImageLuma8(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        2 => DynamicImage::ImageLumaA8(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        3 => DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        _ => DynamicImage::ImageRgba8(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
    })
}

fn buffer16_to_dynamic(
    w: u32,
    h: u32,
    channels: usize,
    buf: Vec<u16>,
) -> Result<DynamicImage, DecodeError> {
    let bad = || DecodeError::Invalid("unexpected JPEG XL buffer size".into());
    Ok(match channels {
        1 => DynamicImage::ImageLuma16(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        2 => DynamicImage::ImageLumaA16(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        3 => DynamicImage::ImageRgb16(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
        _ => DynamicImage::ImageRgba16(ImageBuffer::from_raw(w, h, buf).ok_or_else(bad)?),
    })
}

/// Read only the header to get dimensions cheaply (used by `chitra info`).
pub fn dimensions(path: &Path) -> Result<(u32, u32, Format), DecodeError> {
    let data = std::fs::read(path)?;
    let format = detect_format(&data, Some(path)).ok_or(DecodeError::UnknownFormat)?;
    if format == Format::JpegXl {
        use jxl::api::{Event, JxlDecoder, JxlDecoderOptions};
        let mut input: &[u8] = &data;
        let mut runner = RayonRunner;
        let mut decoder = JxlDecoder::new(JxlDecoderOptions::default());
        while jxl_event(&mut decoder, &mut input, &mut runner, None)? != Event::BasicInfo {}
        let (w, h) = decoder
            .basic_info()
            .ok_or_else(|| DecodeError::Invalid("JPEG XL header is incomplete".into()))?
            .size;
        return Ok((w as u32, h as u32, format));
    }
    let reader = ImageReader::with_format(Cursor::new(&data), image_format(format));
    let (w, h) = reader.into_dimensions()?;
    Ok((w, h, format))
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use image::codecs::gif::{GifDecoder, GifEncoder};

    fn gif(frames: u8, side: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = GifEncoder::new(&mut buf);
            for i in 0..frames {
                let img = RgbaImage::from_pixel(side, side, image::Rgba([i * 40, 9, 9, 255]));
                enc.encode_frame(image::Frame::new(img)).unwrap();
            }
        }
        buf
    }

    #[test]
    fn a_bmp_declaring_a_huge_image_is_refused_without_allocating_it() {
        // Found by the fuzzer: this 34-byte file made the decoder ask for 4 GB.
        let data = [
            0x42, 0x4d, 0x4d, 0x26, 0x4d, 0xf4, 0x01, 0x00, 0x00, 0x3d, 0x32, 0x53, 0x00, 0x00,
            0x0c, 0x00, 0x00, 0x00, 0x00, 0x53, 0x00, 0xf4, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x4c,
        ];
        let r = decode_bytes(&data, Format::Bmp, DecodeOptions::default());
        assert!(matches!(r, Err(DecodeError::Invalid(ref m)) if m.contains("too large")));
    }

    #[test]
    fn a_gif_declaring_a_huge_screen_is_refused_without_allocating_it() {
        // Found by the fuzzer: the header alone made the decoder ask for gigabytes.
        let mut data = gif(1, 4);
        data[6..10].copy_from_slice(&[0xE0, 0xA0, 0xE0, 0xB3]); // 41184 x 46048
        assert_eq!(gif_screen(&data), Some((41184, 46048)));
        for animation in [false, true] {
            let opts = DecodeOptions { animation };
            let r = decode_bytes(&data, Format::Gif, opts);
            assert!(matches!(r, Err(DecodeError::Invalid(ref m)) if m.contains("too large")));
        }
        assert_eq!(gif_screen(b"GIF89a"), None);
        // An ordinary GIF still decodes.
        assert!(decode_bytes(&gif(2, 8), Format::Gif, DecodeOptions::default()).is_ok());
    }

    #[test]
    fn an_animation_over_its_memory_budget_is_shown_as_a_still() {
        let data = gif(3, 32);
        let frame_bytes = 32 * 32 * 4;
        let all = collect_frames_within(
            GifDecoder::new(Cursor::new(&data)).unwrap().into_frames(),
            3 * frame_bytes,
        )
        .unwrap();
        assert_eq!(all.len(), 3);
        let none = collect_frames_within(
            GifDecoder::new(Cursor::new(&data)).unwrap().into_frames(),
            2 * frame_bytes,
        )
        .unwrap();
        assert!(
            none.is_empty(),
            "over budget: no animation, the still shows"
        );
    }
}
