//! Command-line interface: `chitra convert`, `chitra info` and `chitra passport`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use chitra::convert::{self, ConflictPolicy, ConvertOptions, Outcome};
use chitra::decode::{self, DecodeOptions};
use chitra::format::Format;
use chitra::metadata;
use chitra::passport;
use chitra::resize::ResizeSpec;

pub const USAGE: &str = "\
Chitra - fast photo viewer and batch converter

USAGE:
    chitra [FILE|FOLDER]              Open the viewer
    chitra convert [OPTIONS] INPUT... Convert files or folders
    chitra info FILE...               Show format, size and EXIF
    chitra passport [OPTIONS] FILE    Make a passport or visa photo
    chitra ai-model [list|download MODEL...|import FILE...]
                                      Get the optional AI upscaling models
                                      (downloaded with curl)
    chitra --help | --version

    chitra-cli convert|info|passport  Same, as a console program for scripts
                                     (cmd and PowerShell wait for it)

FORMATS: jpg, jxl (JPEG XL), png, gif, bmp, webp, avif
         (HEIC/HEIF files can be converted from, not to)

CONVERT OPTIONS:
    -t, --to FORMAT          Output format (required)
    -q, --quality N          Quality 1-100 for JPEG, WebP, JPEG XL and AVIF,
                             default 90; for GIF, palette quality
        --lossless           Lossless WebP / JPEG XL
        --reencode-jpeg      JPEG to JPEG XL: re-encode the pixels instead of
                             repacking the JPEG data losslessly
    -s, --resize SIZE        2048 = longest side, 50% = scale, 1920x1080 = fit in box
        --upscale            Allow --resize to enlarge small images
        --scale N            Enlarge 1x, 2x, 3x or 4x (Lanczos3), for old or
                             small photos; not with --resize
        --ai                 Enlarge with an AI model instead
                             of Lanczos3: sharper, real-looking detail, but
                             slow. Uses the graphics card when it can.
        --ai-model MODEL     fast (default), natural, quick, best, faces,
                             faces-faithful, best-2x, faithful or drawings;
                             see chitra-cli ai-model list.
                             Download first: chitra-cli ai-model download MODEL
        --ai-strength N      How much of the AI result to use, 0-100 (default
                             100); lower keeps more of the photo as it was
        --ai-area X,Y,W,H    With the faces models: run the model only on this
                             part of the photo (say, the face) and Fast on the
                             rest, blended at the edges; much quicker
        --denoise N          Reduce grain and JPEG colour blotches first,
                             0-100 (try 30)
        --brighten N         Lift shadows and mid-tones, 0-100 (try 30);
                             black and white stay put. Not with --ai
        --sharpen PERCENT    Sharpen by this amount, 0-300 (try 80)
        --sharpen-radius PX  Sharpen radius in output pixels (default: by scale,
                             1.0 at 1x up to 2.2 at 4x)
        --sharpen-threshold N  Leave brightness changes under N (0-255) mostly
                             alone, so noise and JPEG blocks stay quiet (default 3)
    -o, --out DIR            Output folder (default: next to each input)
    -n, --rename PATTERN     Output name without extension (default {name})
                             Tokens: {name} {parent} {n} {n:03} {ext}
    -r, --recursive          Include sub-folders (mirrored under --out)
        --on-conflict MODE   rename (default), skip or overwrite
        --strip-metadata     Do not copy EXIF / colour profile
  --strip-location     Keep the EXIF but remove the GPS location
        --no-animation       Write only the first frame of animated GIFs
    -j, --jobs N             Parallel workers (default: all cores)
        --dry-run            Show what would be written, change nothing
        --quiet              Only print the summary and errors

NOTES:
    WebP and JPEG XL are written lossy unless --lossless is given (builds
    without the lossy-encoders feature always write them lossless).
    JPEG files converted to JPEG XL are repacked: about 20% smaller, no
    quality loss, and quality settings don't apply. Photos that are resized
    or rotated by their EXIF orientation are re-encoded instead.
    EXIF orientation is applied to the pixels, so outputs always display upright.

PASSPORT OPTIONS:
    -c, --country ID         Photo size: uk, eu, us, india, india-visa,
                             canada, australia, china, japan (--list shows all)
                             or custom with --size and --head
        --size WxH           Custom photo size in mm, such as 40x50
        --head MIN-MAX       Custom head height (chin to crown) in mm, such as 30-34
        --crown X,Y          Pixel at the top of the head (required)
        --chin X,Y           Pixel at the bottom of the chin (required)
        --sheet PAPER        Print sheet instead of one photo: 6x4, 15x10,
                             7x5, a4 or letter (300 dpi, with cutting guides)
        --no-straighten      Keep the photo's tilt
        --max-kb N           Lower the JPEG quality until the file fits in N KB
                             (india: 250 by default for one photo)
    -o, --out FILE           Output JPEG (default: NAME-passport-ID.jpg)
        --list               List the photo sizes

EXAMPLES:
    chitra convert photos/ --to webp --out web/ --resize 2048
    chitra convert *.png --to jpg -q 85 --rename \"holiday_{n:03}\"
    chitra convert scans/ -r --to jxl --out archive/
    chitra convert old/ --to jpg --scale 2 --denoise 30 --sharpen 80 --rename \"{name}_2x\"
    chitra passport me.jpg -c uk --crown 1520,610 --chin 1530,1640 --sheet 6x4
";

pub fn version() -> String {
    let lossy = if chitra::encode::LOSSY_ENCODERS {
        " (lossy WebP/JXL encoders)"
    } else {
        ""
    };
    format!("chitra {}{lossy}", env!("CARGO_PKG_VERSION"))
}

fn parse_convert(
    args: Vec<OsString>,
) -> Result<(ConvertOptions, Vec<PathBuf>, bool, bool), lexopt::Error> {
    use lexopt::prelude::*;

    let mut parser = lexopt::Parser::from_args(args);
    let mut format: Option<Format> = None;
    let mut opts = ConvertOptions::new(Format::Png);
    let mut inputs = Vec::new();
    let mut dry_run = false;
    let mut quiet = false;
    let mut scale: Option<u32> = None;
    let mut sharpen: Option<f32> = None;
    let mut radius: Option<f32> = None;
    let mut threshold: Option<f32> = None;
    let mut denoise: Option<f32> = None;
    let mut brighten: Option<f32> = None;
    let mut ai = false;
    let mut ai_strength: Option<f32> = None;
    let mut ai_model: Option<chitra::ai::Model> = None;
    let mut ai_area: Option<(u32, u32, u32, u32)> = None;

    while let Some(arg) = parser.next()? {
        match arg {
            Short('t') | Long("to") | Long("format") => {
                format = Some(parser.value()?.parse_with(|s| s.parse::<Format>())?);
            }
            Short('q') | Long("quality") => {
                let q: u8 = parser.value()?.parse()?;
                if !(1..=100).contains(&q) {
                    return Err("quality must be between 1 and 100".into());
                }
                opts.quality = q;
            }
            Short('s') | Long("resize") => {
                opts.resize = Some(parser.value()?.parse_with(|s| s.parse::<ResizeSpec>())?);
            }
            Long("upscale") => opts.upscale = true,
            Long("scale") => {
                let v = parser.value()?.string()?;
                let n: u32 = v
                    .trim()
                    .trim_end_matches(['x', 'X'])
                    .parse()
                    .map_err(|_| "--scale must be 1, 2, 3 or 4")?;
                if !(1..=4).contains(&n) {
                    return Err("--scale must be 1, 2, 3 or 4".into());
                }
                scale = Some(n);
            }
            Long("sharpen") => {
                let v = parser.value()?.string()?;
                let p: f32 = v
                    .trim()
                    .trim_end_matches('%')
                    .parse()
                    .map_err(|_| "--sharpen takes a number, such as 80")?;
                if !(0.0..=300.0).contains(&p) {
                    return Err("--sharpen must be between 0 and 300".into());
                }
                sharpen = Some(p / 100.0);
            }
            Long("sharpen-radius") => {
                let r: f32 = parser.value()?.parse()?;
                if !(0.1..=10.0).contains(&r) {
                    return Err("--sharpen-radius must be between 0.1 and 10".into());
                }
                radius = Some(r);
            }
            Long("ai") => ai = true,
            Long("ai-model") => {
                let v = parser.value()?.string()?;
                ai_model = Some(chitra::ai::Model::from_id(&v).ok_or_else(|| {
                    format!(
                        "unknown --ai-model '{v}' (fast, natural, quick, best, faces, faces-faithful, best-2x, faithful or drawings)"
                    )
                })?);
            }
            Long("ai-strength") => {
                let n: f32 = parser.value()?.parse()?;
                if !(0.0..=100.0).contains(&n) {
                    return Err("--ai-strength must be between 0 and 100".into());
                }
                ai_strength = Some(n / 100.0);
            }
            Long("ai-area") => {
                let v = parser.value()?.string()?;
                let n: Vec<u32> = v
                    .split(',')
                    .map(|p| p.trim().parse())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--ai-area takes X,Y,WIDTH,HEIGHT in pixels")?;
                let [x, y, w, h] = n[..] else {
                    return Err("--ai-area takes X,Y,WIDTH,HEIGHT in pixels".into());
                };
                if w == 0 || h == 0 {
                    return Err("--ai-area must have a width and height".into());
                }
                ai_area = Some((x, y, w, h));
            }
            Long("denoise") => {
                let d: f32 = parser.value()?.parse()?;
                if !(0.0..=100.0).contains(&d) {
                    return Err("--denoise must be between 0 and 100".into());
                }
                denoise = Some(d);
            }
            Long("brighten") => {
                let b: f32 = parser.value()?.parse()?;
                if !(0.0..=100.0).contains(&b) {
                    return Err("--brighten must be between 0 and 100".into());
                }
                brighten = Some(b);
            }
            Long("sharpen-threshold") => {
                let t: f32 = parser.value()?.parse()?;
                if !(0.0..=255.0).contains(&t) {
                    return Err("--sharpen-threshold must be between 0 and 255".into());
                }
                threshold = Some(t);
            }
            Long("lossless") => opts.lossless = true,
            Long("reencode-jpeg") => opts.jpeg_repack = false,
            Short('o') | Long("out") => opts.out_dir = Some(PathBuf::from(parser.value()?)),
            Short('n') | Long("rename") => opts.rename = parser.value()?.string()?,
            Short('r') | Long("recursive") => opts.recursive = true,
            Long("on-conflict") => {
                opts.conflict = parser
                    .value()?
                    .parse_with(|s| s.parse::<ConflictPolicy>())?;
            }
            Long("strip-metadata") => opts.keep_metadata = false,
            Long("keep-metadata") => opts.keep_metadata = true,
            Long("strip-location") => opts.strip_location = true,
            Long("no-animation") => opts.keep_animation = false,
            Short('j') | Long("jobs") => opts.jobs = parser.value()?.parse()?,
            Long("dry-run") => dry_run = true,
            Long("quiet") => quiet = true,
            Short('h') | Long("help") => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            Value(v) => inputs.push(PathBuf::from(v)),
            _ => return Err(arg.unexpected()),
        }
    }
    opts.format = format.ok_or("missing --to FORMAT (jpg, jxl, png, gif, bmp, webp or avif)")?;
    if inputs.is_empty() {
        return Err("no input files or folders given".into());
    }
    if scale.is_some()
        || sharpen.is_some()
        || radius.is_some()
        || threshold.is_some()
        || denoise.is_some()
        || brighten.is_some()
        || ai
        || ai_model.is_some()
        || ai_strength.is_some()
        || ai_area.is_some()
    {
        if opts.resize.is_some() {
            return Err("use either --resize or --scale/--sharpen, not both".into());
        }
        let mut e = chitra::enhance::EnhanceOptions::new(scale.unwrap_or(1));
        e.amount = sharpen.unwrap_or(0.0);
        if let Some(r) = radius {
            e.radius = r;
        }
        if let Some(t) = threshold {
            e.threshold = t;
        }
        e.denoise = denoise.unwrap_or(0.0);
        e.brighten = brighten.unwrap_or(0.0);
        e.ai = ai || ai_strength.is_some() || ai_model.is_some();
        if e.ai && e.brighten > 0.0 {
            return Err("--brighten works with the classic method, not with --ai".into());
        }
        if let Some(m) = ai_model {
            e.ai_model = m;
        }
        if let Some(n) = ai_strength {
            e.ai_strength = n;
        }
        if ai_area.is_some() {
            if !e.ai_model.is_face() {
                return Err("--ai-area works with --ai-model faces or faces-faithful".into());
            }
            e.ai_area = ai_area;
        }
        if e.ai && scale.is_none() {
            let s = e.ai_model.scale();
            e.scale = s;
            e.radius = chitra::enhance::default_radius(s);
        }
        opts.enhance = Some(e);
    }
    Ok((opts, inputs, dry_run, quiet))
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

pub fn run_convert(args: Vec<OsString>) -> ExitCode {
    let (opts, inputs, dry_run, quiet) = match parse_convert(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}\n\nRun 'chitra convert --help' for usage.");
            return ExitCode::from(2);
        }
    };
    for input in &inputs {
        if !input.exists() {
            eprintln!("error: {} does not exist", input.display());
            return ExitCode::from(2);
        }
    }

    let jobs = convert::plan(&inputs, &opts);
    if jobs.is_empty() {
        eprintln!("No supported images found.");
        return ExitCode::from(1);
    }

    if dry_run {
        for job in &jobs {
            match &job.skip {
                Some(reason) => println!("skip  {}  ({reason})", job.input.display()),
                None => println!("{}  ->  {}", job.input.display(), job.output.display()),
            }
        }
        println!("{} file(s) planned, nothing written (dry run).", jobs.len());
        return ExitCode::SUCCESS;
    }

    let total = jobs.len();
    let done = AtomicUsize::new(0);
    let report = convert::run(jobs, &opts, |r| {
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        match &r.outcome {
            Outcome::Converted {
                width,
                height,
                in_bytes,
                out_bytes,
            } => {
                if !quiet {
                    println!(
                        "[{n}/{total}] {} -> {} ({width}x{height}, {} -> {}, {} ms)",
                        r.job.input.display(),
                        r.job.output.display(),
                        human_bytes(*in_bytes),
                        human_bytes(*out_bytes),
                        r.elapsed.as_millis()
                    );
                }
            }
            Outcome::Skipped(why) => {
                if !quiet {
                    println!("[{n}/{total}] skipped {} ({why})", r.job.input.display());
                }
            }
            Outcome::Failed(why) => {
                eprintln!("[{n}/{total}] FAILED {}: {why}", r.job.input.display())
            }
        }
    });

    let (bin, bout) = report.bytes();
    println!(
        "\nDone in {:.2} s: {} converted, {} skipped, {} failed. {} -> {}.",
        report.elapsed.as_secs_f64(),
        report.converted(),
        report.skipped(),
        report.failed(),
        human_bytes(bin),
        human_bytes(bout)
    );
    if report.failed() > 0 {
        eprintln!("\nFailures:");
        for r in &report.results {
            if let Outcome::Failed(why) = &r.outcome {
                eprintln!("  {}: {why}", r.job.input.display());
            }
        }
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn parse_point(s: &str) -> Result<(f32, f32), String> {
    let bad = || format!("invalid point '{s}' (use X,Y in pixels)");
    let (x, y) = s.split_once(',').ok_or_else(bad)?;
    let x: f32 = x.trim().parse().map_err(|_| bad())?;
    let y: f32 = y.trim().parse().map_err(|_| bad())?;
    if !(x.is_finite() && y.is_finite()) {
        return Err(bad());
    }
    Ok((x, y))
}

fn parse_pair(s: &str, sep: char, what: &str) -> Result<(f32, f32), String> {
    let bad = || format!("invalid {what} '{s}'");
    let (a, b) = s.split_once(sep).ok_or_else(bad)?;
    let a: f32 = a.trim().parse().map_err(|_| bad())?;
    let b: f32 = b.trim().parse().map_err(|_| bad())?;
    Ok((a, b))
}

struct PassportArgs {
    input: PathBuf,
    spec: passport::PhotoSpec,
    max_kb: Option<u32>,
    marks: passport::Marks,
    sheet: Option<passport::Paper>,
    straighten: bool,
    out: Option<PathBuf>,
}

fn parse_passport(args: Vec<OsString>) -> Result<Option<PassportArgs>, lexopt::Error> {
    use lexopt::prelude::*;

    let mut parser = lexopt::Parser::from_args(args);
    let mut input = None;
    let mut country: Option<String> = None;
    let mut size = None;
    let mut head = None;
    let mut max_kb = None;
    let mut crown = None;
    let mut chin = None;
    let mut sheet = None;
    let mut straighten = true;
    let mut out = None;
    while let Some(arg) = parser.next()? {
        match arg {
            Short('c') | Long("country") => country = Some(parser.value()?.string()?),
            Long("size") => {
                size = Some(parser.value()?.parse_with(|s| parse_pair(s, 'x', "size"))?)
            }
            Long("head") => {
                head = Some(
                    parser
                        .value()?
                        .parse_with(|s| parse_pair(s, '-', "head range"))?,
                )
            }
            Long("max-kb") => {
                let kb: u32 = parser.value()?.parse()?;
                if kb == 0 {
                    return Err("--max-kb must be at least 1".into());
                }
                max_kb = Some(kb);
            }
            Long("crown") => crown = Some(parser.value()?.parse_with(parse_point)?),
            Long("chin") => chin = Some(parser.value()?.parse_with(parse_point)?),
            Long("sheet") => {
                sheet = Some(
                    parser
                        .value()?
                        .parse_with(|s| s.parse::<passport::Paper>())?,
                )
            }
            Long("no-straighten") => straighten = false,
            Short('o') | Long("out") => out = Some(PathBuf::from(parser.value()?)),
            Long("list") => {
                for s in passport::SPECS {
                    println!(
                        "{:<11} {:<30} {}, head {}-{} mm, {}",
                        s.id,
                        s.name,
                        s.size_label(),
                        s.head_mm.0,
                        s.head_mm.1,
                        s.background
                    );
                }
                println!("custom      Custom size                    --size WxH --head MIN-MAX");
                return Ok(None);
            }
            Short('h') | Long("help") => {
                print!("{USAGE}");
                return Ok(None);
            }
            Value(v) if input.is_none() => input = Some(PathBuf::from(v)),
            _ => return Err(arg.unexpected()),
        }
    }
    let marks = passport::Marks {
        crown: crown.ok_or("missing --crown X,Y (the top of the head)")?,
        chin: chin.ok_or("missing --chin X,Y (the bottom of the chin)")?,
    };
    if !marks.valid() {
        return Err("--chin must be below --crown".into());
    }
    let id = country.ok_or("missing --country (run 'chitra passport --list')")?;
    let spec = if id.eq_ignore_ascii_case("custom") {
        let (w, h) = size.ok_or("--country custom needs --size WxH")?;
        passport::custom(w, h, head.ok_or("--country custom needs --head MIN-MAX")?)?
    } else {
        if size.is_some() || head.is_some() {
            return Err("--size and --head are only for --country custom".into());
        }
        *passport::spec(&id)
            .ok_or_else(|| format!("unknown country '{id}'; run 'chitra passport --list'"))?
    };
    Ok(Some(PassportArgs {
        input: input.ok_or("no input photo given")?,
        max_kb: max_kb.or(if sheet.is_none() { spec.max_kb } else { None }),
        spec,
        marks,
        sheet,
        straighten,
        out,
    }))
}

pub fn run_passport(args: Vec<OsString>) -> ExitCode {
    let a = match parse_passport(args) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}\n\nRun 'chitra passport --help' for usage.");
            return ExitCode::from(2);
        }
    };
    let decoded = match decode::decode_file(&a.input, DecodeOptions::default()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {}: {e}", a.input.display());
            return ExitCode::from(1);
        }
    };
    let mut layout = passport::Layout::new(&a.spec, a.marks);
    layout.straighten = a.straighten;
    let (image, dpi, copies) = match a.sheet {
        Some(paper) => {
            let opts = passport::SheetOptions::new(paper);
            let (w, h) = a.spec.pixels_at(opts.dpi);
            let photo = passport::render(&decoded.image, &a.spec, &layout, w, h);
            let (sheet, n) = passport::print_sheet(&photo, &a.spec, &opts);
            if n == 0 {
                eprintln!(
                    "error: a {} photo does not fit on {}",
                    a.spec.size_label(),
                    paper.name()
                );
                return ExitCode::from(1);
            }
            (sheet, opts.dpi, n)
        }
        None => {
            let (w, h) = a.spec.single_pixels();
            let photo = passport::render(&decoded.image, &a.spec, &layout, w, h);
            (photo, passport::dpi_of(h, a.spec.height_mm), 1)
        }
    };
    let out = a.out.unwrap_or_else(|| {
        let stem = a.input.file_stem().unwrap_or_default().to_string_lossy();
        let kind = if a.sheet.is_some() {
            "sheet"
        } else {
            "passport"
        };
        a.input
            .with_file_name(format!("{stem}-{kind}-{}.jpg", a.spec.id))
    });
    let result = passport::encode_jpeg(&image, dpi, a.max_kb)
        .map_err(|e| e.to_string())
        .and_then(|buf| std::fs::write(&out, buf).map_err(|e| e.to_string()));
    match result {
        Ok(()) => {
            println!(
                "{} -> {} ({}x{}, {} cop{}, {}, {:.0} dpi)",
                a.input.display(),
                out.display(),
                image.width(),
                image.height(),
                copies,
                if copies == 1 { "y" } else { "ies" },
                a.spec.name,
                dpi
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: cannot write {}: {e}", out.display());
            ExitCode::from(1)
        }
    }
}

pub fn run_info(args: Vec<OsString>) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: chitra info FILE...");
        return ExitCode::from(2);
    }
    let mut failed = false;
    for arg in args {
        let path = PathBuf::from(arg);
        println!("{}", path.display());
        match decode::decode_file(&path, DecodeOptions { animation: true }) {
            Ok(d) => {
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                println!("  Format:     {}", d.format);
                println!("  Dimensions: {} x {}", d.image.width(), d.image.height());
                println!("  Pixels:     {:?}", d.image.color());
                println!("  File size:  {}", human_bytes(size));
                if d.is_animated() {
                    let ms: u128 = d.frames.iter().map(|f| f.delay.as_millis()).sum();
                    println!(
                        "  Animation:  {} frames, {:.2} s",
                        d.frames.len(),
                        ms as f64 / 1000.0
                    );
                }
                if d.icc.is_some() {
                    println!("  ICC:        embedded profile");
                }
                if let Some(exif) = &d.exif {
                    for (k, v) in metadata::readable_fields(exif) {
                        println!("  {k:<11} {v}");
                    }
                }
            }
            Err(e) => {
                println!("  error: {e}");
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// `chitra ai-model`: list, download or import the optional AI model files.
pub fn run_ai_model(args: Vec<OsString>) -> ExitCode {
    use chitra::ai::{self, Model};
    let mut args = args.into_iter();
    let cmd = args.next().and_then(|a| a.into_string().ok());
    let mb = |b: u64| (b as f64 / 1e6).round() as u64;
    match cmd.as_deref().unwrap_or("list") {
        "list" | "status" => {
            let dir = ai::models_dir();
            println!(
                "AI upscaling models (folder: {}):\n",
                dir.as_ref()
                    .map(|d| d.display().to_string())
                    .unwrap_or_else(|| "none".into())
            );
            for m in Model::ALL {
                println!(
                    "  {:<9} {:>3} MB  {:<13} {}",
                    m.id(),
                    mb(m.download_bytes()),
                    if ai::installed(m) {
                        "installed"
                    } else {
                        "not installed"
                    },
                    m.about()
                );
            }
            println!(
                "\nGet one with 'chitra-cli ai-model download MODEL', or download its file(s)\n\
                 by hand and run 'chitra-cli ai-model import FILE...':"
            );
            for m in Model::ALL {
                for f in m.files() {
                    println!("  {}", f.url);
                }
            }
            if Model::ALL.into_iter().any(ai::installed) {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "download" => {
            let names: Vec<String> = args.filter_map(|a| a.into_string().ok()).collect();
            let mut models = Vec::new();
            for n in &names {
                if n == "all" {
                    models.extend(Model::ALL);
                    continue;
                }
                match Model::from_id(n) {
                    Some(m) => models.push(m),
                    None => {
                        eprintln!(
                            "error: unknown model '{n}' (fast, natural, quick, best, faces, faces-faithful, best-2x, faithful, drawings or all)"
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            if models.is_empty() {
                models.push(Model::Fast);
            }
            for m in models {
                println!(
                    "Downloading the {} model (about {} MB)...",
                    m.label(),
                    mb(m.download_bytes())
                );
                if let Err(e) = ai::download(m) {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
            println!("Done.");
            ExitCode::SUCCESS
        }
        "import" => {
            let files: Vec<PathBuf> = args.map(PathBuf::from).collect();
            if files.is_empty() {
                eprintln!("error: give the downloaded model files");
                return ExitCode::from(2);
            }
            match ai::import(&files) {
                Ok(n) => {
                    println!("Imported {n} file(s).");
                    for m in Model::ALL.into_iter().filter(|&m| ai::installed(m)) {
                        println!("  {} is ready", m.label());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("error: unknown ai-model command '{other}' (use list, download or import)");
            ExitCode::from(2)
        }
    }
}
