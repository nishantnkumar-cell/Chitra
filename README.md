# Chitra

A fast, small, memory-safe photo viewer and batch converter for Windows and
Linux (KDE Plasma and GNOME); a macOS (Apple Silicon) version is in progress.
Use the installer, or run the portable `.exe` without installing anything.

**Documentation:** [User guide](docs/USER_GUIDE.md) ·
[Building and packaging](docs/BUILDING.md) · [Security policy](SECURITY.md)

Formats: **JPEG, JPEG XL, PNG, GIF, BMP, WebP, AVIF**, including animated GIF,
WebP, APNG and JPEG XL. **HEIC/HEIF** photos (as taken by iPhones) open too,
and can be converted to any of the other formats; Chitra does not write HEIF.
**Phone videos** (MP4 and MOV from Android phones and iPhones, H.264 or HEVC)
play in the viewer with sound; see [Videos](#videos).

## Install

Download the files from the
[latest release](https://github.com/nishantnkumar-cell/Chitra/releases/latest),
or pick a version on the
[Releases page](https://github.com/nishantnkumar-cell/Chitra/releases). No
GitHub account is needed. Builds marked **Pre-release** are test builds.

| System | File |
| --- | --- |
| Windows 10 or 11, installer | `Chitra-Setup-<version>-x64.exe` |
| Windows, portable (no install) | `chitra.exe`, and `chitra-cli.exe` for scripts |
| Linux, Flatpak | `Chitra-<version>-x86_64.flatpak` |
| Linux, tarball | `chitra-<version>-linux-x86_64.tar.gz` |

### Windows

Run `Chitra-Setup-<version>-x64.exe` (Windows 10 or 11, 64-bit). It installs
for your account without needing admin rights; the first page also offers an
install for all users. You get:

- Chitra in the Start menu, and a desktop icon if you tick it;
- Chitra under **Open with** for JPEG, JPEG XL, PNG, GIF, BMP, WebP, AVIF, HEIC
  and phone videos (MP4, MOV, M4V, 3GP), and
  **Browse with Chitra** on folders (on Windows 11 it is under "Show more
  options"). Windows only lets you change your default photo app yourself:
  Open with, then Choose another app, then Always;
- `chitra-cli.exe` next to `chitra.exe` for scripted conversion;
- an uninstaller in Settings, then Apps.

The installer is not code-signed yet, so Windows SmartScreen may say it is
from an unknown publisher: click **More info**, then **Run anyway**. The plan
for signing is in [docs/CODE_SIGNING.md](docs/CODE_SIGNING.md).

CI builds the installer on every push (the `chitra-windows-installer`
artifact) from `installer/chitra.iss` with [Inno Setup](https://jrsoftware.org/isinfo.php).
Pushing a tag such as `v0.1.0` drafts a GitHub release with the installer and
both exes attached; it stays a draft until someone publishes it.

### Linux (KDE Plasma and GNOME)

**Flatpak** (any distribution with Flatpak, such as Fedora, openSUSE, Kubuntu
or KDE neon; on Ubuntu run `sudo apt install flatpak` first):

```
flatpak install --user Chitra-<version>-x86_64.flatpak
```

**Debian / Ubuntu package** (Ubuntu 24.04 or later, Debian 13 or later;
installs system-wide and can check for updates itself):

```
sudo apt install ./chitra_<version>_amd64.deb      # sudo apt remove chitra removes it
```

**Arch Linux** (and CachyOS, EndeavourOS, Manjaro): build a native package
from source with the PKGBUILD in the repository (needs `base-devel`):

```
git clone https://github.com/nishantnkumar-cell/Chitra && cd Chitra/packaging/arch
makepkg -si                                       # sudo pacman -R chitra removes it
```

**Tarball** (no Flatpak needed; installs into `~/.local`, no root):

```
tar xzf chitra-<version>-linux-x86_64.tar.gz
chitra-<version>-linux-x86_64/install.sh        # --uninstall removes it
```

The Open and Save dialogs come from the desktop portal, which KDE Plasma and
GNOME install by default. On a minimal system or WSL, install it yourself or
the dialogs will not open, for example on Ubuntu:
`sudo apt install xdg-desktop-portal xdg-desktop-portal-gtk`
(`xdg-desktop-portal-kde` on Plasma).

Either way Chitra appears in the app menu and under **Open With** in Dolphin and
Files for every format it reads. On both desktops it:

- runs natively on Wayland (X11 still works);
- follows the desktop's light or dark style live when the theme is "Same as
  system";
- uses the desktop's own Open and Save dialogs (through the desktop portal);
- moves deleted photos to the desktop's Trash;
- on GNOME, draws a GNOME-style title bar (drag to move, double-click to
  maximize); on KDE Plasma, KWin draws its usual one.

The Flatpak has no network access, so it cannot download AI models or check
for updates: get model files in a browser and use **Choose files…**. It can read and write your home folder and
external drives (`/media`, `/run/media`, `/mnt`) so the folder browser and batch
converter work anywhere you keep photos. Builds target x86-64-v2 CPUs (Intel
since 2008, AMD since 2011) and use faster AVX2 code at run time where the CPU
has it. CI builds all three packages on every push (the `chitra-linux-x86_64`
artifact) and checks that they install and run.

## Viewer

Open a photo by double-clicking it (set Chitra as the default app or use
"Open with"), by dragging it onto the window, or with `Ctrl+O`.
Chitra lists the rest of the folder and you move through it with the keyboard.

| Key | Action |
|---|---|
| Right, Space, PgDn | Next photo (wraps around) |
| Left, Backspace, PgUp | Previous photo |
| Home / End | First / last photo |
| G or Enter | Switch between photo and thumbnail grid |
| Mouse wheel, wheel tilt, mouse Back/Forward | Previous / next photo (when zoomed in, the wheel zooms; changeable in Settings) |
| Right-click | Back to fit-to-window, so the wheel changes photo again |
| Ctrl+wheel, + / - | Zoom (in the grid: thumbnail size) |
| 0 / 1 | Fit to window / actual pixels |
| Drag | Pan when zoomed in |
| R / Shift+R | Rotate view right / left |
| F, F11, Ctrl+Cmd+F (Mac), double-click | Full screen |
| I | Info panel with EXIF (camera, lens, exposure, GPS) |
| S | Slideshow (3 s per photo by default) |
| [ and ] | Fewer or more seconds per photo (1 to 60), also in Settings |
| Delete, Cmd+Backspace (Mac) | Move to Recycle Bin (asks first) |
| F2 | Rename the photo (the extension stays) |
| Right-click a thumbnail | Open, Rename, Move to Recycle Bin |
| Ctrl+C / Ctrl+Shift+C | Copy image / copy file path |
| Ctrl+O / Ctrl+Shift+O | Open file / open folder |
| Ctrl+S | Convert dialog |
| Ctrl+P (Cmd+P on Mac) | Print |
| Ctrl+E | Upscale and sharpen |
| Ctrl+Shift+P | Passport photo |
| Ctrl+, | Settings |
| F5 | Refresh folder |
| F1 | Shortcut list |
| Esc | Leave full screen, close a dialog, or quit |

**Menu** at the end of the toolbar lists every command with its shortcut,
plus the user guide, problem reports, **Check for updates** and **About
Chitra** (version, licences, third-party credits, system information).

**Settings** (**Menu > Settings** or `Ctrl+,`) holds the slideshow timer, what the
mouse wheel does (next/previous photo, zoom, or both), whether right-click
returns to fit and whether wheel tilt and Back/Forward change photo, sorting
(name in natural order, date modified, size, type; ascending or descending),
the folder overview and thumbnail size, and the theme: **Same as Windows**
(the default), **Light** or **Dark**. Changes apply at once and are saved in
`%APPDATA%\Chitra\settings.ini` on Windows and `~/.config/Chitra/settings.ini`
on Linux.

**Folder overview:** open a folder that has sub-folders and Chitra shows one
row per sub-folder with its first photos (as many as fit the window), then an
**Open folder** tile that browses it. Photos directly in the folder get the
first row. Click a photo to view it; the arrow keys and wheel then move
through that photo's folder. **Up** (or Backspace, or the mouse Back button,
in the overview) goes to the parent folder, and **Folders** in the toolbar
switches between the overview and the plain thumbnail grid. Folders with no
photos and no sub-folders are left out.
EXIF orientation is applied automatically.

**Why it feels fast:** the window opens before anything is decoded; the
current photo is decoded first, then the next two and the previous one in the
background, so arrow keys usually show an image that is already on the GPU.
Photos are decoded at screen size and only reloaded at full resolution when
you zoom in. Holding an arrow key cancels decodes you have already skipped.

## Printing

**Print** in the toolbar (or `Ctrl+P`, `Cmd+P` on a Mac) prints the photo
being viewed, turned the way it is shown, as large as fits on the paper. It
is turned to match the paper (landscape photos on portrait paper go
sideways), and transparent parts print white.

- **Windows**: the standard Windows Print dialog (printer, paper, copies),
  printed through GDI, so every printer driver works.
- **Linux**: the desktop's own print dialog on KDE Plasma and GNOME, through
  the print portal, so it works in the Flatpak without extra permissions.
  Desktops without a print portal get Chitra's dialog below.
- **macOS**: Chitra's own dialog (printer, paper, fit or fill, copies) that
  sends the job to the Mac's printers with CUPS (`lp`). It can also save the
  page as a PDF.

## Videos

Videos from Android phones and iPhones (`.mp4`, `.mov`, `.m4v`, `.3gp`) sit in
the folder next to the photos, with a play mark on their thumbnails. Open one
and it plays with sound; the bar at the bottom has play/pause, a position
slider, the time, mute and volume, and hides while the video plays and the
mouse is still. Moving to another file stops the video.

| Key | Action |
|---|---|
| Space or K, or click the video | Play / pause |
| Shift+Left / Shift+Right | Back / forward 5 seconds |
| M | Mute |
| Right / Left | Next / previous file, as for photos |

Chitra does not decode video itself. It hands the file to the player that
comes with the operating system, which decodes with the graphics card where it
can: **Media Foundation** on Windows, **AVFoundation** on macOS and
**GStreamer** on Linux. So no video codec is added to Chitra (the Windows exe
grows by about 110 KB), and a video plays in Chitra exactly when it plays in
the system's own video app:

- **H.264 with AAC sound** (most Android phones, WhatsApp, older iPhones)
  plays everywhere.
- **HEVC (H.265)**, which iPhones record by default and many Android phones
  use for 4K, plays on macOS and on Linux with the libav plugins. Windows
  needs the **HEVC Video Extensions** from the Microsoft Store (many PCs come
  with the free "from Device Manufacturer" version); without them Chitra
  says so.
- On Linux, H.264 and HEVC need `gstreamer1.0-libav` (Ubuntu, Debian) or
  `gstreamer1-libav` (Fedora, from RPM Fusion); KDE Plasma and GNOME usually
  have it. The Flatpak gets the codecs from the Freedesktop runtime's codec
  extension.

Phone videos recorded upright are shown upright. Converting is for photos;
videos are left out of batch conversion.

## Batch converter

From the viewer: **Convert** (or `Ctrl+S`) converts the current photo or the
whole folder. **Include sub-folders** (on by default) takes the photos in every
sub-folder too; with an output folder, the same sub-folders are made there.
Hidden folders, and an output folder inside the source, are left out. From a terminal or script, use `chitra-cli.exe`, the console
build of the same commands (cmd and PowerShell wait for it and get its exit
code; `chitra.exe` is a windowed app, so they return to the prompt at once):

```
chitra-cli convert photos\ --to webp --out web\ --resize 2048
chitra-cli convert *.png --to jpg -q 85 --rename "holiday_{n:03}"
chitra-cli convert scans\ -r --to jxl --out archive\
chitra-cli convert iphone\*.heic --to jpg
chitra-cli info photo.jpg
```

Exit codes: 0 all converted, 1 some files failed (or none were found), 2 bad arguments.

| Option | Meaning |
|---|---|
| `-t, --to FORMAT` | jpg, jxl, png, gif, bmp, webp, avif (HEIC can be read, not written) |
| `-q, --quality N` | 1-100 for JPEG, WebP, JPEG XL and AVIF (default 90); palette quality for GIF |
| `--lossless` | Lossless WebP / JPEG XL (see below) |
| `--reencode-jpeg` | JPEG to JPEG XL: re-encode the pixels instead of repacking the JPEG |
| `-s, --resize SIZE` | `2048` longest side, `50%`, or `1920x1080` box; never enlarges unless `--upscale` |
| `--scale N` | Enlarge 1x, 2x, 3x or 4x (Lanczos3); not with `--resize` |
| `--denoise N` | Reduce grain and JPEG colour blotches first, 0-100 (try 30) |
| `--brighten N` | Lift shadows and mid-tones, 0-100 (try 30); not with `--ai` |
| `--sharpen PERCENT` | Sharpen 0-300 (try 80); see [Upscale and sharpen](#upscale-and-sharpen) |
| `--sharpen-radius PX` | Sharpen radius in output pixels (default: by scale) |
| `--sharpen-threshold N` | Sharpen brightness changes under N (0-255) less (default 3) |
| `--ai` | Upscale with an optional AI model, on the graphics card when there is one |
| `--ai-model MODEL` | `fast` (default), `natural`, `quick`, `best`, `faces`, `faces-faithful`, `best-2x`, `faithful` or `drawings`; download it first with `chitra-cli ai-model download MODEL` |
| `--ai-strength N` | How much of the AI result to use, 0-100 (default 100); lower keeps more of the photo as it was |
| `--ai-area X,Y,W,H` | With `faces` or `faces-faithful`: run the model only on this part of the photo (the face) and Fast on the rest |
| `-o, --out DIR` | Output folder (default: next to each input) |
| `-n, --rename PATTERN` | Tokens `{name}` `{parent}` `{n}` `{n:03}` `{ext}` |
| `-r, --recursive` | Include sub-folders; the structure is mirrored under `--out` |
| `--on-conflict MODE` | `rename` (default, adds `_1`), `skip`, `overwrite` |
| `--strip-metadata` | Don't copy EXIF and colour profile |
| `--no-animation` | Only the first frame of animations |
| `-j, --jobs N` | Parallel workers (default: all cores) |
| `--dry-run` | Show what would be written |
| `--quiet` | Only print the summary and errors |

AVIF encoding is much slower than the other formats (several seconds for a
12-megapixel photo); batches still use every core.

Conversions run in parallel, write through a temporary file (so a failure
never leaves a half-written file or damages an input being overwritten), and
end with a report listing any failures. EXIF orientation is applied to the
pixels and reset in the copied EXIF, so outputs always display upright.

## Upscale and sharpen

**Enhance** in the toolbar (or `Ctrl+E`) enlarges the current photo 1x, 2x, 3x
or 4x and sharpens it, for old or small photos such as 960 x 1280 phone
pictures. The window shows the original and the result side by side; drag
either one to move both, use the wheel to zoom, and double-click to switch
between fit and 100%. Only the part on screen is worked out, so the preview
keeps up while you move the sliders.

- **Size**: 1x (sharpen only) to 4x. Enlarging uses Lanczos3, the sharpest of
  the usual resampling filters.
- **Reduce noise**: 0 to 100 (30 by default). Smooths grain and the colour
  blotches of old JPEGs before enlarging, keeping edges sharp, so the
  enlargement and the sharpening don't make the noise worse. Too high looks
  waxy.
- **Brighten**: 0 to 100 (off by default). Lifts the shadows and mid-tones
  of dark photos; black and white stay as they are, so nothing burns out.
  Classic method only.
- **Sharpen**: 0 to 300%; 80% is a good start. The sharpening works on
  brightness only, so colours do not fringe.
- **Radius**: the size of the detail to bring out. **Auto** picks one for the
  size (1.0 px at 1x up to 2.2 px at 4x).
- **Ignore noise below**: small changes in brightness (grain, JPEG blocks) are
  sharpened less. Raise it for noisy or heavily compressed photos.

**Save** writes this photo or every photo in the folder as JPEG, JPEG XL or
PNG, named `{name}_2x` (and so on) by default, next to the originals or in a
folder you choose. **Include sub-folders** works as in the converter. The Classic method does not invent detail; it makes
enlargements smooth and crisp, and stays fast and small.

### AI method (optional)

**Method: AI** uses neural networks to rebuild detail and remove noise and
JPEG artefacts while enlarging. They run inside Chitra in plain Rust, on the
graphics card when there is one (Vulkan on Windows and Linux, DirectX 12 on
Windows, Metal on macOS) and otherwise on the processor, with no Python, CUDA
or ONNX runtime needed. Pick one under **AI model**:

| Model | Download | Good for |
|---|---|---|
| **Fast** | 10 MB | The default: quick and clean, also on faces; skin can look a little smooth (Real-ESRGAN general-x4v3) |
| **Natural** | 7 MB | More natural skin and texture than Fast; cleans up JPEG damage and old photos ([NERVE](https://huggingface.co/Phips/NERVE), fidelity version) |
| **Quick** | 1 MB | Quickest; for photos in good condition ([4xLSDIRCompactC3](https://huggingface.co/Phips/4xLSDIRCompactC3)) |
| **Best** | 33 MB | Most detail without invented texture; much slower ([4xNomos8kSC](https://huggingface.co/Phips/4xNomos8kSC)) |
| **Faces** | 154 MB | Portraits: sharp eyes, lashes and lips, adding some detail that was not in the photo; very slow, so best for small photos ([4xFaceUpDAT](https://huggingface.co/Phips/4xFaceUpDAT)) |
| **Faces (faithful)** | 154 MB | Portraits, staying closer to the photo; very slow ([4xFFHQDAT](https://huggingface.co/Phips/4xFFHQDAT)) |
| **Best 2x** | 67 MB | Real-ESRGAN's full model trained for 2x |
| **Faithful** | 67 MB | Real-ESRGAN before its sharpening training: invents the least texture; softer |
| **Drawings** | 18 MB | Drawings, cartoons and anime: clean lines and flat colour (Real-ESRGAN) |

No model is part of the Chitra download. The first time you pick one,
**Download** fetches it (from Hugging Face, or the Real-ESRGAN releases on
GitHub) into the Chitra settings folder (`%APPDATA%\Chitra\models`,
`~/Library/Application Support/Chitra/models` or `~/.config/Chitra/models`)
and checks its SHA-256. Without internet access (the Flatpak has none),
download the file yourself (`chitra-cli ai-model list` prints the links) and
use **Choose files…**.

- **AI strength**: how much of the AI result to use (100% by default).
  Lower values mix in a plain Lanczos3 enlargement, which keeps eyes, faces
  and fine detail closer to the photo when a model changes them too much.
- **Sharpen** starts at 0% for AI, since the result is already sharp.

Each model works at its own size (4x, or 2x for Best 2x) and the result is
then resized to the size you chose. On the processor the AI is much slower
than Classic: on a 4-core processor a 1600 x 1200 photo at 4x takes about
25 seconds with Fast, 40 with Natural and 14 with Quick, and the Best,
Faithful and Best 2x models take ten to twenty times longer than Natural,
so use them on a graphics card or for small photos. The two Faces models
are slower still: about ten minutes per megapixel of the original on four
processor cores, much less on a graphics card. To save time, zoom the
preview in on the face and click **Use the part in view**: the Faces model
then runs only there (outlined), the rest of the photo uses Fast, and the
two are blended at the edges. The
preview shows a smaller area for AI, and the window says whether the graphics
card or the processor was used. Files are named `{name}_2x_ai` and so on.

From the command line, `--scale` and `--sharpen` work with any output format,
and `--ai` switches to the AI method (at the model's own size unless
`--scale` says otherwise):

```
chitra-cli convert old\ --to jpg --scale 2 --denoise 30 --sharpen 80 --rename "{name}_2x"
chitra-cli ai-model download fast best
chitra-cli convert old\ --to png --ai --ai-strength 80 --rename "{name}_4x_ai"
chitra-cli convert old\ --to png --ai-model best --scale 2 --rename "{name}_2x_best"
```

`chitra-cli ai-model list` shows each model and whether it is installed,
`chitra-cli ai-model download all` gets every model, and
`chitra-cli ai-model import FILE...` installs files you downloaded yourself.
In the Enhance window, **Run the AI on** says whether the AI will use a
graphics card or the processor, and after each preview shows what it really
used. Leave it on **Automatic** (the fastest card, a discrete one before an
integrated one) or pick a card yourself, or **Processor only**, if
previews are slow or Automatic chose the wrong card. **Look again** searches
for cards again after a driver install. Your choice is remembered.
Setting `CHITRA_AI_CPU=1` still keeps the AI off the graphics card.

## Passport photos

**Passport** in the toolbar (or `Ctrl+Shift+P`) turns the current photo into a
passport or visa photo. Click the top of the head (the crown, not the top of
the hair), then the bottom of the chin; drag either marker to adjust, or
right-click to start again. Chitra scales the head to the middle of the
allowed size, straightens a tilted head, centres it, and shows a live preview
with the head guides drawn on it. Then save either:

- a **print sheet** at 300 dpi with grey cutting guides on 6 x 4 in,
  15 x 10 cm, 7 x 5 in, A4 or US Letter paper (for example 8 UK photos on a
  6 x 4 in print), or
- **one photo** as a JPEG for online applications, at the official pixel size
  where there is one (India 630 x 810, US 1200 x 1200) and 600 dpi otherwise.

**Print…** sends the sheet or photo straight to a printer at its exact
physical size, never scaled to the paper, so the photos come out at the
official size. Files are JPEGs tagged with their print resolution, so printing at actual
size gives the right physical size, and carry no EXIF (no location or camera
data). A slider moves the head size within the allowed range, and any area
the photo does not cover is filled with a colour you pick. For upload forms
with a size limit, **At most N KB** lowers the JPEG quality until the file
fits (on by default at 250 KB for India). **Custom size** takes any photo and
head size in mm.

| ID | Photo | Size | Head (chin to crown) |
|---|---|---|---|
| `uk` | United Kingdom passport | 35 x 45 mm | 29-34 mm |
| `eu` | EU passport / Schengen visa | 35 x 45 mm | 32-36 mm |
| `us` | United States passport / visa | 2 x 2 in | 1-1 3/8 in |
| `india` | India passport (2025 rules) | 35 x 45 mm | 36-38 mm |
| `india-visa` | India visa / OCI | 2 x 2 in | 1-1 3/8 in |
| `canada` | Canada passport | 50 x 70 mm | 31-36 mm |
| `australia` | Australia passport | 35 x 45 mm | 32-36 mm |
| `china` | China passport / visa | 33 x 48 mm | 28-33 mm |
| `japan` | Japan passport | 35 x 45 mm | 32-36 mm |

Rules change, so check the current ones of the office you apply to. The same
works from a terminal, given the two points in pixels:

```
chitra-cli passport me.jpg --country uk --crown 1520,610 --chin 1530,1640 --sheet 6x4
chitra-cli passport me.jpg --country india --crown 1520,610 --chin 1530,1640 -o upload.jpg
chitra-cli passport me.jpg --country custom --size 40x50 --head 30-34 --crown 1520,610 --chin 1530,1640 --sheet a4
chitra-cli passport --list
```

## Builds and licences

Chitra is free software under the [GNU Affero General Public License v3.0 or
later](LICENSE). You may use, share and modify it, including commercially;
if you distribute a modified version, or let people use one over a network,
you must publish its source under the same licence.

The lossy WebP and JPEG XL encoders (`zenwebp`, `jxl-encoder`) are
AGPL-3.0. `cargo build --release --no-default-features` leaves them out, and
then writes WebP and JPEG XL lossless only and does not repack JPEGs;
viewing and every other format are identical in both builds. The lossy encoders do not build on Apple Silicon
yet, so macOS ARM builds need `--no-default-features`.

The optional AI upscaling models are not included in Chitra; Chitra
downloads them only when you ask. NERVE (Apache-2.0) and the
4xLSDIRCompactC3, 4xNomos8kSC, 4xFaceUpDAT and 4xFFHQDAT models (CC BY 4.0)
are by Philip Hofmann and come from his Hugging Face pages; the Real-ESRGAN models (by Xintao Wang and others) are
BSD-3-Clause licensed and come from the Real-ESRGAN GitHub releases.

## Memory safety

Every decoder and encoder is pure Rust, so the code that parses untrusted
files is memory safe:

| Part | Crate |
|---|---|
| JPEG, PNG, GIF, BMP, WebP | `image` (`zune-jpeg`, `png`, `gif`, `image-webp`) |
| JPEG XL decode | `jxl` (Google's jxl-rs, the decoder in Chrome and Firefox), multithreaded |
| AVIF decode | `oxideav-avif` (its own AV1 decoder, no `unsafe`; vendored with a fix for odd widths) |
| AVIF encode | `ravif` / `rav1e` (via `image`) |
| HEIF/HEIC decode | `heifer` (its own HEVC decoder, no `unsafe`; output matches libheif) |
| JPEG XL lossless encode | `zune-jpegxl` |
| Lossy WebP / JPEG XL encode | `zenwebp`, `jxl-encoder` |
| JPEG to JPEG XL repacking | `jxl-encoder` with `zenjpeg` |
| UI | `eframe`/`egui` (OpenGL) |

Chitra's own library code is `#![forbid(unsafe_code)]`. The only `unsafe` in
the app is one call to the Windows `AttachConsole` API so `chitra convert` can
print to the terminal it was started from. Decoders run with memory limits,
and tests feed truncated and corrupted files to every decoder.

## Security

- **Offline by default.** No telemetry. Chitra links no networking code (CI
  fails if a networking or TLS crate is ever added); the two things that go
  online use the system's `curl` over HTTPS only: a once-a-day update check
  that reads GitHub's public release list (only if you agree when first asked;
  changeable in Settings), and AI
  model downloads you start. Update packages and models are only used when
  their SHA-256 matches the published one.
- **Untrusted files.** Decoders are capped at 2 GiB, so a small file claiming
  huge dimensions is refused. A bug inside a codec fails that one file
  ("cannot decode") instead of closing the app or stopping a batch.
- **Dependencies.** CI runs `cargo deny` (see `deny.toml`) on every push. It
  fails on any RustSec advisory, a yanked crate or a crate from outside
  crates.io. The one patched crate, `oxideav-avif`, lives in `vendor/` and
  `vendor/oxideav-avif/PATCHED.md` describes the change.
- **Windows exe.** Built with ASLR, DEP and Control Flow Guard, which CI checks.
  The installer is per-user and needs no admin rights.

## Building

```
cargo build --release                         # target\release\chitra.exe and chitra-cli.exe
cargo build --release --no-default-features   # without the lossy WebP/JXL encoders
cargo test
```

Rust 1.85 or newer. On Windows the C runtime is linked statically, so the exe
runs without the Visual C++ redistributable. CI builds and tests on Windows,
Linux and macOS and uploads the Windows exes as a build artifact.

Windows installer, from the repository folder in PowerShell (Inno Setup from
`winget install JRSoftware.InnoSetup`):

```
$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
cargo build --release
& $iscc /Qp "/DAppVersion=$version" installer\chitra.iss   # dist\Chitra-Setup-<version>-x64.exe
```

Linux packages (tarball and Flatpak), including building them on Windows
through WSL, are covered step by step in [docs/BUILDING.md](docs/BUILDING.md).
