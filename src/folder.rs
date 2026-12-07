//! Listing and sorting the images in a folder.

use std::cmp::Ordering;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::format::is_supported_path;
use crate::video::is_video_path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortKey {
    /// Natural order: "img2" before "img10".
    #[default]
    Name,
    Modified,
    Size,
    Extension,
}

impl SortKey {
    pub const ALL: [SortKey; 4] = [
        SortKey::Name,
        SortKey::Modified,
        SortKey::Size,
        SortKey::Extension,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SortKey::Name => "Name",
            SortKey::Modified => "Date modified",
            SortKey::Size => "File size",
            SortKey::Extension => "Type",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub path: PathBuf,
    pub size: u64,
    pub modified: Option<SystemTime>,
}

impl Entry {
    pub fn from_path(path: PathBuf) -> Entry {
        let meta = fs::metadata(&path).ok();
        Entry {
            size: meta.as_ref().map_or(0, |m| m.len()),
            modified: meta.and_then(|m| m.modified().ok()),
            path,
        }
    }

    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

/// Supported images and phone videos directly inside `dir`, unsorted.
pub fn list_media(dir: &Path) -> io::Result<Vec<Entry>> {
    list_files(dir, true)
}

fn list_files(dir: &Path, videos: bool) -> io::Result<Vec<Entry>> {
    let mut out = Vec::new();
    for item in fs::read_dir(dir)? {
        let Ok(item) = item else { continue };
        let path = item.path();
        if !(is_supported_path(&path) || videos && is_video_path(&path)) {
            continue;
        }
        // A link to a file counts as that file (cloud-sync and NAS setups use
        // them); a link to a folder or a broken link does not.
        let meta = if item.file_type().is_ok_and(|t| t.is_symlink()) {
            fs::metadata(&path)
        } else {
            item.metadata()
        };
        let Ok(meta) = meta else { continue };
        if !meta.is_file() {
            continue;
        }
        out.push(Entry {
            path,
            size: meta.len(),
            modified: meta.modified().ok(),
        });
    }
    Ok(out)
}

/// The first `limit` photos found inside the sub-folders of `dir`, walking
/// them depth-first in natural order (each folder's photos in the given sort
/// order). For folders whose photos are all in sub-folders, such as
/// Trips/2024 Goa. Stops after `max_dirs` folders so a huge tree stays quick.
/// With `videos`, phone videos count as photos.
pub fn images_below(
    dir: &Path,
    limit: usize,
    max_dirs: usize,
    key: SortKey,
    descending: bool,
    videos: bool,
) -> Vec<Entry> {
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = list_subfolders(dir).into_iter().rev().collect();
    let mut visited = 0;
    while let Some(d) = stack.pop() {
        if out.len() >= limit || visited >= max_dirs {
            break;
        }
        visited += 1;
        let mut photos = list_files(&d, videos).unwrap_or_default();
        sort(&mut photos, key, descending);
        photos.truncate(limit - out.len());
        out.extend(photos);
        stack.extend(list_subfolders(&d).into_iter().rev());
    }
    out
}

/// Sub-folders directly inside `dir`, in natural name order. Hidden and
/// system folders (names starting with `.` or `$`, "System Volume
/// Information") are skipped.
pub fn list_subfolders(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = read
        .flatten()
        .filter(|item| item.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|item| {
            let name = item.file_name();
            let name = name.to_string_lossy();
            !(name.starts_with('.')
                || name.starts_with('$')
                || name.eq_ignore_ascii_case("System Volume Information"))
        })
        .map(|item| item.path())
        .collect();
    out.sort_by(|a, b| natural_cmp(a, b));
    out
}

pub fn natural_cmp(a: &Path, b: &Path) -> Ordering {
    let name = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    natord::compare_ignore_case(&name(a), &name(b)).then_with(|| a.cmp(b))
}

pub fn sort(entries: &mut [Entry], key: SortKey, descending: bool) {
    entries.sort_by(|a, b| {
        let primary = match key {
            SortKey::Name => Ordering::Equal,
            SortKey::Modified => a.modified.cmp(&b.modified),
            SortKey::Size => a.size.cmp(&b.size),
            SortKey::Extension => {
                let ext = |p: &Path| {
                    p.extension()
                        .map(|e| e.to_string_lossy().to_ascii_lowercase())
                        .unwrap_or_default()
                };
                ext(&a.path).cmp(&ext(&b.path))
            }
        };
        let ord = primary.then_with(|| natural_cmp(&a.path, &b.path));
        if descending { ord.reverse() } else { ord }
    });
}

/// Checks a new file name (with its extension) before renaming, so the
/// result works on Windows, macOS and Linux alike.
pub fn check_file_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err("Type a name".into());
    }
    if name == "." || name == ".." {
        return Err("That name is not allowed".into());
    }
    if let Some(c) = name.chars().find(|c| {
        matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control()
    }) {
        let c = if c.is_control() {
            "control".to_string()
        } else {
            format!("{c:?}")
        };
        return Err(format!("A name cannot contain the {c} character"));
    }
    if name.ends_with(' ') || name.ends_with('.') {
        return Err("A name cannot end with a space or a dot".into());
    }
    if name.starts_with(' ') {
        return Err("A name cannot start with a space".into());
    }
    if name.len() > 255 {
        return Err("That name is too long".into());
    }
    // Names Windows keeps for devices, with or without an extension.
    let base = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end()
        .to_ascii_uppercase();
    let reserved = matches!(base.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((base.starts_with("COM") || base.starts_with("LPT"))
            && base.len() == 4
            && base.as_bytes()[3].is_ascii_digit()
            && base.as_bytes()[3] != b'0');
    if reserved {
        return Err(format!("{base} is a name Windows keeps for itself"));
    }
    Ok(())
}

/// The file name of `path` split into the part to edit and the extension
/// to keep (with its dot, or empty).
pub fn split_name(path: &Path) -> (String, String) {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    match path.extension() {
        Some(ext) if !ext.is_empty() => {
            let ext = format!(".{}", ext.to_string_lossy());
            match name.strip_suffix(&ext) {
                Some(stem) => (stem.to_string(), ext),
                None => (name, String::new()),
            }
        }
        _ => (name, String::new()),
    }
}

/// Renames `path` to `stem` plus its current extension, in the same folder.
/// Never replaces another file. Returns the new path.
pub fn rename_keeping_extension(path: &Path, stem: &str) -> Result<PathBuf, String> {
    let (old_stem, ext) = split_name(path);
    let name = format!("{stem}{ext}");
    check_file_name(&name)?;
    if stem == old_stem {
        return Ok(path.to_path_buf());
    }
    let dir = path.parent().ok_or("The file has no folder")?;
    let target = dir.join(&name);
    if fs::symlink_metadata(&target).is_ok() {
        // "photo.jpg" to "Photo.jpg": on Windows and macOS that finds the file
        // itself, which is fine; another file with exactly that name is not.
        let old_name = format!("{old_stem}{ext}");
        let case_only = name.to_lowercase() == old_name.to_lowercase();
        let exact = fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .any(|e| e.file_name() == std::ffi::OsStr::new(&name));
        if !case_only || exact {
            return Err(format!("{name} already exists in this folder"));
        }
    }
    fs::rename(path, &target).map_err(|e| e.to_string())?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_checked() {
        for ok in [
            "holiday 2024",
            "a.b",
            "Ünïcødé ☀",
            "con-cert",
            "COM0",
            "LPT10",
        ] {
            assert!(check_file_name(ok).is_ok(), "{ok}");
        }
        for bad in [
            "", "  ", ".", "..", "a/b", "a\\b", "a:b", "what?", "x\ty", "end.", "end ", " start",
            "CON", "nul.jpg", "com1", "Lpt9.png",
        ] {
            assert!(check_file_name(bad).is_err(), "{bad:?}");
        }
        assert!(check_file_name(&"x".repeat(256)).is_err());
    }

    #[test]
    fn split_keeps_the_extension() {
        assert_eq!(
            split_name(Path::new("/a/IMG_1.JPG")),
            ("IMG_1".into(), ".JPG".into())
        );
        assert_eq!(
            split_name(Path::new("/a/archive.tar.gz")),
            ("archive.tar".into(), ".gz".into())
        );
        assert_eq!(
            split_name(Path::new("/a/noext")),
            ("noext".into(), String::new())
        );
        assert_eq!(
            split_name(Path::new("/a/.hidden")),
            (".hidden".into(), String::new())
        );
    }

    #[test]
    fn rename_keeps_extension_and_never_replaces() {
        let dir = std::env::temp_dir().join(format!("chitra-rename-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.jpg");
        let b = dir.join("b.jpg");
        fs::write(&a, b"A").unwrap();
        fs::write(&b, b"B").unwrap();
        // A clash is refused and both files stay as they were.
        assert!(rename_keeping_extension(&a, "b").is_err());
        assert_eq!(fs::read(&b).unwrap(), b"B");
        assert!(rename_keeping_extension(&a, "bad/name").is_err());
        let c = rename_keeping_extension(&a, "beach day").unwrap();
        assert_eq!(c, dir.join("beach day.jpg"));
        assert_eq!(fs::read(&c).unwrap(), b"A");
        assert!(!a.exists());
        // Changing only the case works on every system.
        let d = rename_keeping_extension(&c, "Beach Day").unwrap();
        assert_eq!(d.file_name().unwrap(), "Beach Day.jpg");
        assert_eq!(fs::read(&d).unwrap(), b"A");
        // The same name is a no-op.
        assert_eq!(rename_keeping_extension(&d, "Beach Day").unwrap(), d);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn natural_order() {
        let mut v: Vec<Entry> = ["img10.jpg", "IMG2.jpg", "img1.png"]
            .iter()
            .map(|n| Entry {
                path: PathBuf::from(n),
                size: 0,
                modified: None,
            })
            .collect();
        sort(&mut v, SortKey::Name, false);
        let names: Vec<_> = v.iter().map(|e| e.file_name()).collect();
        assert_eq!(names, ["img1.png", "IMG2.jpg", "img10.jpg"]);
        sort(&mut v, SortKey::Name, true);
        assert_eq!(v[0].file_name(), "img10.jpg");
    }

    #[test]
    fn subfolders_in_natural_order() {
        let dir = std::env::temp_dir().join(format!("chitra-subfolders-{}", std::process::id()));
        for name in ["day10", "Day2", ".hidden", "$RECYCLE.BIN", "day1"] {
            fs::create_dir_all(dir.join(name)).unwrap();
        }
        fs::write(dir.join("photo.jpg"), b"").unwrap();
        let names: Vec<String> = list_subfolders(&dir)
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(names, ["day1", "Day2", "day10"]);
    }

    #[test]
    fn images_below_walks_sub_folders_in_order() {
        let dir = std::env::temp_dir().join(format!("chitra-below-{}", std::process::id()));
        for f in [
            "2025 Leh/b.jpg",
            "2024 Goa/beach/x.png",
            "2024 Goa/a.jpg",
            "2024 Goa/c.jpg",
        ] {
            let p = dir.join(f);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"").unwrap();
        }
        let names = |v: Vec<Entry>| -> Vec<String> { v.iter().map(|e| e.file_name()).collect() };
        let all = images_below(&dir, 10, 100, SortKey::Name, false, false);
        let two = images_below(&dir, 2, 100, SortKey::Name, false, false);
        let one_dir = images_below(&dir, 10, 1, SortKey::Name, false, false);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(names(all), ["a.jpg", "c.jpg", "x.png", "b.jpg"]);
        assert_eq!(names(two), ["a.jpg", "c.jpg"]);
        assert_eq!(names(one_dir), ["a.jpg", "c.jpg"]);
    }

    #[test]
    fn videos_are_listed_only_when_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["a.jpg", "IMG_0002.MOV", "VID_3.mp4", "notes.txt"] {
            fs::write(dir.path().join(f), b"").unwrap();
        }
        let names = |v: Vec<Entry>| -> Vec<String> {
            let mut v: Vec<String> = v.iter().map(|e| e.file_name()).collect();
            v.sort();
            v
        };
        assert_eq!(names(list_files(dir.path(), false).unwrap()), ["a.jpg"]);
        assert_eq!(
            names(list_media(dir.path()).unwrap()),
            ["IMG_0002.MOV", "VID_3.mp4", "a.jpg"]
        );
    }

    #[cfg(unix)]
    #[test]
    fn links_to_photos_are_listed_but_not_links_to_folders_or_broken_ones() {
        let dir = std::env::temp_dir().join(format!("chitra-links-{}", std::process::id()));
        let real = dir.join("real");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("a.jpg"), b"x").unwrap();
        std::os::unix::fs::symlink(real.join("a.jpg"), dir.join("link.jpg")).unwrap();
        std::os::unix::fs::symlink(&real, dir.join("folder.jpg")).unwrap();
        std::os::unix::fs::symlink(dir.join("missing.jpg"), dir.join("broken.jpg")).unwrap();
        let mut names: Vec<String> = list_media(&dir)
            .unwrap()
            .iter()
            .map(Entry::file_name)
            .collect();
        names.sort();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(names, ["link.jpg"]);
    }

    #[test]
    fn sort_by_size_then_name() {
        let mk = |n: &str, s| Entry {
            path: PathBuf::from(n),
            size: s,
            modified: None,
        };
        let mut v = vec![mk("b.jpg", 5), mk("a.jpg", 5), mk("c.jpg", 1)];
        sort(&mut v, SortKey::Size, false);
        let names: Vec<_> = v.iter().map(|e| e.file_name()).collect();
        assert_eq!(names, ["c.jpg", "a.jpg", "b.jpg"]);
    }
}
