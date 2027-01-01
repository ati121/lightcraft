//! The Windows Shell does not generally recycle remote files. Keep them on
//! their share so a move to the bin and an undo are both single renames.

use std::fs;
use std::io::{self, ErrorKind};
use std::os::windows::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use super::is_windows_share;

const REPARSE_POINT: u32 = 0x400;
const NAS_BINS: [&str; 4] = ["#recycle", "@Recycle", ".recycle", "@RecycleBin"];
const PRIVATE_BIN: &str = ".LightCraft-Recycle";

pub(crate) fn is_bin_name(name: &str) -> bool {
    NAS_BINS.iter().chain([&PRIVATE_BIN, &"$RECYCLE.BIN"]).any(|bin| name.eq_ignore_ascii_case(bin))
}

fn text(path: &Path) -> io::Result<&str> {
    path.to_str().ok_or_else(|| ErrorKind::InvalidInput.into())
}

/// No REPLACE_EXISTING and no COPY_ALLOWED, even on a redirected share.
pub(super) fn rename(from: &Path, to: &Path) -> io::Result<()> {
    winsafe::MoveFileEx(text(from)?, Some(text(to)?), winsafe::co::MOVEFILE::default()).map_err(|e| io::Error::from_raw_os_error(e.raw() as i32))
}

pub(super) fn recycle(path: &Path) -> io::Result<Option<PathBuf>> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.file_attributes() & REPARSE_POINT != 0 {
        return Err(io::Error::other("only ordinary files can be recycled"));
    }
    let file = fs::canonicalize(path)?;
    let folder = file.parent().ok_or(ErrorKind::InvalidInput)?;
    if folder.iter().any(|part| is_bin_name(&part.to_string_lossy())) {
        return Err(io::Error::other("this file is already in a recycle bin"));
    }
    if is_windows_share(&file) {
        let root = folder.ancestors().last().ok_or(ErrorKind::InvalidInput)?;
        return recycle_on_share(&file, root).map(Some);
    }

    // Shell parsing requires a normal drive path. Reject any spelling that
    // Windows would normalize to a different file, e.g. a trailing period.
    let name = text(&file)?;
    let local = Path::new(name.strip_prefix(r"\\?\").unwrap_or(name));
    if !local.is_absolute() || local.canonicalize()? != file || is_windows_share(path) {
        return Err(io::Error::other("could not verify the local file path"));
    }
    lightcraft_sysmem::recycle_file(local)?;
    // The Shell owns both the file and its restore metadata. Restore from
    // Windows, never rename a data file out of the system bin by itself.
    Ok(None)
}

fn checked_dir(dir: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(dir)?;
    if !meta.is_dir() || meta.file_attributes() & REPARSE_POINT != 0 {
        return Err(io::Error::other(format!("{}: expected a directory without redirection", dir.display())));
    }
    Ok(())
}

fn make_dir(dir: &Path) -> io::Result<()> {
    match fs::create_dir(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => checked_dir(dir),
        Err(e) => Err(e),
    }
}

fn bin_folder(root: &Path, folder: &Path) -> io::Result<PathBuf> {
    let relative = folder.strip_prefix(root).map_err(io::Error::other)?;
    for name in NAS_BINS {
        let mut bin = root.join(name);
        match checked_dir(&bin) {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            other => other?,
        }
        for part in relative.components() {
            let Component::Normal(name) = part else { return Err(ErrorKind::InvalidInput.into()) };
            bin.push(name);
            make_dir(&bin)?;
        }
        return Ok(bin);
    }
    // No published NAS bin. Put the fallback beside the files so a user
    // limited to one subfolder can still retrieve their originals.
    let bin = folder.join(PRIVATE_BIN);
    make_dir(&bin)?;
    Ok(bin)
}

fn recycle_on_share(file: &Path, root: &Path) -> io::Result<PathBuf> {
    let folder = file.parent().ok_or(ErrorKind::InvalidInput)?;
    let bin = bin_folder(root, folder)?;
    let name = file.file_name().ok_or(ErrorKind::InvalidInput)?;
    let mut at = bin.join(name);
    match rename(file, &at) {
        Ok(()) => return Ok(at),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    // Reserve a new subfolder for repeated names, including names already
    // at the filesystem's length limit. A racing move cannot overwrite one.
    let duplicate = bin.join(chrono::Utc::now().format("LightCraft-%Y%m%d-%H%M%S-%f").to_string());
    fs::create_dir(&duplicate)?;
    at = duplicate.join(name);
    rename(file, &at)?;
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trash::{Bin, Scratch, SystemBin};

    #[test]
    fn share_bin_preserves_folders_and_repeated_names_without_overwriting() {
        let root = Scratch::claim("share");
        let bin = root.0.join("#recycle");
        fs::create_dir(&bin).unwrap();
        let relative = Path::new("album/相片.jpg");
        let file = root.0.join(relative);
        fs::create_dir(file.parent().unwrap()).unwrap();
        fs::write(&file, b"first").unwrap();
        let first = recycle_on_share(&file, &root.0).unwrap();
        assert_eq!(first, bin.join(relative));
        assert!(crate::walk::is_hidden_path(&bin));
        fs::write(&file, b"second").unwrap();
        let second = recycle_on_share(&file, &root.0).unwrap();
        assert!(!file.exists());
        assert_eq!(fs::read(&first).unwrap(), b"first");
        SystemBin.put_back(&second, &file).unwrap();
        assert!(SystemBin.put_back(&first, &file).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"second");
        assert_eq!(fs::read(first).unwrap(), b"first");
    }

    #[test]
    fn share_without_bin_recycles_beside_original_and_a_blocked_bin_never_erases() {
        let root = Scratch::claim("fallback");
        let folder = root.0.join("album");
        fs::create_dir(&folder).unwrap();
        let file = folder.join("one.jpg");
        fs::write(&file, b"keep").unwrap();
        let bin = folder.join(PRIVATE_BIN);
        fs::write(&bin, b"blocked").unwrap();
        assert!(recycle_on_share(&file, &root.0).is_err());
        assert!(SystemBin.erase(&file).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"keep");
        fs::remove_file(&bin).unwrap();
        let at = recycle_on_share(&file, &root.0).unwrap();
        assert_eq!(at.parent(), Some(bin.as_path()));
        assert_eq!(fs::read(&at).unwrap(), b"keep");
        assert!(SystemBin.trash(&at).is_err());
        assert!(at.is_file());
    }
}
