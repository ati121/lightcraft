//! The Windows Shell's recycle-only operation. A delete with an undo flag can
//! still delete permanently when the volume has no bin or the file is too big.

use std::io;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize, IBindCtx};
use windows::Win32::UI::Shell::{
    BHID_Transfer, FOLDERID_RecycleBinFolder, IShellItem, ITransferSource, KF_FLAG_DEFAULT, SHCreateItemFromParsingName, SHGetKnownFolderItem,
    TSF_NORMAL,
};
use windows::core::PCWSTR;

/// Send one local file to the Windows Recycle Bin. All Shell objects live in a
/// fresh STA so callers can already be using a different COM threading model.
pub fn recycle_file(path: &Path) -> io::Result<()> {
    let mut name: Vec<_> = path.as_os_str().encode_wide().collect();
    if name.contains(&0) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    name.push(0);
    std::thread::Builder::new()
        .spawn(move || {
            // SAFETY: this new thread has no COM apartment. A successful init
            // is balanced on the same thread after the Shell interfaces drop.
            unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) }.ok().map_err(io::Error::other)?;
            // SAFETY: name is NUL-terminated and alive through parsing. The
            // Shell supplies all the interfaces, used only in this apartment.
            let result = unsafe { recycle_in_apartment(PCWSTR(name.as_ptr())) };
            // SAFETY: init succeeded, and no COM references escape the call.
            unsafe { CoUninitialize() };
            result.map_err(io::Error::other)
        })?
        .join()
        .map_err(|_| io::Error::other("Windows Recycle Bin worker stopped"))?
}

unsafe fn recycle_in_apartment(name: PCWSTR) -> windows::core::Result<()> {
    // SAFETY: the caller owns the apartment and the string buffer. The parent
    // handles the transfer of its child into the current user's real bin.
    unsafe {
        let file: IShellItem = SHCreateItemFromParsingName(name, None::<&IBindCtx>)?;
        let source: ITransferSource = file.GetParent()?.BindToHandler(None::<&IBindCtx>, &BHID_Transfer)?;
        let bin: IShellItem = SHGetKnownFolderItem(&FOLDERID_RecycleBinFolder, KF_FLAG_DEFAULT, None)?;
        source.RecycleItem(&file, &bin, TSF_NORMAL.0 as u32)?;
    }
    Ok(())
}
