//! Opt-in per-library folder scans. Only the desktop app schedules them. A scan has
//! its own result so it cannot consume a user's pending Synchronize Folder choices.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime};

use lightcraft_catalog::query::{folder_key, folder_within};
use lightcraft_engine::sync::{FolderChanges, SyncChoice, SyncInput, SyncJob, SyncMode, SyncProgress, scan_with_mode};
use serde_json::{Value, json};

use crate::LightcraftApp;

const TASK: &str = "Auto-sync this folder";
const INTERVAL: f64 = 60.0;

#[derive(Default)]
pub(crate) struct AutoSync {
    generation: u64,
    plans: HashMap<String, Plan>,
}

#[derive(Default)]
struct Plan {
    next: f64,
    offline: bool,
    missing: HashSet<(u64, String)>,
    modified: Arc<HashMap<PathBuf, SystemTime>>,
    scanning: Option<Arc<SyncProgress>>,
}

impl Drop for Plan {
    fn drop(&mut self) {
        if let Some(progress) = &self.scanning {
            progress.files.cancel.store(true, Ordering::Relaxed);
        }
    }
}

fn library_key(app: &LightcraftApp) -> String {
    app.session.library.as_ref().map(|l| folder_key(&l.dir.to_string_lossy())).unwrap_or_default()
}

pub(crate) fn folders(app: &LightcraftApp) -> &[String] {
    let watches = &app.ui.settings.auto_sync_folders;
    if watches.is_empty() {
        return &[];
    }
    watches.get(&library_key(app)).map(Vec::as_slice).unwrap_or_default()
}

/// None when unchecked. A checked root may be waiting for a disconnected share.
pub(crate) fn status(app: &LightcraftApp, path: &str) -> Option<bool> {
    let root = folders(app).iter().find(|p| *p == path || folder_key(p) == folder_key(path))?;
    Some(app.auto_sync.plans.get(root).is_some_and(|plan| plan.offline))
}

pub(crate) fn set_enabled(app: &mut LightcraftApp, p: &Value) -> Result<Value, String> {
    let path = p["path"].as_str().ok_or("missing folder path")?;
    let enabled = p["enabled"].as_bool().ok_or("enabled must be true or false")?;
    let key = library_key(app);
    if enabled && status(app, path).is_none() {
        // Only a real imported folder can start a subscription. No file system access here.
        let tree = app.caches.folder_tree(&app.session.catalog);
        let node = crate::panels::left::folder_row_of(&tree, path)
            .filter(|n| n.selectable && Path::new(&n.path).is_absolute() && !lightcraft_catalog::folders::is_startup_disk(&n.path))
            .ok_or("choose an imported folder")?;
        app.ui.settings.auto_sync_folders.entry(key).or_default().push(node.path.clone());
    } else if !enabled && let Some(roots) = app.ui.settings.auto_sync_folders.get_mut(&key) {
        roots.retain(|root| folder_key(root) != folder_key(path));
        if roots.is_empty() {
            app.ui.settings.auto_sync_folders.remove(&key);
        }
        if let Some(run) = &mut app.sync_run
            && run.auto_path.as_ref().is_some_and(|root| folder_key(root) == folder_key(path))
        {
            run.cancel();
        }
    }
    // Reset timers and cancel an in-flight listing when the covering root changes.
    app.auto_sync.plans.clear();
    let message = crate::i18n::tr(if enabled { "Auto-sync enabled" } else { "Auto-sync disabled" });
    app.ui.toast = Some((message.to_string(), app.tick_now() + crate::TOAST_SECONDS, None));
    Ok(json!({"path":path, "enabled":enabled}))
}

fn busy(app: &LightcraftApp) -> bool {
    crate::import::running(app)
        || app.sync.is_some()
        || app.sync_run.is_some()
        || app.lightroom.is_some()
        || app.ui.dialog.is_some()
        || app.tasks.is_running(crate::reload::LABEL)
        || app.tasks.is_running("Auto Import")
}

pub(crate) fn tick(app: &mut LightcraftApp, ctx: &egui::Context) {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    let generation = app.session.library_generation();
    if generation != app.auto_sync.generation {
        app.auto_sync = AutoSync { generation, ..Default::default() };
    }
    let roots = folders(app);
    if roots.is_empty() || app.tasks.is_running(TASK) {
        return;
    }
    let now = app.tick_now();
    // Each scan is recursive. Keep child preferences but avoid a duplicate walk under a checked parent.
    let next = roots
        .iter()
        .filter(|p| !roots.iter().any(|other| *p != other && folder_within(p, other)))
        .map(|path| (path, app.auto_sync.plans.get(path).map_or(0.0, |plan| plan.next)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let Some((path, due)) = next else { return };
    if due > now || busy(app) {
        ctx.request_repaint_after(Duration::from_secs_f64((due - now).max(1.0)));
        return;
    }
    let path = path.clone();
    let plan = app.auto_sync.plans.entry(path.clone()).or_default();
    plan.next = now + INTERVAL;
    ctx.request_repaint_after(Duration::from_secs(1));
    let Ok(input) = SyncInput::for_auto_sync(&mut app.session, &path, plan.modified.clone()) else { return };
    let progress = Arc::new(SyncProgress::default());
    plan.scanning = Some(progress.clone());
    let job = move || {
        let mut changes = scan_with_mode(input, &progress, SyncMode::Fast);
        // An I/O error is not a deletion. A missing or unreadable directory can be a
        // disconnected mount; only accept individual absences in accessible folders.
        if !progress.files.cancel.load(Ordering::Relaxed) && !changes.offline {
            changes.offline = std::fs::read_dir(&changes.path).is_err();
            let mut readable = HashMap::new();
            changes.missing.retain(|photo| {
                let file = Path::new(&photo.path);
                let Some(parent) = file.parent() else { return false };
                *readable.entry(parent.to_path_buf()).or_insert_with(|| std::fs::read_dir(parent).is_ok()) && matches!(file.try_exists(), Ok(false))
            });
        }
        (progress, changes)
    };
    let done = move |app: &mut LightcraftApp, ctx: &egui::Context, (progress, changes): (Arc<SyncProgress>, FolderChanges)| {
        if generation != app.session.library_generation() || progress.files.cancel.load(Ordering::Relaxed) {
            return;
        }
        if let Err(error) = apply(app, changes) {
            app.toast_error(ctx, error);
        }
    };
    if let Err(error) = crate::tasks::spawn(app, TASK, None, job, done) {
        app.toast_error(ctx, error);
    }
}

fn apply(app: &mut LightcraftApp, mut changes: FolderChanges) -> Result<(), String> {
    let path = changes.path.clone();
    let now = app.tick_now();
    let is_busy = busy(app);
    let Some(plan) = app.auto_sync.plans.get_mut(&path) else { return Ok(()) };
    plan.scanning = None;
    plan.next = now + INTERVAL;
    plan.offline = changes.offline;
    if changes.offline || is_busy || !app.session.folder_scan_is_current(&changes) {
        plan.missing.clear();
        return Ok(());
    }
    plan.modified = Arc::new(std::mem::take(&mut changes.modified));
    // Two consecutive successful listings must agree on both the photo and its original path.
    let missing: HashSet<_> = changes.missing.iter().map(|m| (m.id, m.path.clone())).collect();
    let previous = std::mem::replace(&mut plan.missing, missing);
    changes.missing.retain(|m| previous.contains(&(m.id, m.path.clone())));
    if !changes.changed.is_empty() {
        let ids: Vec<_> = changes.changed.iter().map(|p| p.id).collect();
        app.run("photo.reload", json!({"ids": ids}))?;
    }
    if changes.new.is_empty() && changes.moved.is_empty() && changes.missing.is_empty() {
        return Ok(());
    }
    let choice = SyncChoice { remove_missing: true, ..Default::default() };
    let (work, commit) = SyncJob::start(&mut app.session, changes, choice).map_err(|e| e.to_string())?;
    let label = lightcraft_catalog::folders::folder_label(&path);
    crate::sync::start_run(app, &label, work, commit, Some(path));
    Ok(())
}
