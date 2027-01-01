//! One cancellable, display-only super-resolution window for the Detail view.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use egui::{ColorImage, Rect, TextureHandle, pos2, vec2};
use lightcraft_catalog::PhotoId;
use lightcraft_engine::media::RenderJob;
use lightcraft_pipeline::PixelWindow;
use lightcraft_preview::Hash128;

use crate::LightcraftApp;

pub(crate) const LIMITS: [(u8, &str); 3] = [(2, "Up to 2×"), (3, "Up to 3×"), (4, "Up to 4×")];

#[derive(Clone, Copy, PartialEq)]
struct Key {
    library: u64,
    photo: PhotoId,
    generation: u64,
    source: Option<Hash128>,
    render: u64,
    display: Option<u64>,
    native: [usize; 2],
    window: PixelWindow,
    scale: u8,
}

struct Worker {
    key: Key,
    cancel: Arc<AtomicBool>,
    receive: mpsc::Receiver<Result<ColorImage, String>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct Preview {
    wanted: Option<Key>,
    worker: Option<Worker>,
    texture: Option<TextureHandle>,
    error: Option<String>,
}

impl Preview {
    pub(crate) fn clear(&mut self) {
        self.wanted = None;
        self.texture = None;
        self.error = None;
        if let Some(worker) = &self.worker {
            worker.cancel.store(true, Ordering::Relaxed);
            if !matches!(worker.receive.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                self.worker = None;
            }
        }
    }

    pub(crate) fn status(&self) -> &'static str {
        if self.texture.is_some() {
            "ready"
        } else if self.error.is_some() {
            "failed"
        } else if self.wanted.is_some() {
            "pending"
        } else {
            "idle"
        }
    }

    pub(crate) fn message(&self) -> Option<(&str, bool)> {
        if let Some(error) = self.error.as_deref() {
            return Some((error, true));
        }
        (self.wanted.is_some() && self.worker.is_some()).then_some(("Enhancing zoomed area…", false))
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(worker) = &self.worker else { return };
        let result = match worker.receive.try_recv() {
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(200));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err("AI preview unavailable.".into()),
            Ok(result) => result,
        };
        if Some(worker.key) == self.wanted && !worker.cancel.load(Ordering::Relaxed) {
            match result {
                Ok(image) => self.texture = Some(ctx.load_texture("ai-zoom", image, egui::TextureOptions::LINEAR)),
                Err(error) => self.error = Some(error),
            }
        }
        self.worker = None;
    }

    fn start(&mut self, ctx: egui::Context, key: Key, job: RenderJob, display: Option<Arc<lightcraft_engine::display::Display>>) {
        let (send, receive) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let spawn = std::thread::Builder::new().name("ai-zoom".into()).spawn(move || {
            let render = || -> Result<ColorImage, String> {
                let source = job.run().rendered.map_err(|_| "AI preview unavailable.")?.image;
                if (source.width, source.height) != (key.window.w, key.window.h) || stop.load(Ordering::Relaxed) {
                    return Err("AI preview unavailable.".into());
                }
                let mut image = lightcraft_engine::export::upscale::enhance(&source, key.scale, false, &stop)?;
                if let Some(display) = display {
                    display.profile.from_srgb(&mut image).map_err(|_| "AI preview unavailable.")?;
                }
                Ok(ColorImage::from_rgba_unmultiplied([image.width, image.height], image.data.as_flattened()))
            };
            let _ = send.send(render());
            ctx.request_repaint();
        });
        match spawn {
            Ok(_) => self.worker = Some(Worker { key, cancel, receive }),
            Err(_) => self.error = Some("AI preview unavailable.".into()),
        }
    }
}

// Keep an existing tile as long as the whole visible rectangle is inside. Extra pixels let
// small pans and further zooms reuse the same result, and keep model edges outside the viewport.
fn viewport(image: Rect, canvas: Rect, [w, h]: [usize; 2], previous: Option<PixelWindow>) -> Option<PixelWindow> {
    let clip = image.intersect(canvas);
    if !clip.is_positive() || !image.is_finite() || w == 0 || h == 0 {
        return None;
    }
    let factor = vec2(w as f32, h as f32) / image.size();
    let lo = (clip.min - image.min) * factor;
    let hi = (clip.max - image.min) * factor;
    let (x0, y0) = (lo.x.floor() as usize, lo.y.floor() as usize);
    let (x1, y1) = ((hi.x.ceil() as usize).min(w), (hi.y.ceil() as usize).min(h));
    if let Some(old) = previous
        && old.x <= x0
        && old.y <= y0
        && old.x + old.w >= x1
        && old.y + old.h >= y1
    {
        return Some(old);
    }
    let x = x0.saturating_sub(48);
    let y = y0.saturating_sub(48);
    Some(PixelWindow { x, y, w: (x1 + 48).min(w).saturating_sub(x), h: (y1 + 48).min(h).saturating_sub(y) })
}

pub(crate) fn draw(app: &mut LightcraftApp, painter: &egui::Painter, id: PhotoId, native: [usize; 2], image: Rect, holding: bool) {
    let ctx = painter.ctx();
    let library = app.session.library_generation();
    let last = app.ai_zoom.wanted.filter(|k| k.library == library && k.photo == id && k.native == native);
    let Some(window) = viewport(image, painter.clip_rect(), native, last.map(|k| k.window)) else {
        app.ai_zoom.clear();
        return;
    };
    // Bound uploads on high-DPI monitors. An oversized view can still use a 2× or 3× result.
    let side = ctx.input(|i| i.max_texture_side);
    let crate::state::Zoom::Percent(percent) = app.ui.zoom else {
        app.ai_zoom.clear();
        return;
    };
    let needed = ((percent / 100.0).ceil() as u8).clamp(2, app.ui.settings.ai_zoom_max.clamp(2, 4));
    let scale = (2..=needed).rev().find(|&s| {
        let s = usize::from(s);
        window.w.max(window.h) <= side / s && window.w.saturating_mul(window.h) <= 48_000_000 / (s * s)
    });
    let job = scale.and_then(|_| app.session.region_job(id, native[0], native[1], window, true));
    let (Some(scale), Some(job)) = (scale, job) else {
        app.ai_zoom.clear();
        app.ai_zoom.error = Some("AI preview unavailable. Zoom in further.".into());
        return;
    };
    let job = crate::panels::detail::view_edits(app, job);
    let display = app.renderer.display().cloned();
    let key = Key {
        library,
        photo: id,
        generation: job.cache_generation,
        source: job.source_key,
        render: job.key,
        display: display.as_ref().map(|d| d.id()),
        native,
        window,
        scale,
    };
    let preview = &mut app.ai_zoom;
    if preview.wanted != Some(key) {
        preview.clear();
        preview.wanted = Some(key);
    }
    preview.poll(ctx);
    if let Some(texture) = &preview.texture {
        let factor = image.size() / vec2(native[0] as f32, native[1] as f32);
        let origin = image.min + vec2(window.x as f32, window.y as f32) * factor;
        let dest = Rect::from_min_size(origin, vec2(window.w as f32, window.h as f32) * factor);
        painter.image(texture.id(), dest, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), egui::Color32::WHITE);
    } else if !holding && preview.worker.is_none() && preview.error.is_none() {
        preview.start(ctx.clone(), key, job, display);
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_limit_only_clamps_detail_and_survives_toggling() {
        use crate::state::{UiState, ViewMode, Zoom};
        let mut ui = UiState { view: ViewMode::Detail, ..Default::default() };
        let larger = Zoom::Percent(800.0);
        assert_eq!(ui.limited_zoom(larger), larger);
        ui.settings.ai_zoom = true;
        for (scale, _) in LIMITS {
            ui.settings.ai_zoom_max = scale;
            assert_eq!(ui.limited_zoom(larger), Zoom::Percent(f32::from(scale) * 100.0));
            assert_eq!(ui.limited_zoom(Zoom::Percent(148.0)), Zoom::Percent(148.0));
        }
        ui.view = ViewMode::Compare;
        assert_eq!(ui.limited_zoom(larger), larger);
        ui.view = ViewMode::Detail;
        ui.settings.ai_zoom = false;
        let saved = serde_json::to_value(&ui.settings).unwrap();
        let restored: crate::state::AppSettings = serde_json::from_value(saved).unwrap();
        assert!(!restored.ai_zoom);
        assert_eq!(restored.ai_zoom_max, ui.settings.ai_zoom_max);
    }

    #[test]
    fn viewport_reuses_covered_pixels_and_tracks_pan() {
        let canvas = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let image = Rect::from_min_size(pos2(-200.0, -100.0), vec2(4000.0, 2000.0));
        let view = |img, last| viewport(img, canvas, [2000, 1000], last);
        let first = view(image, None).unwrap();
        assert!(first.x <= 100 && first.x + first.w >= 500 && first.y <= 50 && first.y + first.h >= 350);
        assert_eq!(view(image.translate(vec2(-10.0, 0.0)), Some(first)), Some(first));
        let edge = view(image.translate(vec2(-3000.0, -1300.0)), Some(first)).unwrap();
        assert!(edge.x > first.x && edge.y > first.y);
        assert_eq!((edge.x + edge.w, edge.y + edge.h), (2000, 1000));
    }
}
