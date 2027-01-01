//! Windows photo super-resolution. Natural mode stays in memory, detail mode runs Real-ESRGAN.
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use lightcraft_gpu::fsrcnn;
use lightcraft_raster::resample::{Filter, downsample_rows, resize};
use lightcraft_raster::{Image, Rgba8};

const ENGINE: &str = "realesrgan-ncnn-vulkan.exe";
const MISSING: &str = "Install the verified AI engine and photo model in the upscale folder next to LightCraft.";
const FAILED: &str = "AI upscaling failed. Check the Vulkan driver and available disk space.";
const INVALID: &str = "The AI engine returned an invalid image.";
const CANCELLED: &str = "AI upscaling cancelled.";
static DETAIL: Mutex<()> = Mutex::new(());
static NATURAL: Mutex<()> = Mutex::new(());

// Official Windows release 20220424, xinntao/Real-ESRGAN v0.2.5.0. Never resolve executables
// via PATH, the library, a preset or the working directory of the caller.
fn engine_dir() -> Result<PathBuf, String> {
    let app = std::env::current_exe().map_err(|_| MISSING)?;
    let dir = app.parent().ok_or(MISSING)?.join("upscale");
    for (name, expected) in [
        (ENGINE, "07e49f7cbb4ede01ae4dd4c399d3a7e5846e3d2085c3128eff881e55cb7b1a0c"),
        ("models/realesrgan-x4plus.bin", "713ee713b0353afaa27976f0563a64a5043bd70b9bd8936c2e26e25ebcdbcddf"),
        ("models/realesrgan-x4plus.param", "35330ececcea33b6c397a72548e788d5d53becee4734c50b7fada36e89f10a86"),
    ] {
        if lightcraft_denoise_core::hash::sha256_file(&dir.join(name)).map_err(|_| MISSING)? != expected {
            return Err(MISSING.into());
        }
    }
    Ok(dir)
}

fn run_model(dir: &Path, input: &Path, output: &Path, cancel: &AtomicBool) -> Result<(), String> {
    let _slot = DETAIL.lock().unwrap_or_else(|poison| poison.into_inner());
    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED.into());
    }
    // The CLI can exit successfully even after a Vulkan error and leave an empty bitmap.
    let diagnostics = output.with_extension("log");
    let mut child = Command::new(dir.join(ENGINE))
        .current_dir(dir)
        .arg("-i")
        .arg(input)
        .arg("-o")
        .arg(output)
        .arg("-m")
        .arg(dir.join("models"))
        .args(["-n", "realesrgan-x4plus", "-s", "4", "-t", "256", "-j", "1:1:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(&diagnostics).map_err(|_| FAILED)?)
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .spawn()
        .map_err(|_| FAILED)?;
    let start = Instant::now();
    let error = loop {
        if cancel.load(Ordering::Relaxed) {
            break CANCELLED;
        }
        if start.elapsed() > Duration::from_secs(300) {
            break "AI upscaling timed out.";
        }
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                let log = std::fs::read(&diagnostics).map_err(|_| FAILED)?;
                let log = String::from_utf8_lossy(&log).to_ascii_lowercase();
                if log.contains("failed") || log.contains("error") {
                    return Err(FAILED.into());
                }
                return Ok(());
            }
            Ok(Some(_)) => return Err(FAILED.into()),
            Ok(None) => std::thread::sleep(Duration::from_millis(30)),
            Err(_) => break FAILED,
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    Err(error.into())
}

fn write_input(path: &Path, image: &Rgba8) -> Result<(), String> {
    // An RGBA tile ending in a single pixel (e.g. width 513) can lose the Vulkan device
    // in the 20220424 engine's alpha pass. Keep coverage separate from the photo model.
    let rgb: Vec<_> = image.data.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path).map_err(|_| FAILED)?), image.width as u32, image.height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().map_err(|_| FAILED)?;
    writer.write_image_data(&rgb).map_err(|_| FAILED)?;
    writer.finish().map_err(|_| FAILED.into())
}

fn read_output(path: &Path, width: usize, height: usize) -> Result<Rgba8, String> {
    let decoder = png::Decoder::new(BufReader::new(File::open(path).map_err(|_| FAILED)?));
    let mut reader = decoder.read_info().map_err(|_| INVALID)?;
    let info = reader.info();
    if (info.width as usize, info.height as usize) != (width, height)
        || info.bit_depth != png::BitDepth::Eight
        || info.color_type != png::ColorType::Rgb
    {
        return Err(INVALID.into());
    }
    let mut data = Vec::with_capacity(width * height);
    for _ in 0..height {
        let row = reader.next_row().map_err(|_| INVALID)?.ok_or(INVALID)?;
        if row.data().len() != width * 3 {
            return Err(INVALID.into());
        }
        data.extend(row.data().chunks_exact(3).map(|p| [p[0], p[1], p[2], 255]));
    }
    reader.finish().map_err(|_| INVALID)?;
    Ok(Rgba8 { width, height, data })
}

fn restore_alpha(source: &Rgba8, output: &mut Rgba8) {
    if source.data.iter().all(|p| p[3] == 255) {
        return;
    }
    let alpha = Image { width: source.width, height: source.height, data: source.data.iter().map(|p| f32::from(p[3])).collect() };
    let alpha = resize(&alpha, output.width, output.height, Filter::Bilinear);
    for (pixel, value) in output.data.iter_mut().zip(alpha.data) {
        pixel[3] = value.round() as u8;
    }
}

// The photo model is native 4×. Requesting another factor from the executable selects
// incompatible weights. Reduce its result by Lanczos filtering instead, one bounded tile at a time.
fn reduce(image: Rgba8, scale: usize) -> Rgba8 {
    if scale == 4 {
        return image;
    }
    let width = image.width / 4 * scale;
    let height = image.height / 4 * scale;
    let resized = downsample_rows((image.width, image.height), (width, height), Filter::Lanczos3, |y, row: &mut [[f32; 4]]| {
        for (out, px) in row.iter_mut().zip(&image.data[y * image.width..]) {
            *out = px.map(f32::from);
        }
    });
    let data = resized.data.into_iter().map(|p| p.map(|v| v.round().clamp(0.0, 255.0) as u8)).collect();
    Rgba8 { width, height, data }
}

fn detail_tile(dir: &Path, tile: &Rgba8, scale: usize, cancel: &AtomicBool) -> Result<Rgba8, String> {
    let scratch = tempfile::tempdir().map_err(|_| FAILED)?;
    let input = scratch.path().join("input.png");
    let output = scratch.path().join("output.png");
    write_input(&input, tile)?;
    run_model(dir, &input, &output, cancel)?;
    let image = read_output(&output, tile.width * 4, tile.height * 4)?;
    if image.data.iter().all(|p| p[..3] == [0; 3]) && tile.data.iter().any(|p| p[..3].iter().any(|&v| v > 32)) {
        return Err(INVALID.into());
    }
    let mut result = reduce(image, scale);
    restore_alpha(tile, &mut result);
    Ok(result)
}

/// Enhance a cropped, developed image or viewport on a worker. Process overlapping regions so
/// large photos never need a second full 4× working image. Discard the overlap at internal seams.
pub fn enhance(source: &Rgba8, scale: u8, detail: bool, cancel: &AtomicBool) -> Result<Rgba8, String> {
    let scale = usize::from(scale);
    let width = source.width.saturating_mul(scale);
    let height = source.height.saturating_mul(scale);
    if !(2..=4).contains(&scale)
        || width == 0
        || height == 0
        || width.saturating_mul(height) > super::MAX_ENLARGED_PIXELS as usize
        || source.width.saturating_mul(source.height) != source.data.len()
    {
        return Err(INVALID.into());
    }
    let dir = detail.then(engine_dir).transpose()?;
    let (side, margin) = if detail { (1536, 32) } else { (fsrcnn::TILE, fsrcnn::MARGIN) };
    let mut data = Vec::new();
    if source.width > side || source.height > side {
        data.try_reserve_exact(width * height).map_err(|_| FAILED)?;
        data.resize(width * height, [0; 4]);
    }
    for y in (0..source.height).step_by(side) {
        for x in (0..source.width).step_by(side) {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            let x0 = x.saturating_sub(margin);
            let y0 = y.saturating_sub(margin);
            let x1 = (x + side + margin).min(source.width);
            let y1 = (y + side + margin).min(source.height);
            let tile = Rgba8 {
                width: x1 - x0,
                height: y1 - y0,
                data: source.data.chunks_exact(source.width).skip(y0).take(y1 - y0).flat_map(|row| row[x0..x1].iter().copied()).collect(),
            };
            let result = if let Some(dir) = &dir {
                detail_tile(dir, &tile, scale, cancel)?
            } else {
                // Bound feature memory across a batch. A preview can run between export tiles.
                let _slot = NATURAL.lock().unwrap_or_else(|poison| poison.into_inner());
                fsrcnn::upscale(&tile, scale, cancel).ok_or_else(|| if cancel.load(Ordering::Relaxed) { CANCELLED } else { INVALID })?
            };
            if data.is_empty() {
                return Ok(result);
            }
            let span = (source.width - x).min(side) * scale;
            for row in 0..(source.height - y).min(side) * scale {
                let start = ((y - y0) * scale + row) * result.width + (x - x0) * scale;
                let dest = (y * scale + row) * width + x * scale;
                data[dest..dest + span].copy_from_slice(&result.data[start..start + span]);
            }
        }
    }
    Ok(Rgba8 { width, height, data })
}
