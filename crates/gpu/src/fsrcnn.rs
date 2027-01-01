//! Native-scale FSRCNN for small, overlapping Windows photo tiles. The same weights and
//! pixel shuffle are used when the render device is off or cannot process a tile.
use std::sync::atomic::{AtomicBool, Ordering};

use lightcraft_raster::Rgba8;
use rayon::prelude::*;

use crate::ctx;

/// The network sees two pixels either side in layer one and one more in each of four 3×3 layers.
pub const MARGIN: usize = 6;
/// Bound the largest feature plane to 56 MiB, including the overlap on both sides.
pub const TILE: usize = 512 - 2 * MARGIN;

struct Layer {
    inputs: usize,
    outputs: usize,
    size: usize,
    offset: usize,
}

struct Model {
    layers: [Layer; 8],
    coefficients: Vec<f32>,
    stride: usize,
}

impl Model {
    fn load(scale: usize) -> Option<Self> {
        let bytes: &[u8] = match scale {
            2 => include_bytes!("../../../assets/fsrcnn/x2.bin"),
            3 => include_bytes!("../../../assets/fsrcnn/x3.bin"),
            4 => include_bytes!("../../../assets/fsrcnn/x4.bin"),
            _ => return None,
        };
        // Bias, PReLU slope and HWIO weights, with the last axis padded to four lanes.
        let stride = (scale * scale).next_multiple_of(4);
        let channels = [1, 56, 12, 12, 12, 12, 12, 56, stride];
        let mut offset = 0;
        let layers = std::array::from_fn(|i| {
            let size = [5, 1, 3, 3, 3, 3, 1, 1][i];
            let layer = Layer { inputs: channels[i], outputs: channels[i + 1], size, offset };
            offset += (2 + size * size * layer.inputs) * layer.outputs;
            layer
        });
        if bytes.len() != offset * 4 {
            return None;
        }
        let coefficients = bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        Some(Self { layers, coefficients, stride })
    }

    fn dispatch(&self, gpu: &ctx::Gpu, luma: &[f32], w: usize, h: usize) -> Vec<f32> {
        let input = gpu.upload(luma);
        let weights = gpu.upload(&self.coefficients);
        // All 56-channel layers are on even passes. The other buffer only needs 12 or 16 planes.
        let even = gpu.buffer(w * h * 56);
        let odd = gpu.buffer(w * h * self.stride.max(12));
        let mut encoder = gpu.encoder();
        let mut src = &input;
        for (i, layer) in self.layers.iter().enumerate() {
            let dst = if i % 2 == 0 { &even } else { &odd };
            let blocks = layer.outputs / 4;
            let mut groups = ctx::groups2(w, h, [8, 8]);
            groups[2] = blocks as u32;
            let params = [w, h, layer.inputs, blocks, layer.size, layer.offset / 4].map(|n| n as u32);
            gpu.run(&mut encoder, "fsrcnn_conv", &params, &[Some(src), Some(&weights), Some(dst)], groups, None);
            src = dst;
        }
        gpu.finish_and_read(encoder, src, w * h * self.stride)
    }

    fn gpu(&self, luma: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
        if !crate::enabled() {
            return None;
        }
        let _work = crate::exit::enter()?;
        let gpu = crate::device()?;
        if !gpu.fits(w * h * 56) {
            return None;
        }
        let _scope = ctx::RenderScope::new(gpu);
        let _ = ctx::take_failure();
        let errors = ctx::ErrorScopes::push(gpu);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.dispatch(gpu, luma, w, h)));
        let scoped = errors.pop();
        if let Some(failure) = ctx::take_failure().or(scoped) {
            log::warn!("FSRCNN on CPU after GPU error: {}", failure.reason);
            return None;
        }
        if result.is_err() || !crate::enabled() {
            log::warn!("FSRCNN on CPU after GPU failure");
            return None;
        }
        result.ok()
    }

    fn cpu(&self, mut src: Vec<f32>, w: usize, h: usize, cancel: &AtomicBool) -> Option<Vec<f32>> {
        let mut dst = Vec::new();
        for layer in &self.layers {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let Layer { inputs, outputs, size, offset } = *layer;
            let (bias, rest) = self.coefficients[offset..].split_at(outputs);
            let (slopes, weights) = rest.split_at(outputs);
            dst.resize(w * h * outputs, 0.0);
            dst.par_chunks_exact_mut(w * outputs).enumerate().for_each(|(y, row)| {
                for (x, pixel) in row.chunks_exact_mut(outputs).enumerate() {
                    pixel.copy_from_slice(bias);
                    let mut index = 0;
                    for ky in 0..size {
                        let sy = (y + ky).saturating_sub(size / 2).min(h - 1);
                        for kx in 0..size {
                            let sx = (x + kx).saturating_sub(size / 2).min(w - 1);
                            let start = (sy * w + sx) * inputs;
                            for &v in &src[start..start + inputs] {
                                for (sum, weight) in pixel.iter_mut().zip(&weights[index..index + outputs]) {
                                    *sum += v * weight;
                                }
                                index += outputs;
                            }
                        }
                    }
                    for (value, slope) in pixel.iter_mut().zip(slopes) {
                        if *value < 0.0 {
                            *value *= slope;
                        }
                    }
                }
            });
            std::mem::swap(&mut src, &mut dst);
        }
        Some(src)
    }
}

fn axis(pos: usize, scale: usize, length: usize) -> (usize, usize, f32) {
    let at = ((pos as f32 + 0.5) / scale as f32 - 0.5).max(0.0);
    let lo = at as usize;
    (lo, (lo + 1).min(length - 1), at - lo as f32)
}

/// Only predict luma. Keep the source chroma and coverage, and limit contrast to the
/// surrounding four samples to avoid outlining hair, foliage and high-contrast edges.
pub fn upscale(tile: &Rgba8, scale: usize, cancel: &AtomicBool) -> Option<Rgba8> {
    let (w, h) = (tile.width, tile.height);
    if w == 0 || h == 0 || w.max(h) > TILE + 2 * MARGIN || w * h != tile.data.len() || cancel.load(Ordering::Relaxed) {
        return None;
    }
    let model = Model::load(scale)?;
    let luma: Vec<f32> = tile.data.iter().map(|&[r, g, b, _]| (0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)) / 255.0).collect();
    let features = model.gpu(&luma, w, h).or_else(|| model.cpu(luma.clone(), w, h, cancel))?;
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let width = w * scale;
    let height = h * scale;
    let columns: Vec<_> = (0..width).map(|x| axis(x, scale, w)).collect();
    let mut data = vec![[0; 4]; width * height];
    data.par_chunks_exact_mut(width).enumerate().for_each(|(y, row)| {
        let (top, bottom, fy) = axis(y, scale, h);
        for (x, pixel) in row.iter_mut().enumerate() {
            let (left, right, fx) = columns[x];
            let samples = [top * w + left, top * w + right, bottom * w + left, bottom * w + right];
            let blend = |[a, b, c, d]: [f32; 4]| {
                let upper = a + (b - a) * fx;
                let lower = c + (d - c) * fx;
                upper + (lower - upper) * fy
            };
            let levels = samples.map(|i| luma[i]);
            let lo = levels.into_iter().fold(1.0_f32, f32::min);
            let hi = levels.into_iter().fold(0.0_f32, f32::max);
            let base = (y / scale * w + x / scale) * model.stride;
            let prediction = features[base + (y % scale) * scale + x % scale];
            let correction = (prediction.clamp(lo, hi) - blend(levels)) * (0.8 * 255.0);
            for (channel, value) in pixel.iter_mut().enumerate() {
                let original = blend(samples.map(|i| f32::from(tile.data[i][channel])));
                *value = (original + if channel == 3 { 0.0 } else { correction }).round() as u8;
            }
        }
    });
    Some(Rgba8 { width, height, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern() -> Vec<f32> {
        (0..17).flat_map(|y| (0..19).map(move |x| ((x * 79 + y * 31 + x * y * 7) % 256) as f32 / 255.0)).collect()
    }

    #[test]
    fn native_scales_match_the_original_graph_before_tone_limiting() {
        // OpenCV 4.13 dnn_superres on the unconverted graphs at input (10,9).
        // This interior patch checks channel order, the shared final bias and 3× padding.
        let expected: [&[u8]; 3] = [
            &[162, 130, 84, 156],
            &[137, 139, 109, 111, 163, 118, 57, 119, 129],
            &[122, 134, 135, 128, 125, 151, 154, 136, 116, 145, 152, 137, 97, 116, 127, 128],
        ];
        for (scale, patch) in (2..=4).zip(expected) {
            let model = Model::load(scale).unwrap();
            let values = model.cpu(pattern(), 19, 17, &AtomicBool::new(false)).unwrap();
            let start = (9 * 19 + 10) * model.stride;
            for (v, reference) in values[start..start + scale * scale].iter().zip(patch) {
                assert!((255.0 * v - f32::from(*reference)).abs() < 0.55);
            }
        }
    }

    #[test]
    fn odd_tile_gpu_matches_cpu_at_edges_and_across_all_scales() {
        if !crate::available() {
            lightcraft_testkit::skip!(Gpu, "FSRCNN requires a compute device");
        }
        let input = pattern();
        for scale in 2..=4 {
            let model = Model::load(scale).unwrap();
            let cpu = model.cpu(input.clone(), 19, 17, &AtomicBool::new(false)).unwrap();
            let gpu = model.gpu(&input, 19, 17).unwrap();
            assert_eq!(gpu.len(), cpu.len());
            assert!(gpu.iter().zip(cpu).all(|(a, b)| (a - b).abs() < 0.0001));
        }
    }
}
