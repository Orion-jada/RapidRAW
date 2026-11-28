use crate::ai::models::{DENOISE_OUTPUT, gpu_inference};
use anyhow::Result;
use image::{DynamicImage, Rgb32FImage};
use ndarray::Array4;
use ort::session::{OutputSelector, RunOptions, Session};
use ort::value::Tensor;
use rayon::prelude::*;
use std::sync::Mutex;

#[derive(Clone, Copy)]
struct TileParams {
    cs: usize,
    margin: usize,
    overlap: usize,
    output: &'static str,
}

const RAWNIND_TILE: usize = 512;

const RAWNIND_OVERLAP: usize = 128;

const RAWNIND_BORDER: usize = 16;

const RAWNIND_BAYER_TILE: usize = 512;

const RAWNIND_BAYER_OVERLAP: usize = 64;

const RAWNIND_BAYER_BORDER: usize = 8;

const REALPLKSR_TILE: usize = 512;

const REALPLKSR_OVERLAP: usize = 96;

const REALPLKSR_BORDER: usize = 24;

const DENOISE_TILE: TileParams = TileParams {
    cs: 504,
    margin: 40,
    overlap: 56,
    output: DENOISE_OUTPUT,
};

pub const UPSCALE_TILE_SIZE: usize = 544;

const UPSCALE_TILE: TileParams = TileParams {
    cs: UPSCALE_TILE_SIZE,
    margin: 16,
    overlap: 16,
    output: "output",
};

#[inline]
fn mirror_coord(c: i32, size: i32) -> i32 {
    if c < 0 {
        (-c).min(size - 1)
    } else if c >= size {
        (2 * size - 1 - c).max(0)
    } else {
        c
    }
}

fn extract_tile_mirror(img: &Rgb32FImage, x0: i32, y0: i32, cs: usize) -> Array4<f32> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let src = img.as_raw();
    let plane = cs * cs;
    let mut data = vec![0.0f32; 3 * plane];
    let (r, rest) = data.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    r.par_chunks_exact_mut(cs)
        .zip(g.par_chunks_exact_mut(cs))
        .zip(b.par_chunks_exact_mut(cs))
        .enumerate()
        .for_each(|(dy, ((r, g), b))| {
            let sy = mirror_coord(y0 + dy as i32, h) as usize;
            let row = &src[sy * w as usize * 3..(sy + 1) * w as usize * 3];
            for dx in 0..cs {
                let sx = mirror_coord(x0 + dx as i32, w) as usize * 3;
                r[dx] = row[sx];
                g[dx] = row[sx + 1];
                b[dx] = row[sx + 2];
            }
        });
    Array4::from_shape_vec((1, 3, cs, cs), data).expect("tile buffer matches its shape")
}

fn tile_origins(len: usize, params: TileParams) -> Vec<i32> {
    let valid = params.cs - 2 * params.margin;
    let step = (valid - params.overlap).max(1);
    let mut origins = Vec::new();
    let mut start = 0;
    loop {
        origins.push(start as i32 - params.margin as i32);
        if start + valid >= len {
            break;
        }
        start += step;
    }
    origins
}

fn tile_blend_weights(params: TileParams) -> Vec<f32> {
    let valid = params.cs - 2 * params.margin;
    let ramp = |d: usize| ((d as f32 + 0.5) / params.overlap.max(1) as f32).min(1.0);
    (0..valid)
        .map(|i| {
            let t = ramp(i).min(ramp(valid - 1 - i));
            t * t * (3.0 - 2.0 * t)
        })
        .collect()
}

fn run_tiled(
    img: &Rgb32FImage,
    session: &Mutex<Session>,
    params: TileParams,
    scale: u32,
    on_progress: &dyn Fn(f32),
) -> Result<Rgb32FImage> {
    let s = scale as usize;
    let (width, height) = (img.width() as usize, img.height() as usize);
    let (out_w, out_h) = (width * s, height * s);
    let valid = params.cs - 2 * params.margin;
    let weights = tile_blend_weights(TileParams {
        cs: params.cs * s,
        margin: params.margin * s,
        overlap: params.overlap * s,
        ..params
    });
    let xs = tile_origins(width, params);
    let ys = tile_origins(height, params);
    let total = xs.len() * ys.len();

    let mut accumulator = vec![0.0f32; out_w * out_h * 3];
    let mut weight_sum = vec![0.0f32; out_w * out_h];
    let origins: Vec<(i32, i32)> = ys
        .iter()
        .flat_map(|&y| xs.iter().map(move |&x| (y, x)))
        .collect();

    std::thread::scope(|scope| -> Result<()> {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Result<Array4<f32>>>(1);
        let origins_ref = &origins;
        scope.spawn(move || {
            for &(y0, x0) in origins_ref {
                let tile = (|| -> Result<Array4<f32>> {
                    let crop = extract_tile_mirror(img, x0, y0, params.cs);
                    let t_input = Tensor::from_array(crop)?;
                    let run_options = RunOptions::new()?
                        .with_outputs(OutputSelector::no_default().with(params.output));
                    let mut sess = session.lock().unwrap();
                    let outputs =
                        gpu_inference(sess.run_with_options(ort::inputs![t_input], &run_options))?;
                    outputs[0]
                        .try_extract_array::<f32>()?
                        .as_standard_layout()
                        .into_owned()
                        .into_dimensionality::<ndarray::Ix4>()
                        .map_err(|e| anyhow::anyhow!("Unexpected output shape: {}", e))
                })();
                let failed = tile.is_err();
                if sender.send(tile).is_err() || failed {
                    break;
                }
            }
        });

        for (i, (&(y0, x0), tile)) in origins.iter().zip(receiver).enumerate() {
            on_progress(i as f32 / total as f32);
            let tile = tile?;
            let (tile_h, tile_w) = (tile.dim().2, tile.dim().3);
            if tile_h < params.cs * s || tile_w < params.cs * s {
                return Err(anyhow::anyhow!(
                    "Unexpected output tile size {:?} for a {} px input",
                    tile.dim(),
                    params.cs
                ));
            }
            let data = tile
                .as_slice()
                .ok_or_else(|| anyhow::anyhow!("Output tile is not contiguous"))?;
            let plane = tile_h * tile_w;

            let (ox, oy, om) = (x0 * scale as i32, y0 * scale as i32, params.margin * s);
            let top = oy + om as i32;
            let first = top.max(0) as usize;
            let last = (top + (valid * s) as i32).clamp(0, out_h as i32) as usize;
            if first >= last {
                continue;
            }
            accumulator[first * out_w * 3..last * out_w * 3]
                .par_chunks_exact_mut(out_w * 3)
                .zip(weight_sum[first * out_w..last * out_w].par_chunks_exact_mut(out_w))
                .enumerate()
                .for_each(|(row, (acc, wsum))| {
                    let ty = (first + row) as i32 - top;
                    let ty = ty as usize;
                    let line = (om + ty) * tile_w + om;
                    for tx in 0..valid * s {
                        let gx = ox + (om + tx) as i32;
                        if gx < 0 || gx >= out_w as i32 {
                            continue;
                        }
                        let w = weights[ty] * weights[tx];
                        let gx = gx as usize;
                        for c in 0..3 {
                            let v = data[c * plane + line + tx].clamp(0.0, 1.0);
                            acc[gx * 3 + c] += v * w;
                        }
                        wsum[gx] += w;
                    }
                });
        }
        Ok(())
    })?;

    accumulator
        .par_chunks_exact_mut(3)
        .zip(weight_sum.par_iter())
        .for_each(|(px, &w)| {
            let inv = if w > 0.0 { 1.0 / w } else { 0.0 };
            for v in px {
                *v = (*v * inv).clamp(0.0, 1.0);
            }
        });
    Rgb32FImage::from_raw(out_w as u32, out_h as u32, accumulator)
        .ok_or_else(|| anyhow::anyhow!("Tiled output does not match its dimensions"))
}

pub fn run_ai_denoise(
    rgb_img: &Rgb32FImage,
    session: &Mutex<Session>,
    on_progress: &dyn Fn(f32),
) -> Result<DynamicImage> {
    let out = run_tiled(rgb_img, session, DENOISE_TILE, 1, on_progress)?;
    Ok(DynamicImage::ImageRgb32F(out))
}

fn reflect_coord(c: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let m = c.rem_euclid(period);
    (if m < len as isize { m } else { period - m }) as usize
}

/// Tile origins along one axis, in image coordinates. The image is treated as mirror-padded by
/// `overlap` on both sides so every real pixel lies where some tile has full weight.
fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<isize> {
    let last = (len + 2 * overlap).saturating_sub(tile);
    let mut starts = Vec::new();
    let mut s = 0;
    loop {
        let c = s.min(last);
        starts.push(c as isize - overlap as isize);
        if c == last {
            return starts;
        }
        s += tile - overlap;
    }
}

/// Feathering weight across a tile: zero in the outer `border` pixels (CNN edge effects), then a
/// linear ramp over the rest of the overlap, so adjacent tiles' weights sum to one.
fn tile_weight(u: usize, tile: usize, overlap: usize, border: usize) -> f32 {
    let ramp = (overlap - 2 * border) as f32;
    let u = u as f32 + 0.5;
    let rise = (u - border as f32) / ramp;
    let fall = ((tile - border) as f32 - u) / ramp;
    rise.min(fall).clamp(0.0, 1.0)
}

fn rawnind_tile_starts(len: usize) -> Vec<isize> {
    tile_starts(len, RAWNIND_TILE, RAWNIND_OVERLAP)
}

fn rawnind_tile_weight(u: usize) -> f32 {
    tile_weight(u, RAWNIND_TILE, RAWNIND_OVERLAP, RAWNIND_BORDER)
}

/// RawNIND denoise of a demosaiced raw image: linear in the working space (Rec.2020 primaries, the
/// space RawNIND was trained in), white balanced, white level at 1.0. The model sees it clipped to
/// [0, 1]; the noise it removes is added back onto the unclipped input, so highlight headroom
/// above 1.0 is kept. `strength` scales that
/// correction (0 = original, 1 = fully denoised). `progress` gets the fraction of tiles done.
pub fn run_rawnind_denoise(
    rgb_img: &Rgb32FImage,
    strength: f32,
    session: &Mutex<Session>,
    progress: impl Fn(f32),
) -> Result<Rgb32FImage> {
    const T: usize = RAWNIND_TILE;
    let (w, h) = (rgb_img.width() as usize, rgb_img.height() as usize);
    let src = rgb_img.as_raw();
    let xs = rawnind_tile_starts(w);
    let ys = rawnind_tile_starts(h);
    let weights: Vec<f32> = (0..T).map(rawnind_tile_weight).collect();

    // Per-pixel sum of weighted (denoised - input) and of the weights.
    let mut residual = vec![0.0f32; w * h * 3];
    let mut weight_sum = vec![0.0f32; w * h];
    let mut tile_in = vec![0.0f32; 3 * T * T];
    let total = xs.len() * ys.len();

    for (iy, &y0) in ys.iter().enumerate() {
        for (ix, &x0) in xs.iter().enumerate() {
            progress((iy * xs.len() + ix) as f32 / total as f32);

            let (r, rest) = tile_in.split_at_mut(T * T);
            let (g, b) = rest.split_at_mut(T * T);
            r.par_chunks_mut(T)
                .zip(g.par_chunks_mut(T))
                .zip(b.par_chunks_mut(T))
                .enumerate()
                .for_each(|(dy, ((r, g), b))| {
                    let sy = reflect_coord(y0 + dy as isize, h);
                    let row = &src[sy * w * 3..(sy + 1) * w * 3];
                    for dx in 0..T {
                        let sx = reflect_coord(x0 + dx as isize, w);
                        let p = &row[sx * 3..sx * 3 + 3];
                        r[dx] = p[0].clamp(0.0, 1.0);
                        g[dx] = p[1].clamp(0.0, 1.0);
                        b[dx] = p[2].clamp(0.0, 1.0);
                    }
                });
            let in_mean = tile_in.iter().map(|&v| v as f64).sum::<f64>() / tile_in.len() as f64;

            let input = Array4::from_shape_vec((1, 3, T, T), tile_in.clone())?;
            let mut sess = session.lock().unwrap();
            let outputs = sess.run(ort::inputs![Tensor::from_array(input)?])?;
            let out = outputs[0].try_extract_array::<f32>()?;
            let out = out
                .as_slice()
                .ok_or_else(|| anyhow::anyhow!("RawNIND output is not contiguous"))?;
            let out_mean = out.iter().map(|&v| v as f64).sum::<f64>() / out.len() as f64;
            // A black tile has nothing to denoise, and a near-zero output mean can't be matched.
            let gain = if in_mean > 1e-6 && out_mean.abs() > 1e-12 {
                (in_mean / out_mean) as f32
            } else {
                0.0
            };

            let y_lo = y0.max(0) as usize;
            let y_hi = ((y0 + T as isize) as usize).min(h);
            let x_lo = x0.max(0) as usize;
            let x_hi = ((x0 + T as isize) as usize).min(w);
            residual
                .par_chunks_mut(w * 3)
                .zip(weight_sum.par_chunks_mut(w))
                .enumerate()
                .skip(y_lo)
                .take(y_hi - y_lo)
                .for_each(|(y, (res_row, w_row))| {
                    let dy = (y as isize - y0) as usize;
                    for x in x_lo..x_hi {
                        let dx = (x as isize - x0) as usize;
                        let wgt = weights[dy] * weights[dx];
                        if wgt == 0.0 {
                            continue;
                        }
                        w_row[x] += wgt;
                        if gain == 0.0 {
                            continue;
                        }
                        let t = dy * T + dx;
                        for c in 0..3 {
                            let i = c * T * T + t;
                            res_row[x * 3 + c] += wgt * (out[i] * gain - tile_in[i]);
                        }
                    }
                });
        }
    }

    let mut out_img = Rgb32FImage::new(w as u32, h as u32);
    out_img
        .par_chunks_mut(3)
        .zip(src.par_chunks(3))
        .zip(residual.par_chunks(3))
        .zip(weight_sum.par_iter())
        .for_each(|(((dst, p), res), &wsum)| {
            if wsum <= 0.0 {
                dst.copy_from_slice(p);
                return;
            }
            let k = strength.clamp(0.0, 1.0) / wsum;
            for c in 0..3 {
                dst[c] = (p[c] + k * res[c]).max(0.0);
            }
        });
    progress(1.0);
    Ok(out_img)
}

/// Offset (row, col) within the repeating 2x2 CFA where a block reads R G / G B. `None` for
/// anything but a 2x2 Bayer pattern with red and blue on the diagonal.
fn rggb_offset(cfa: &rawler::CFA) -> Option<(usize, usize)> {
    use rawler::cfa::CFAColor;
    if cfa.width != 2 || cfa.height != 2 {
        return None;
    }
    let is = |row: usize, col: usize, color: CFAColor| cfa.color_at(row, col) == color as usize;
    [(0, 0), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .find(|&(oy, ox)| {
            is(oy, ox, CFAColor::RED)
                && is(oy, ox + 1, CFAColor::GREEN)
                && is(oy + 1, ox, CFAColor::GREEN)
                && is(oy + 1, ox + 1, CFAColor::BLUE)
        })
}

/// RawNIND denoise of Bayer sensor data, in place and in raw units, before demosaicing. Each
/// photosite is normalised to [0, 1] with its own black and white level, as the model was
/// trained. The model returns full-resolution camera RGB; each photosite takes its own colour
/// from it (re-mosaicing, as darktable does), so demosaicing and everything after it stay the
/// same. Photosites at or near clipping are left alone. `strength` blends from the original (0)
/// to fully denoised (1). Fails on non-Bayer sensors, leaving the data untouched.
pub fn run_rawnind_bayer_denoise(
    raw: &mut rawler::RawImage,
    strength: f32,
    session: &Mutex<Session>,
    progress: impl Fn(f32),
) -> Result<()> {
    const T: usize = RAWNIND_BAYER_TILE;
    const T2: usize = 2 * T;

    let rawler::rawimage::RawPhotometricInterpretation::Cfa(config) = &raw.photometric else {
        anyhow::bail!("not a colour filter array raw");
    };
    let (oy, ox) = rggb_offset(&config.cfa)
        .ok_or_else(|| anyhow::anyhow!("CFA pattern '{}' is not Bayer", config.cfa.name))?;
    let width = raw.width;
    let (ax, ay, aw, ah) = match raw.active_area {
        Some(r) => (r.p.x, r.p.y, r.d.w, r.d.h),
        None => (0, 0, raw.width, raw.height),
    };
    // First row and column of a whole R G / G B block inside the active area.
    let r0 = ay + (oy + 2 - ay % 2) % 2;
    let c0 = ax + (ox + 2 - ax % 2) % 2;
    let ph = (ay + ah).saturating_sub(r0) / 2;
    let pw = (ax + aw).saturating_sub(c0) / 2;
    if raw.cpp != 1 || ph < 2 || pw < 2 || ax + aw > raw.width || ay + ah > raw.height {
        anyhow::bail!("unsupported sensor layout");
    }
    let rawler::RawImageData::Integer(data) = &mut raw.data else {
        anyhow::bail!("floating-point sensor data");
    };
    if data.len() != raw.width * raw.height {
        anyhow::bail!("sensor data size doesn't match its dimensions");
    }

    // Black level and range for each block site: R, G1, G2, B.
    let blacks = raw.blacklevel.as_bayer_array();
    let whites = raw.whitelevel.as_bayer_array();
    let mut black = [0.0f32; 4];
    let mut range = [0.0f32; 4];
    for k in 0..4 {
        let site = ((oy + k / 2) % 2) * 2 + (ox + k % 2) % 2;
        black[k] = blacks[site];
        range[k] = (whites[site] - blacks[site]).max(1.0);
    }

    // Normalised photosites, one RGGB block per packed pixel: [ph][pw][4].
    let mut packed = vec![0.0f32; ph * pw * 4];
    packed
        .par_chunks_mut(pw * 4)
        .enumerate()
        .for_each(|(py, row)| {
            let top = (r0 + 2 * py) * width + c0;
            let bottom = top + width;
            for px in 0..pw {
                let raw_values = [
                    data[top + 2 * px],
                    data[top + 2 * px + 1],
                    data[bottom + 2 * px],
                    data[bottom + 2 * px + 1],
                ];
                for k in 0..4 {
                    row[px * 4 + k] = (raw_values[k] as f32 - black[k]) / range[k];
                }
            }
        });

    let xs = tile_starts(pw, T, RAWNIND_BAYER_OVERLAP);
    let ys = tile_starts(ph, T, RAWNIND_BAYER_OVERLAP);
    let weights: Vec<f32> = (0..T)
        .map(|u| tile_weight(u, T, RAWNIND_BAYER_OVERLAP, RAWNIND_BAYER_BORDER))
        .collect();

    // Per-photosite sum of weighted denoised values, and per-block sum of the weights.
    let mut acc = vec![0.0f32; ph * pw * 4];
    let mut weight_sum = vec![0.0f32; ph * pw];
    let mut tile_in = vec![0.0f32; 4 * T * T];
    let total = xs.len() * ys.len();
    let mut failed = 0;

    for (iy, &y0) in ys.iter().enumerate() {
        for (ix, &x0) in xs.iter().enumerate() {
            progress((iy * xs.len() + ix) as f32 / total as f32);

            for (k, plane) in tile_in.chunks_mut(T * T).enumerate() {
                plane.par_chunks_mut(T).enumerate().for_each(|(dy, row)| {
                    let sy = reflect_coord(y0 + dy as isize, ph);
                    let src = &packed[sy * pw * 4..(sy + 1) * pw * 4];
                    for (dx, v) in row.iter_mut().enumerate() {
                        let sx = reflect_coord(x0 + dx as isize, pw);
                        *v = src[sx * 4 + k].clamp(0.0, 1.0);
                    }
                });
            }
            let in_mean = tile_in.iter().map(|&v| v as f64).sum::<f64>() / tile_in.len() as f64;

            let input = Array4::from_shape_vec((1, 4, T, T), tile_in.clone())?;
            let mut sess = session.lock().unwrap();
            let outputs = sess.run(ort::inputs![Tensor::from_array(input)?])?;
            let out = outputs[0].try_extract_array::<f32>()?;
            let out = out
                .as_slice()
                .ok_or_else(|| anyhow::anyhow!("RawNIND output is not contiguous"))?;
            if out.len() != 3 * T2 * T2 {
                anyhow::bail!("unexpected RawNIND Bayer output size {}", out.len());
            }
            // Each photosite's own colour from the model's camera RGB: R, G1, G2, B.
            let mosaic = |dy: usize, dx: usize| {
                let at = |c: usize, y: usize, x: usize| out[c * T2 * T2 + y * T2 + x];
                [
                    at(0, 2 * dy, 2 * dx),
                    at(1, 2 * dy, 2 * dx + 1),
                    at(1, 2 * dy + 1, 2 * dx),
                    at(2, 2 * dy + 1, 2 * dx + 1),
                ]
            };
            let out_mean = (0..T * T)
                .into_par_iter()
                .map(|t| mosaic(t / T, t % T).iter().map(|&v| v as f64).sum::<f64>())
                .sum::<f64>()
                / (4 * T * T) as f64;
            // Matched like for like, as in `run_rawnind_denoise`. A black tile stays black.
            let gain = if in_mean <= 1e-6 {
                0.0
            } else if out_mean.is_finite() && out_mean.abs() > 1e-12 {
                (in_mean / out_mean) as f32
            } else {
                failed += 1;
                continue;
            };

            let y_lo = y0.max(0) as usize;
            let y_hi = ((y0 + T as isize) as usize).min(ph);
            let x_lo = x0.max(0) as usize;
            let x_hi = ((x0 + T as isize) as usize).min(pw);
            acc.par_chunks_mut(pw * 4)
                .zip(weight_sum.par_chunks_mut(pw))
                .enumerate()
                .skip(y_lo)
                .take(y_hi - y_lo)
                .for_each(|(y, (acc_row, w_row))| {
                    let dy = (y as isize - y0) as usize;
                    for x in x_lo..x_hi {
                        let dx = (x as isize - x0) as usize;
                        let wgt = weights[dy] * weights[dx];
                        if wgt == 0.0 {
                            continue;
                        }
                        w_row[x] += wgt;
                        let m = mosaic(dy, dx);
                        for k in 0..4 {
                            acc_row[x * 4 + k] += wgt * gain * m[k];
                        }
                    }
                });
        }
    }
    if failed == total {
        anyhow::bail!("RawNIND Bayer produced no usable output");
    }
    if failed > 0 {
        log::warn!("RawNIND Bayer: skipped {failed} of {total} tiles with invalid output");
    }

    let strength = strength.clamp(0.0, 1.0);
    data[r0 * width..(r0 + 2 * ph) * width]
        .par_chunks_mut(2 * width)
        .enumerate()
        .for_each(|(py, rows)| {
            let (top, bottom) = rows.split_at_mut(width);
            for px in 0..pw {
                let p = py * pw + px;
                let wsum = weight_sum[p];
                if wsum <= 0.0 {
                    continue;
                }
                let c = c0 + 2 * px;
                let mut values = [top[c], top[c + 1], bottom[c], bottom[c + 1]];
                for (k, value) in values.iter_mut().enumerate() {
                    let original = packed[p * 4 + k];
                    // Clipped photosites hold no noise worth removing, only lost detail.
                    if original >= 0.99 {
                        continue;
                    }
                    let denoised = acc[p * 4 + k] / wsum;
                    let v = original + strength * (denoised - original);
                    *value = (black[k] + v * range[k])
                        .round()
                        .clamp(0.0, u16::MAX as f32) as u16;
                }
                top[c] = values[0];
                top[c + 1] = values[1];
                bottom[c] = values[2];
                bottom[c + 1] = values[3];
            }
        });
    progress(1.0);
    Ok(())
}

/// Catmull-Rom 2x upsampling of one planar channel (half-pixel centres, edges clamped). Output
/// pixel 2i sits at input i - 1/4 and 2i + 1 at i + 1/4, so both use fixed four-tap weights.
fn bicubic_2x(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    const NEAR: [f32; 4] = [-0.023_437_5, 0.226_562_5, 0.867_187_5, -0.070_312_5];
    let tap = |p: &dyn Fn(isize) -> f32, i: isize, odd: bool| {
        if odd {
            NEAR[3] * p(i - 1) + NEAR[2] * p(i) + NEAR[1] * p(i + 1) + NEAR[0] * p(i + 2)
        } else {
            NEAR[0] * p(i - 2) + NEAR[1] * p(i - 1) + NEAR[2] * p(i) + NEAR[3] * p(i + 1)
        }
    };
    let mut rows = vec![0.0f32; h * 2 * w];
    rows.par_chunks_mut(2 * w).enumerate().for_each(|(y, out)| {
        let row = &src[y * w..(y + 1) * w];
        let p = |x: isize| row[x.clamp(0, w as isize - 1) as usize];
        for (x2, o) in out.iter_mut().enumerate() {
            *o = tap(&p, (x2 / 2) as isize, x2 % 2 == 1);
        }
    });
    dst.par_chunks_mut(2 * w).enumerate().for_each(|(y2, out)| {
        for (x, o) in out.iter_mut().enumerate() {
            let p = |y: isize| rows[y.clamp(0, h as isize - 1) as usize * 2 * w + x];
            *o = tap(&p, (y2 / 2) as isize, y2 % 2 == 1);
        }
    });
}

/// Sum of the feathering weights of every tile covering each output pixel along one axis.
/// Tiles form a grid and weights are separable, so the 2-D sum is row_sum[y] * col_sum[x].
fn tile_weight_sums(starts: &[isize], len: usize, weights: &[f32], scale: usize) -> Vec<f32> {
    let mut sums = vec![0.0f32; len];
    for &s in starts {
        let s = s * scale as isize;
        for (u, &wgt) in weights.iter().enumerate() {
            let p = s + u as isize;
            if p >= 0 && (p as usize) < len {
                sums[p as usize] += wgt;
            }
        }
    }
    sums
}

/// 2x AI super-resolution of a display-referred sRGB image (values clamped to [0, 1]).
/// `strength` blends from plain bicubic (0) to the full model output (1). `progress` gets the
/// fraction of tiles done before each tile and returns false to abort.
pub fn run_realplksr_upscale(
    rgb_img: &Rgb32FImage,
    strength: f32,
    session: &Mutex<Session>,
    progress: impl Fn(f32) -> bool,
) -> Result<Rgb32FImage> {
    const T: usize = REALPLKSR_TILE;
    const S: usize = 2;
    const TO: usize = T * S;
    let (w, h) = (rgb_img.width() as usize, rgb_img.height() as usize);
    let (ow, oh) = (w * S, h * S);
    let src = rgb_img.as_raw();
    let strength = strength.clamp(0.0, 1.0);
    let xs = tile_starts(w, T, REALPLKSR_OVERLAP);
    let ys = tile_starts(h, T, REALPLKSR_OVERLAP);
    // Feathering happens at output resolution: every distance doubles.
    let weights: Vec<f32> = (0..TO)
        .map(|u| tile_weight(u, TO, S * REALPLKSR_OVERLAP, S * REALPLKSR_BORDER))
        .collect();
    let col_sums = tile_weight_sums(&xs, ow, &weights, S);
    let row_sums = tile_weight_sums(&ys, oh, &weights, S);

    let mut acc = vec![0.0f32; ow * oh * 3];
    let mut tile_in = vec![0.0f32; 3 * T * T];
    let mut bicubic = vec![0.0f32; if strength < 1.0 { 3 * TO * TO } else { 0 }];
    let total = xs.len() * ys.len();

    for (iy, &y0) in ys.iter().enumerate() {
        for (ix, &x0) in xs.iter().enumerate() {
            if !progress((iy * xs.len() + ix) as f32 / total as f32) {
                return Err(anyhow::anyhow!("Upscaling cancelled"));
            }

            let (r, rest) = tile_in.split_at_mut(T * T);
            let (g, b) = rest.split_at_mut(T * T);
            r.par_chunks_mut(T)
                .zip(g.par_chunks_mut(T))
                .zip(b.par_chunks_mut(T))
                .enumerate()
                .for_each(|(dy, ((r, g), b))| {
                    let sy = reflect_coord(y0 + dy as isize, h);
                    let row = &src[sy * w * 3..(sy + 1) * w * 3];
                    for dx in 0..T {
                        let sx = reflect_coord(x0 + dx as isize, w);
                        r[dx] = row[sx * 3].clamp(0.0, 1.0);
                        g[dx] = row[sx * 3 + 1].clamp(0.0, 1.0);
                        b[dx] = row[sx * 3 + 2].clamp(0.0, 1.0);
                    }
                });
            if strength < 1.0 {
                for c in 0..3 {
                    bicubic_2x(
                        &tile_in[c * T * T..(c + 1) * T * T],
                        T,
                        T,
                        &mut bicubic[c * TO * TO..(c + 1) * TO * TO],
                    );
                }
            }

            let input = Array4::from_shape_vec((1, 3, T, T), tile_in.clone())?;
            let mut sess = session.lock().unwrap();
            let outputs = sess.run(ort::inputs![Tensor::from_array(input)?])?;
            let out = outputs[0].try_extract_array::<f32>()?;
            let out = out
                .as_slice()
                .ok_or_else(|| anyhow::anyhow!("Upscale output is not contiguous"))?;
            if out.len() != 3 * TO * TO {
                return Err(anyhow::anyhow!(
                    "Unexpected upscale output size {}",
                    out.len()
                ));
            }

            let (oy0, ox0) = (y0 * S as isize, x0 * S as isize);
            let y_lo = oy0.max(0) as usize;
            let y_hi = ((oy0 + TO as isize) as usize).min(oh);
            let x_lo = ox0.max(0) as usize;
            let x_hi = ((ox0 + TO as isize) as usize).min(ow);
            let bicubic = &bicubic;
            acc.par_chunks_mut(ow * 3)
                .enumerate()
                .skip(y_lo)
                .take(y_hi - y_lo)
                .for_each(|(y, acc_row)| {
                    let dy = (y as isize - oy0) as usize;
                    for x in x_lo..x_hi {
                        let dx = (x as isize - ox0) as usize;
                        let wgt = weights[dy] * weights[dx];
                        if wgt == 0.0 {
                            continue;
                        }
                        let t = dy * TO + dx;
                        for c in 0..3 {
                            let i = c * TO * TO + t;
                            let v = if strength < 1.0 {
                                bicubic[i] + strength * (out[i] - bicubic[i])
                            } else {
                                out[i]
                            };
                            acc_row[x * 3 + c] += wgt * v;
                        }
                    }
                });
        }
    }

    acc.par_chunks_mut(ow * 3)
        .zip(row_sums.par_iter())
        .for_each(|(row, &ry)| {
            for (x, px) in row.chunks_mut(3).enumerate() {
                let wsum = ry * col_sums[x];
                for v in px {
                    *v = if wsum > 0.0 {
                        (*v / wsum).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        });
    Rgb32FImage::from_raw(ow as u32, oh as u32, acc)
        .ok_or_else(|| anyhow::anyhow!("Failed to build upscaled image"))
}

pub fn run_ai_upscale(
    rgb_img: &Rgb32FImage,
    session: &Mutex<Session>,
    scale: u32,
    on_progress: &dyn Fn(f32),
) -> Result<Rgb32FImage> {
    run_tiled(rgb_img, session, UPSCALE_TILE, scale, on_progress)
}

#[cfg(test)]
mod working_space_tests {
    /// RawNIND gets the working space as it is, which only works while that is Rec.2020.
    #[test]
    fn rawnind_input_is_the_working_space() {
        assert_eq!(
            crate::render::color_space::WORKING,
            crate::render::color_space::REC2020
        );
    }
}
