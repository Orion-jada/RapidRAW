use crate::ai::base_cache::{BaseCache, CachedBase, HALF_CHUNK, entry_key, source_string};
use crate::app::settings::AppSettings;
use crate::app::state::{AppState, LoadedImage};
use crate::decode::formats::is_raw_file;
use crate::decode::image_loader::{load_base_image_from_bytes, raw_preprocessing_color_nr};
use crate::render::adjustment_utils::is_effect_enabled;
use crate::render::color_space::working_luma;
use half::f16;
use half::slice::HalfFloatSliceExt;
use image::{DynamicImage, GenericImageView, Rgb32FImage, imageops};
use rayon::prelude::*;
use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::Manager;

const MODEL_TAG: &str = "nind-v7";
const RAWNIND_MODEL_TAG: &str = "rawnind-v2";
const RAWNIND_BAYER_MODEL_TAG: &str = "rawnind-bayer-v2";
const RAW9_TAG: &str = "raw9-v2";
const BM3D_TAG: &str = "bm3d-v4";
const BM3D_INTENSITY: f32 = 0.15;

static CACHE: BaseCache = BaseCache::new(
    "ai_denoise",
    "rrdn",
    b"RRDN0003",
    b"RRDN0002",
    "ai-denoise",
    "AI denoise",
);
static DEFAULT_METHOD: Mutex<DenoiseMethod> = Mutex::new(DenoiseMethod::Auto);

pub fn initialize_cache_dir(cache_dir: &Path) {
    CACHE.initialize_dir(cache_dir);
}

pub fn set_disk_cache_limit_gb(limit_gb: u32) {
    CACHE.set_disk_limit_gb(limit_gb);
}

pub fn is_enabled(adjustments: &serde_json::Value) -> bool {
    is_effect_enabled(adjustments, "noiseReduction", "aiDenoiseEnabled")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DenoiseMethod {
    /// RawNIND for RAWs and NIND for everything else, as the Denoise window picks.
    Auto,
    RawNind,
    RawNindBayer,
    Nind,
    Raw9,
    Bm3d,
}

impl DenoiseMethod {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::RawNind,
        Self::RawNindBayer,
        Self::Nind,
        Self::Raw9,
        Self::Bm3d,
    ];

    fn parse(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Self::Auto),
            "rawnind" => Some(Self::RawNind),
            "rawnind_bayer" => Some(Self::RawNindBayer),
            "nind" => Some(Self::Nind),
            "raw9" => Some(Self::Raw9),
            "bm3d" => Some(Self::Bm3d),
            _ => None,
        }
    }

    /// A photo's own model, or the default from the settings if it's on "ai" or has none.
    pub fn from_adjustments(adjustments: &serde_json::Value) -> Self {
        adjustments["aiDenoiseMethod"]
            .as_str()
            .and_then(Self::parse)
            .unwrap_or_else(default_method)
    }

    /// The model that runs on a file. RawNIND and Apple RAW 9 only take RAWs.
    fn for_source(self, source: &str) -> Self {
        let is_raw = is_raw_file(source);
        match self {
            Self::Auto if is_raw => Self::RawNind,
            Self::Auto | Self::RawNind | Self::RawNindBayer | Self::Raw9 if !is_raw => Self::Nind,
            method => method,
        }
    }

    pub fn tag(self, source: &str) -> &'static str {
        match self.for_source(source) {
            Self::Auto | Self::Nind => MODEL_TAG,
            Self::RawNind => RAWNIND_MODEL_TAG,
            Self::RawNindBayer => RAWNIND_BAYER_MODEL_TAG,
            Self::Raw9 => RAW9_TAG,
            Self::Bm3d => BM3D_TAG,
        }
    }
}

fn default_method() -> DenoiseMethod {
    *DEFAULT_METHOD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets the model for photos without their own and returns whether it changed. Previews rendered
/// with the old one go stale, like after any change to what's in the cache.
pub fn set_default_method(name: Option<&str>) -> bool {
    let method = name
        .and_then(DenoiseMethod::parse)
        .unwrap_or(DenoiseMethod::Auto);
    let previous = std::mem::replace(
        &mut *DEFAULT_METHOD.lock().unwrap_or_else(|e| e.into_inner()),
        method,
    );
    let changed = previous != method;
    if changed {
        CACHE.bump_epoch();
    }
    changed
}

type Session = Arc<Mutex<ort::session::Session>>;

pub fn cache_epoch() -> u64 {
    CACHE.epoch()
}

pub fn full_strength(path: &str, method: DenoiseMethod) -> Option<Arc<CachedBase>> {
    let source = source_string(path);
    CACHE.load(&entry_key(&source, method.tag(&source)), &source)
}

pub fn blend_strength(adjustments: &serde_json::Value) -> (f32, f32) {
    let amount =
        (adjustments["aiDenoiseAmount"].as_f64().unwrap_or(100.0) as f32 / 100.0).clamp(0.0, 1.0);
    let detail =
        (adjustments["aiDenoiseDetail"].as_f64().unwrap_or(15.0) as f32 / 100.0).clamp(0.0, 1.0);
    (amount, detail)
}

pub fn blend_into(out: &mut [f32], denoised: &[f16], (amount, detail): (f32, f32)) {
    let luma_keep = 1.0 - amount * (1.0 - detail);
    let chroma_keep = 1.0 - amount;
    let [luma_r, luma_g, luma_b] = working_luma();

    out.par_chunks_mut(HALF_CHUNK)
        .zip(denoised.par_chunks(HALF_CHUNK))
        .for_each(|(chunk, dn_chunk)| {
            let mut dn_values = vec![0.0f32; dn_chunk.len()];
            dn_chunk.convert_to_f32_slice(&mut dn_values);
            for (px, dn) in chunk
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(dn_values.as_chunks::<3>().0)
            {
                let r = [px[0] - dn[0], px[1] - dn[1], px[2] - dn[2]];
                let r_luma = luma_r * r[0] + luma_g * r[1] + luma_b * r[2];
                for c in 0..3 {
                    px[c] = dn[c] + chroma_keep * (r[c] - r_luma) + luma_keep * r_luma;
                }
            }
        });
}

pub fn apply_ai_denoise<'a>(
    base: &'a DynamicImage,
    path: &str,
    adjustments: &serde_json::Value,
) -> Cow<'a, DynamicImage> {
    if !is_enabled(adjustments) {
        return Cow::Borrowed(base);
    }

    let strength = blend_strength(adjustments);
    if strength.0 <= 0.0 {
        return Cow::Borrowed(base);
    }

    let method = DenoiseMethod::from_adjustments(adjustments);
    let Some(entry) = full_strength(path, method) else {
        return Cow::Borrowed(base);
    };

    let (w, h) = base.dimensions();
    let resized: Option<Vec<f16>> = ((entry.width, entry.height) != (w, h)).then(|| {
        let resized = imageops::resize(&entry.to_rgb32f(), w, h, imageops::FilterType::Triangle);
        resized
            .as_raw()
            .par_iter()
            .map(|v| f16::from_f32(*v))
            .collect()
    });
    let denoised: &[f16] = resized.as_deref().unwrap_or(&entry.data);

    let mut out = base.to_rgb32f();
    blend_into(&mut out, denoised, strength);

    Cow::Owned(DynamicImage::ImageRgb32F(out))
}

const GRID_PERIOD: usize = 16;
const GRID_LATTICE: usize = 4;
const GRID_PHASES: usize = GRID_LATTICE * GRID_LATTICE;
const GRID_TAPS: usize = 7;
const GRID_CLIP: f32 = 1e-3;
const NYQUIST_STEP: usize = 4;
const NYQUIST_FULL: f32 = 1e-3;
const NYQUIST_NONE: f32 = 2e-3;

fn median_across_blocks(src: &[f32], dst: &mut [f32], count: usize, stride: usize) {
    const NETWORK: [(usize, usize); 16] = [
        (0, 6),
        (2, 3),
        (4, 5),
        (0, 2),
        (1, 4),
        (3, 6),
        (0, 1),
        (2, 5),
        (3, 4),
        (1, 2),
        (4, 6),
        (2, 3),
        (4, 5),
        (1, 2),
        (3, 4),
        (5, 6),
    ];
    let reach = (GRID_TAPS / 2) as isize;
    dst.par_chunks_exact_mut(GRID_PHASES)
        .enumerate()
        .for_each(|(block, out)| {
            let line = block / stride % count;
            let first = block - line * stride;
            let mut taps: [[f32; GRID_PHASES]; GRID_TAPS] = std::array::from_fn(|t| {
                let at = (line as isize + t as isize - reach).clamp(0, count as isize - 1) as usize;
                let b = first + at * stride;
                src[b * GRID_PHASES..(b + 1) * GRID_PHASES]
                    .try_into()
                    .expect("block holds every phase")
            });
            for (a, b) in NETWORK {
                let (lo, hi) = (taps[a], taps[b]);
                for p in 0..GRID_PHASES {
                    taps[a][p] = lo[p].min(hi[p]);
                    taps[b][p] = lo[p].max(hi[p]);
                }
            }
            out.copy_from_slice(&taps[GRID_TAPS / 2]);
        });
}

fn nyquist_signs(x: usize, y: usize) -> [f32; 3] {
    let sign = |n: usize| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    [sign(x + y), sign(y), sign(x)]
}

fn remove_nyquist_patterns(image: &mut Rgb32FImage, c: usize, detail: &mut [f32]) {
    const SPLINE: [f32; 10] = [1.0, 3.0, 6.0, 10.0, 12.0, 12.0, 10.0, 6.0, 3.0, 1.0];
    let w = image.width() as usize;
    let h = image.height() as usize;
    let (sw, sh) = (w.div_ceil(NYQUIST_STEP), h.div_ceil(NYQUIST_STEP));
    let reach = SPLINE.len() / 2 - NYQUIST_STEP / 2;
    let taps = |center: usize, len: usize| {
        let start = center * NYQUIST_STEP;
        SPLINE
            .iter()
            .enumerate()
            .map(move |(t, &k)| ((start + t).saturating_sub(reach).min(len - 1), k / 64.0))
    };

    let mut rows = vec![[0.0f32; 3]; h * sw];
    rows.par_chunks_exact_mut(sw)
        .enumerate()
        .for_each(|(y, out)| {
            let line = &detail[y * w..(y + 1) * w];
            for (sx, acc) in out.iter_mut().enumerate() {
                for (x, k) in taps(sx, w) {
                    let v = line[x] * k;
                    for (a, s) in acc.iter_mut().zip(nyquist_signs(x, y)) {
                        *a += v * s;
                    }
                }
            }
        });

    let mut amplitude = [
        vec![0.0f32; sw * sh],
        vec![0.0f32; sw * sh],
        vec![0.0f32; sw * sh],
    ];
    let [checker, across, along] = &mut amplitude;
    checker
        .par_chunks_exact_mut(sw)
        .zip(across.par_chunks_exact_mut(sw))
        .zip(along.par_chunks_exact_mut(sw))
        .enumerate()
        .for_each(|(sy, ((p0, p1), p2))| {
            for (y, k) in taps(sy, h) {
                for (sx, acc) in rows[y * sw..(y + 1) * sw].iter().enumerate() {
                    p0[sx] += acc[0] * k;
                    p1[sx] += acc[1] * k;
                    p2[sx] += acc[2] * k;
                }
            }
        });
    drop(rows);
    for plane in &mut amplitude {
        box_filter(plane, sw, sh, 1, 1, 1);
    }

    let (fw, fh) = ((sw * NYQUIST_STEP) as f32, (sh * NYQUIST_STEP) as f32);
    image
        .par_chunks_exact_mut(w * 3)
        .zip(detail.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (row, det))| {
            let v = (y as f32 + 0.5) / fh;
            for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let tap = BilinearTap::new((x as f32 + 0.5) / fw, v, sw, sh);
                let mut pattern = 0.0;
                for (plane, s) in amplitude.iter().zip(nyquist_signs(x, y)) {
                    let a = tap.sample(plane);
                    let keep =
                        ((NYQUIST_NONE - a.abs()) / (NYQUIST_NONE - NYQUIST_FULL)).clamp(0.0, 1.0);
                    pattern += a * keep * s;
                }
                px[c] -= pattern;
                det[x] -= pattern;
            }
        });
}

fn remove_tile_grid(image: &mut Rgb32FImage) {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (bw, bh) = (w.div_ceil(GRID_PERIOD), h.div_ceil(GRID_PERIOD));
    if bw < 2 || bh < 2 {
        return;
    }

    for c in 0..3 {
        let mut detail: Vec<f32> = image.as_raw().par_chunks_exact(3).map(|px| px[c]).collect();
        let mut low = detail.clone();
        box_filter(&mut low, w, h, 1, GRID_PERIOD / 2, GRID_PERIOD / 2 - 1);
        detail
            .par_iter_mut()
            .zip(low.par_iter())
            .for_each(|(d, &l)| *d -= l);
        drop(low);

        remove_nyquist_patterns(image, c, &mut detail);

        let mut blocks = vec![0.0f32; bw * bh * GRID_PHASES];
        let share = (GRID_PHASES as f32) / (GRID_PERIOD * GRID_PERIOD) as f32;
        blocks
            .par_chunks_exact_mut(bw * GRID_PHASES)
            .enumerate()
            .for_each(|(by, row)| {
                for py in 0..GRID_PERIOD {
                    let y = (by * GRID_PERIOD + py).min(h - 1);
                    let lane_y = py % GRID_LATTICE * GRID_LATTICE;
                    for bx in 0..bw {
                        for px in 0..GRID_PERIOD {
                            let i = y * w + (bx * GRID_PERIOD + px).min(w - 1);
                            row[bx * GRID_PHASES + lane_y + px % GRID_LATTICE] +=
                                detail[i].clamp(-GRID_CLIP, GRID_CLIP) * share;
                        }
                    }
                }
            });
        drop(detail);

        let mut across = vec![0.0f32; blocks.len()];
        median_across_blocks(&blocks, &mut across, bw, 1);
        median_across_blocks(&across, &mut blocks, bh, bw);
        drop(across);

        blocks
            .par_chunks_exact_mut(GRID_PHASES)
            .for_each(|pattern| {
                let mean = pattern.iter().sum::<f32>() / GRID_PHASES as f32;
                pattern.iter_mut().for_each(|v| *v -= mean);
            });

        image
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let (by, lane_y) = (y / GRID_PERIOD, y % GRID_LATTICE * GRID_LATTICE);
                for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let block = by * bw + x / GRID_PERIOD;
                    let v = blocks[block * GRID_PHASES + lane_y + x % GRID_LATTICE];
                    px[c] = (px[c] - v).clamp(0.0, 1.0);
                }
            });
    }
}

fn restore_low_frequencies(denoised: &mut Rgb32FImage, source: &Rgb32FImage) {
    const FACTOR: usize = 16;
    let (w, h) = (source.width() as usize, source.height() as usize);
    let (sw, sh) = (w.div_ceil(FACTOR), h.div_ceil(FACTOR));
    if sw < 2 || sh < 2 {
        return;
    }

    let src = source.as_raw();
    let dn = denoised.as_raw();
    let planes: Vec<Vec<f32>> = (0..3)
        .map(|c| {
            let mut plane = vec![0.0f32; sw * sh];
            plane
                .par_chunks_exact_mut(sw)
                .enumerate()
                .for_each(|(sy, row)| {
                    let y_range = sy * FACTOR..((sy + 1) * FACTOR).min(h);
                    for (sx, out) in row.iter_mut().enumerate() {
                        let x_range = sx * FACTOR..((sx + 1) * FACTOR).min(w);
                        let mut acc = 0.0f32;
                        for y in y_range.clone() {
                            for x in x_range.clone() {
                                let i = (y * w + x) * 3 + c;
                                acc += src[i] - dn[i];
                            }
                        }
                        *out = acc / (y_range.len() * x_range.len()) as f32;
                    }
                });
            for _ in 0..3 {
                box_filter(&mut plane, sw, sh, 1, 1, 1);
            }
            plane
        })
        .collect();

    denoised
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let tap = BilinearTap::new((x as f32 + 0.5) / w as f32, v, sw, sh);
                for (c, plane) in planes.iter().enumerate() {
                    row[x * 3 + c] += tap.sample(plane);
                }
            }
        });
}

enum Denoiser {
    Nind(Session),
    /// RAWs, with the settings their base image is decoded with.
    RawNind(Session, Box<AppSettings>),
    /// These two have the app handle to load RawNIND for RAWs they can't take.
    RawNindBayer(Session, Box<AppSettings>, tauri::AppHandle),
    Raw9(Box<AppSettings>, tauri::AppHandle),
    Bm3d,
}

/// RawNIND is trained on noise straight out of demosaicing, so a RAW is denoised from before the
/// raw pre-pass (chroma smoothing, sharpening), which is then applied to the result, as the
/// Denoise window's saved DNG gets it when opened. With Apple RAW 9 the editor's image comes from
/// Apple's develop instead, so it's denoised as it is. RawNIND keeps highlight headroom and matches
/// each tile's brightness itself, so NIND's fix-ups in `run_denoiser` aren't needed.
fn run_rawnind(
    base: &DynamicImage,
    source: &str,
    settings: &AppSettings,
    session: &Mutex<ort::session::Session>,
    on_progress: &dyn Fn(f32),
) -> Result<Rgb32FImage, String> {
    let color_nr = raw_preprocessing_color_nr(settings);
    let skip_pre_pass = !settings.use_apple_raw9.unwrap_or(false) && color_nr > 0.0;
    let before_pre_pass = skip_pre_pass
        .then(|| {
            let mut settings = settings.clone();
            settings.raw_preprocessing_color_nr = Some(0.0);
            let bytes = fs::read(source).ok()?;
            load_base_image_from_bytes(&bytes, source, false, &settings, None).ok()
        })
        .flatten()
        .filter(|image| image.dimensions() == base.dimensions());

    let input = before_pre_pass.as_ref().unwrap_or(base).to_rgb32f();
    let denoised = crate::ai::tiling::run_rawnind_denoise(&input, 1.0, session, on_progress)
        .map_err(|e| e.to_string())?;
    let output = DynamicImage::ImageRgb32F(denoised);
    let output = if before_pre_pass.is_some() {
        crate::decode::develop::enhance(output, color_nr)
    } else {
        output
    };
    Ok(output.into_rgb32f())
}

/// RawNIND Bayer denoises the sensor data, so the RAW is developed again, without the raw pre-pass,
/// which is then applied to the result as for RawNIND. Fails for sensors that aren't Bayer (X-Trans,
/// Foveon, linear DNG).
fn run_rawnind_bayer(
    base: &DynamicImage,
    source: &str,
    settings: &AppSettings,
    session: &Mutex<ort::session::Session>,
    on_progress: &dyn Fn(f32),
) -> Result<Rgb32FImage, String> {
    let bytes = fs::read(source).map_err(|e| e.to_string())?;
    let output =
        crate::denoising::develop_with_bayer_denoise(&bytes, settings, 1.0, session, on_progress)?;
    if output.dimensions() != base.dimensions() {
        return Err("its size differs from the editor's image".to_string());
    }
    let output = crate::decode::develop::enhance(output, raw_preprocessing_color_nr(settings));
    Ok(output.into_rgb32f())
}

/// Apple RAW 9 denoises as it develops. When the editor shows Apple's develop too, that's the
/// result. Otherwise its colors don't match the editor's, so only what the noise reduction took out
/// is taken out of the editor's image.
fn run_raw9(
    base: &DynamicImage,
    source: &str,
    settings: &AppSettings,
) -> Result<Rgb32FImage, String> {
    let bytes = fs::read(source).map_err(|e| e.to_string())?;
    let denoised = crate::decode::apple_raw::denoise_raw9(&bytes, source, 1.0)
        .map_err(|e| e.to_string())?
        .into_rgb32f();
    if denoised.dimensions() != base.dimensions() {
        return Err("its size differs from the editor's image".to_string());
    }
    if settings.use_apple_raw9.unwrap_or(false)
        && !crate::linear_dng::is_developed_file(source, &bytes)
    {
        return Ok(denoised);
    }
    let undenoised = crate::decode::apple_raw::denoise_raw9(&bytes, source, 0.0)
        .map_err(|e| e.to_string())?
        .into_rgb32f();
    let mut output = base.to_rgb32f();
    output
        .par_iter_mut()
        .zip(denoised.par_iter().zip(undenoised.par_iter()))
        .for_each(|(out, (with, without))| *out += with - without);
    Ok(output)
}

/// For a RAW the chosen model can't take after all.
fn run_rawnind_instead(
    base: &DynamicImage,
    source: &str,
    settings: &AppSettings,
    app_handle: &tauri::AppHandle,
    on_progress: &dyn Fn(f32),
) -> Result<Rgb32FImage, String> {
    let state = app_handle.state::<AppState>();
    let session = tauri::async_runtime::block_on(crate::ai::models::get_or_init_raw_denoise_model(
        app_handle,
        &state.ai_state,
        &state.ai_init_lock,
    ))
    .map_err(|e| e.to_string())?;
    run_rawnind(base, source, settings, &session, on_progress)
}

fn run_denoiser(
    base: &DynamicImage,
    denoiser: &Denoiser,
    path: &str,
    on_progress: &(dyn Fn(f32) + Sync),
) -> Result<Rgb32FImage, String> {
    let source = base.to_rgb32f();
    let mut output = match denoiser {
        Denoiser::RawNind(session, settings) => {
            return run_rawnind(base, path, settings, session, on_progress);
        }
        Denoiser::RawNindBayer(session, settings, app_handle) => {
            return run_rawnind_bayer(base, path, settings, session, on_progress).or_else(
                |error| {
                    log::warn!(
                        "RawNIND Bayer can't denoise '{}', using RawNIND instead: {}",
                        path,
                        error
                    );
                    run_rawnind_instead(base, path, settings, app_handle, on_progress)
                },
            );
        }
        Denoiser::Raw9(settings, app_handle) => {
            return run_raw9(base, path, settings).or_else(|error| {
                log::warn!(
                    "Apple RAW 9 can't denoise '{}', using RawNIND instead: {}",
                    path,
                    error
                );
                run_rawnind_instead(base, path, settings, app_handle, on_progress)
            });
        }
        Denoiser::Nind(session) => {
            let mut output = crate::ai::tiling::run_ai_denoise(&source, session, on_progress)
                .map_err(|e| e.to_string())?
                .into_rgb32f();
            remove_tile_grid(&mut output);
            output
        }
        Denoiser::Bm3d => crate::ai::bm3d::denoise(&source, BM3D_INTENSITY, on_progress),
    };

    output
        .par_iter_mut()
        .zip(source.as_raw().par_iter())
        .for_each(|(dn, &src)| *dn += src - src.clamp(0.0, 1.0));

    restore_low_frequencies(&mut output, &source);
    Ok(output)
}

async fn load_denoiser(
    app_handle: tauri::AppHandle,
    method: DenoiseMethod,
    source: String,
) -> Result<Denoiser, String> {
    let app_handle = &app_handle;
    let state = app_handle.state::<AppState>();
    let settings = crate::app::settings::load_settings(app_handle.clone()).unwrap_or_default();
    match method.for_source(&source) {
        DenoiseMethod::Bm3d => Ok(Denoiser::Bm3d),
        DenoiseMethod::Auto | DenoiseMethod::Nind => crate::ai::models::get_or_init_denoise_model(
            app_handle,
            &state.ai_state,
            &state.ai_init_lock,
        )
        .await
        .map(Denoiser::Nind)
        .map_err(|e| e.to_string()),
        DenoiseMethod::Raw9 if crate::decode::apple_raw::is_raw9_supported_for_path(&source) => {
            Ok(Denoiser::Raw9(Box::new(settings), app_handle.clone()))
        }
        // RawNIND Bayer develops with rawler, which wouldn't match Apple's develop in the editor.
        DenoiseMethod::RawNindBayer if !settings.use_apple_raw9.unwrap_or(false) => {
            crate::ai::models::get_or_init_raw_bayer_denoise_model(
                app_handle,
                &state.ai_state,
                &state.ai_init_lock,
            )
            .await
            .map(|session| Denoiser::RawNindBayer(session, Box::new(settings), app_handle.clone()))
            .map_err(|e| e.to_string())
        }
        _ => crate::ai::models::get_or_init_raw_denoise_model(
            app_handle,
            &state.ai_state,
            &state.ai_init_lock,
        )
        .await
        .map(|session| Denoiser::RawNind(session, Box::new(settings)))
        .map_err(|e| e.to_string()),
    }
}

pub fn ensure_generated(
    app_handle: &tauri::AppHandle,
    loaded_image: &LoadedImage,
    adjustments: &serde_json::Value,
) {
    if !is_enabled(adjustments) {
        return;
    }

    let source = source_string(&loaded_image.path);
    let method = DenoiseMethod::from_adjustments(adjustments);
    let key = entry_key(&source, method.tag(&source));
    let Some(job) = CACHE.job(key, &loaded_image.image, source.clone()) else {
        return;
    };
    let denoiser = load_denoiser(app_handle.clone(), method, source.clone());
    CACHE.spawn(
        app_handle,
        loaded_image,
        job,
        true,
        denoiser,
        move |denoiser, base, progress| run_denoiser(base, &denoiser, &source, progress),
    );
}

pub fn has_cached_entry(path: &str, method: DenoiseMethod) -> bool {
    let source = source_string(path);
    CACHE.has_entry(&entry_key(&source, method.tag(&source)), &source)
}

pub fn is_generating(path: &str) -> bool {
    let source = source_string(path);
    DenoiseMethod::ALL
        .iter()
        .any(|&method| CACHE.is_pending(&entry_key(&source, method.tag(&source))))
}

pub fn generate_for_base(
    app_handle: &tauri::AppHandle,
    path: &str,
    base: &DynamicImage,
    method: DenoiseMethod,
) -> Result<bool, String> {
    let source = source_string(path);
    let key = entry_key(&source, method.tag(&source));
    CACHE.generate_blocking(
        app_handle,
        path,
        base,
        key,
        load_denoiser(app_handle.clone(), method, source.clone()),
        |denoiser, base, progress| run_denoiser(base, &denoiser, &source, progress),
    )
}

#[tauri::command]
pub fn clear_ai_denoise_cache() -> Result<(), String> {
    CACHE.clear()
}

struct BilinearTap {
    i00: usize,
    i10: usize,
    i01: usize,
    i11: usize,
    wx: f32,
    wy: f32,
}

impl BilinearTap {
    #[inline(always)]
    fn new(u: f32, v: f32, w: usize, h: usize) -> Self {
        let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        Self {
            i00: y0 * w + x0,
            i10: y0 * w + x1,
            i01: y1 * w + x0,
            i11: y1 * w + x1,
            wx: fx - x0 as f32,
            wy: fy - y0 as f32,
        }
    }

    #[inline(always)]
    fn sample(&self, buf: &[f32]) -> f32 {
        let top = buf[self.i00] + (buf[self.i10] - buf[self.i00]) * self.wx;
        let bot = buf[self.i01] + (buf[self.i11] - buf[self.i01]) * self.wx;
        top + (bot - top) * self.wy
    }
}

fn box_filter(buf: &mut [f32], w: usize, h: usize, ch: usize, before: usize, after: usize) {
    if before + after == 0 || w < 2 || h < 2 {
        return;
    }
    let (rb, ra) = (before as isize, after as isize);
    let inv = 1.0 / (before + after + 1) as f32;
    let wi = w as isize;
    let hi = h as isize;
    let stride = w * ch;

    buf.par_chunks_exact_mut(stride).for_each(|row| {
        let src = row.to_vec();
        let mut sums = vec![0.0f32; ch];
        for i in -rb..=ra {
            let ix = i.clamp(0, wi - 1) as usize;
            for (c, s) in sums.iter_mut().enumerate() {
                *s += src[ix * ch + c];
            }
        }
        for x in 0..w {
            for (c, s) in sums.iter().enumerate() {
                row[x * ch + c] = *s * inv;
            }
            let add = ((x as isize + ra + 1).clamp(0, wi - 1)) as usize;
            let sub = ((x as isize - rb).clamp(0, wi - 1)) as usize;
            for (c, s) in sums.iter_mut().enumerate() {
                *s += src[add * ch + c] - src[sub * ch + c];
            }
        }
    });

    let src = buf.to_vec();
    let threads = rayon::current_num_threads().max(1);
    let block_rows = h.div_ceil(threads).max(1);

    buf.par_chunks_mut(block_rows * stride)
        .enumerate()
        .for_each(|(bi, block)| {
            let y_start = bi * block_rows;
            let rows_here = block.len() / stride;
            let mut sums = vec![0.0f32; stride];

            for i in -rb..=ra {
                let iy = (y_start as isize + i).clamp(0, hi - 1) as usize * stride;
                for (j, s) in sums.iter_mut().enumerate() {
                    *s += src[iy + j];
                }
            }

            for yy in 0..rows_here {
                let y = y_start + yy;
                let base = yy * stride;
                for (j, s) in sums.iter().enumerate() {
                    block[base + j] = *s * inv;
                }
                let add = ((y as isize + ra + 1).clamp(0, hi - 1)) as usize * stride;
                let sub = ((y as isize - rb).clamp(0, hi - 1)) as usize * stride;
                for (j, s) in sums.iter_mut().enumerate() {
                    *s += src[add + j] - src[sub + j];
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn photos_on_ai_follow_the_default_and_others_keep_their_model() {
        let photo = |method: &str| json!({ "aiDenoiseMethod": method });

        set_default_method(Some("nind"));
        assert!(DenoiseMethod::from_adjustments(&photo("ai")) == DenoiseMethod::Nind);
        assert!(DenoiseMethod::from_adjustments(&json!({})) == DenoiseMethod::Nind);
        assert!(DenoiseMethod::from_adjustments(&photo("raw9")) == DenoiseMethod::Raw9);
        assert!(DenoiseMethod::from_adjustments(&photo("bm3d")) == DenoiseMethod::Bm3d);

        set_default_method(None);
        assert!(DenoiseMethod::from_adjustments(&photo("ai")) == DenoiseMethod::Auto);
    }

    #[test]
    fn each_file_gets_a_model_it_can_take() {
        for method in [
            DenoiseMethod::Auto,
            DenoiseMethod::RawNind,
            DenoiseMethod::RawNindBayer,
            DenoiseMethod::Nind,
            DenoiseMethod::Raw9,
        ] {
            assert!(method.for_source("photo.jpg") == DenoiseMethod::Nind);
        }
        assert!(DenoiseMethod::Bm3d.for_source("photo.jpg") == DenoiseMethod::Bm3d);

        assert!(DenoiseMethod::Auto.for_source("photo.nef") == DenoiseMethod::RawNind);
        assert!(DenoiseMethod::Nind.for_source("photo.nef") == DenoiseMethod::Nind);
        assert!(DenoiseMethod::RawNindBayer.for_source("photo.nef") == DenoiseMethod::RawNindBayer);
        assert!(DenoiseMethod::Raw9.for_source("photo.nef") == DenoiseMethod::Raw9);
    }

    #[test]
    fn existing_denoised_files_keep_their_cache_entries() {
        assert_eq!(DenoiseMethod::Auto.tag("photo.nef"), RAWNIND_MODEL_TAG);
        assert_eq!(DenoiseMethod::Auto.tag("photo.jpg"), MODEL_TAG);
        assert_eq!(DenoiseMethod::Bm3d.tag("photo.nef"), BM3D_TAG);
    }
}
