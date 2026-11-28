//! AI 2x upscaling of exports with RealPLKSR.

use crate::export::geometry::ai_upscale_applies;
use crate::export::settings::ExportSettings;
use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, imageops};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::Emitter;

/// The model and context an export needs to run AI super-resolution.
pub(crate) struct ExportUpscaler<'a> {
    pub session: &'a Mutex<ort::session::Session>,
    pub app_handle: &'a tauri::AppHandle,
    pub cancellation_token: &'a AtomicBool,
}

/// The alpha channel of an image that has any transparency, as floats in [0, 1].
fn non_opaque_alpha(image: &DynamicImage) -> Option<ImageBuffer<Luma<f32>, Vec<f32>>> {
    let opaque = match image {
        DynamicImage::ImageRgba8(img) => img.pixels().all(|p| p[3] == u8::MAX),
        DynamicImage::ImageRgba16(img) => img.pixels().all(|p| p[3] == u16::MAX),
        DynamicImage::ImageRgba32F(img) => img.pixels().all(|p| p[3] >= 1.0),
        _ => true,
    };
    if opaque {
        return None;
    }
    let rgba = image.to_rgba32f();
    Some(ImageBuffer::from_fn(rgba.width(), rgba.height(), |x, y| {
        Luma([rgba.get_pixel(x, y)[3]])
    }))
}

/// 2x AI super-resolution of a rendered export, done before resize, border and watermark so
/// those work on the upscaled photo. Keeps the render's colour type; transparency is upsampled
/// with plain bicubic. An HDR rendition for a gain map is brought to the same size (see
/// `upscale_hdr_like`).
pub(crate) fn apply_ai_upscale(
    image: DynamicImage,
    hdr: Option<DynamicImage>,
    export_settings: &ExportSettings,
    upscaler: Option<&ExportUpscaler>,
) -> Result<(DynamicImage, Option<DynamicImage>), String> {
    let (Some(options), Some(upscaler)) = (&export_settings.ai_upscale, upscaler) else {
        return Ok((image, hdr));
    };
    let (w, h) = image.dimensions();
    if !ai_upscale_applies(w, h, export_settings) {
        log::warn!(
            "Skipping AI upscale: a 2x render of {}x{} is too large",
            w,
            h
        );
        return Ok((image, hdr));
    }

    let alpha = non_opaque_alpha(&image);
    let upscaled = crate::ai::tiling::run_realplksr_upscale(
        &image.to_rgb32f(),
        options.strength,
        upscaler.session,
        |done| {
            let _ = upscaler.app_handle.emit("export-upscale-progress", done);
            !upscaler.cancellation_token.load(Ordering::SeqCst)
        },
    )
    .map_err(|e| e.to_string())?;

    let hdr = hdr.map(|hdr| upscale_hdr_like(&image, &upscaled, &hdr));
    let upscaled = DynamicImage::ImageRgb32F(upscaled);
    let mut out = match image {
        DynamicImage::ImageRgba8(_) => DynamicImage::ImageRgba8(upscaled.to_rgba8()),
        DynamicImage::ImageRgba16(_) => DynamicImage::ImageRgba16(upscaled.to_rgba16()),
        DynamicImage::ImageRgb8(_) => DynamicImage::ImageRgb8(upscaled.to_rgb8()),
        DynamicImage::ImageRgb16(_) => DynamicImage::ImageRgb16(upscaled.to_rgb16()),
        DynamicImage::ImageRgba32F(_) => DynamicImage::ImageRgba32F(upscaled.to_rgba32f()),
        _ => upscaled,
    };

    if let Some(alpha) = alpha {
        let alpha = imageops::resize(&alpha, w * 2, h * 2, imageops::FilterType::CatmullRom);
        let a = alpha.pixels().map(|p| p[0].clamp(0.0, 1.0));
        match &mut out {
            DynamicImage::ImageRgba8(img) => img
                .pixels_mut()
                .zip(a)
                .for_each(|(p, a)| p[3] = (a * 255.0).round() as u8),
            DynamicImage::ImageRgba16(img) => img
                .pixels_mut()
                .zip(a)
                .for_each(|(p, a)| p[3] = (a * 65535.0).round() as u16),
            DynamicImage::ImageRgba32F(img) => img.pixels_mut().zip(a).for_each(|(p, a)| p[3] = a),
            _ => {}
        }
    }
    Ok((out, hdr))
}

/// The HDR rendition at the AI upscale's size: the upscaled SDR plus the smoothly upsampled
/// difference between the two renditions. Where the HDR adds nothing it matches the SDR exactly,
/// so the gain map stays as smooth as it is without upscaling and the HDR keeps the AI detail.
fn upscale_hdr_like(
    sdr: &DynamicImage,
    sdr_upscaled: &image::Rgb32FImage,
    hdr: &DynamicImage,
) -> DynamicImage {
    let (w, h) = sdr.dimensions();
    if hdr.dimensions() != (w, h) {
        return hdr.resize_exact(w * 2, h * 2, imageops::FilterType::CatmullRom);
    }
    let sdr = sdr.to_rgb32f();
    let mut difference = hdr.to_rgb32f();
    difference
        .as_mut()
        .iter_mut()
        .zip(sdr.as_raw())
        .for_each(|(d, s)| *d -= s);
    let mut upscaled = imageops::resize(
        &difference,
        sdr_upscaled.width(),
        sdr_upscaled.height(),
        imageops::FilterType::CatmullRom,
    );
    upscaled
        .as_mut()
        .iter_mut()
        .zip(sdr_upscaled.as_raw())
        .for_each(|(d, s)| *d = (*d + s).max(0.0));
    match hdr {
        DynamicImage::ImageRgba32F(_) => {
            DynamicImage::ImageRgba32F(DynamicImage::ImageRgb32F(upscaled).to_rgba32f())
        }
        _ => DynamicImage::ImageRgb32F(upscaled),
    }
}
