use std::sync::Mutex;

use anyhow::Result;
use image::imageops::{self, FilterType};
use image::{DynamicImage, GenericImageView, GrayImage, Luma, RgbaImage};
use ndarray::{Array, Array4, ArrayViewD, IxDyn, s};
use ort::session::Session;
use ort::value::{Tensor, TensorRef};
use serde::{Deserialize, Serialize};

use crate::ai::guided_filter::box_filter_opt;
use crate::ai::guided_filter::{edt_2d, fast_color_guided_filter, fast_guided_filter};
use crate::ai::models::{Esam3Prompt, NormalModel, gpu_inference};
use rayon::prelude::*;

const SAM_INPUT_SIZE: u32 = 1024;

const BIREFNET_INPUT_SIZE: u32 = 1024;

const ZOOM_MARGIN: f32 = 0.15;
const ZOOM_MAX_FRACTION: f32 = 0.6;
const ZOOM_MIN_SIDE: f32 = 1024.0;
const ZOOM_FEATHER: f32 = 0.1;

const ESAM3_INPUT_SIZE: u32 = 1008;
const ESAM3_INPUT_PADDING: u32 = 30;
const ESAM3_EXEMPLAR_SLOTS: usize = 8;
pub const ESAM3_TEXT_SCORE_THRESHOLD: f32 = 0.3;
pub const ESAM3_FACE_SCORE_THRESHOLD: f32 = 0.3;
const ESAM3_MASK_LOW: f32 = 0.3;
const ESAM3_MASK_HIGH: f32 = 0.7;
const ESAM3_REFINE_SIZE: u32 = 1024;
const ESAM3_REFINE_RADIUS: usize = 16;
pub const ESAM3_TEXT_REFINE_EPS: f32 = 0.01;
const ESAM3_ZOOM_MIN_IOU: f32 = 0.3;

const SAM_MASK_SIZE: usize = 256;

const SKY_INPUT_SIZE: u32 = 512;

const SKY_NUM_CLASSES: usize = 4;

const SKY_CLASS: usize = 1;

const DEPTH_INPUT_WIDTH: u32 = 756;

const DEPTH_INPUT_HEIGHT: u32 = 504;

/// Sky head scores at or above this are sky, as in Depth Anything 3's own pipeline.
const DEPTH_SKY_THRESHOLD: f32 = 0.3;

const NORMAL_MAX_SIZE: u32 = 768;
const NORMAL_NUM_TOKENS: i64 = 2500;

pub struct Esam3Features {
    pub path_hash: String,
    pub fpn: [Array<f32, IxDyn>; 3],
    pub pos: Array<f32, IxDyn>,
}

#[derive(Clone)]
pub struct ImageEmbeddings {
    pub path_hash: String,
    pub image_embed: Array<f32, IxDyn>,
    pub high_res_feats_0: Array<f32, IxDyn>,
    pub high_res_feats_1: Array<f32, IxDyn>,
    pub original_size: (u32, u32),
}

#[derive(Clone)]
pub struct CachedDepthMap {
    pub path_hash: String,
    pub depth_image: GrayImage,
    pub original_size: (u32, u32),
}

pub fn generate_image_embeddings(
    image: &DynamicImage,
    encoder: &Mutex<Session>,
) -> Result<ImageEmbeddings> {
    let (orig_width, orig_height) = image.dimensions();
    let input = Tensor::from_array(imagenet_square_tensor(image, SAM_INPUT_SIZE).into_dyn())?;

    let mut session = encoder.lock().unwrap();
    let outputs = session.run(ort::inputs![input])?;
    let extract = |name: &str| -> Result<Array<f32, IxDyn>> {
        Ok(outputs[name].try_extract_array::<f32>()?.to_owned())
    };

    Ok(ImageEmbeddings {
        path_hash: String::new(),
        image_embed: extract("image_embed")?,
        high_res_feats_0: extract("high_res_feats_0")?,
        high_res_feats_1: extract("high_res_feats_1")?,
        original_size: (orig_width, orig_height),
    })
}

/// Picks one of SAM 2's four candidate masks the way `SAM2ImagePredictor` does. A lone click is
/// ambiguous, so it takes the multimask output with the best predicted IoU. Any other prompt
/// takes the single-mask output, unless that one is unstable around the threshold.
fn select_sam2_mask<'a>(masks: &'a [f32], iou: &[f32], single_click: bool) -> &'a [f32] {
    let area = SAM_MASK_SIZE * SAM_MASK_SIZE;
    let mask = |i: usize| &masks[i * area..(i + 1) * area];
    let best_multimask = (1..4)
        .max_by(|&a, &b| iou[a].total_cmp(&iou[b]))
        .unwrap_or(1);
    if single_click {
        return mask(best_multimask);
    }

    let (inner, outer) = mask(0).iter().fold((0usize, 0usize), |(i, o), &v| {
        (i + (v > 0.05) as usize, o + (v > -0.05) as usize)
    });
    let stability = if outer > 0 {
        inner as f32 / outer as f32
    } else {
        1.0
    };
    if stability >= 0.98 {
        mask(0)
    } else {
        mask(best_multimask)
    }
}

pub fn run_sam_decoder(
    decoder: &Mutex<Session>,
    embeddings: &ImageEmbeddings,
    start_point: (f64, f64),
    end_point: (f64, f64),
    original_image: Option<&DynamicImage>,
) -> Result<GrayImage> {
    let (orig_width, orig_height) = embeddings.original_size;
    // SAM 2 sees the photo stretched to a square, so x and y scale independently.
    let scale_x = SAM_INPUT_SIZE as f64 / orig_width as f64;
    let scale_y = SAM_INPUT_SIZE as f64 / orig_height as f64;
    let n = SAM_MASK_SIZE;
    let area = n * n;
    // Centre of a low-res mask cell, in input pixels (the decoder adds the half pixel itself).
    let cell_to_input = |c: usize| (c as f32 + 0.5) * (SAM_INPUT_SIZE as f32 / n as f32) - 0.5;

    let iters = 2;

    let is_point =
        (start_point.0 - end_point.0).abs() < 1e-6 && (start_point.1 - end_point.1).abs() < 1e-6;
    let mut point_coords = Vec::new();
    let mut point_labels = Vec::new();

    if is_point {
        point_coords.push((
            (start_point.0 * scale_x) as f32,
            (start_point.1 * scale_y) as f32,
        ));
        point_labels.push(1.0f32);
    } else {
        let x1 = (start_point.0.min(end_point.0) * scale_x) as f32;
        let y1 = (start_point.1.min(end_point.1) * scale_y) as f32;
        let x2 = (start_point.0.max(end_point.0) * scale_x) as f32;
        let y2 = (start_point.1.max(end_point.1) * scale_y) as f32;
        point_coords.push((x1, y1));
        point_coords.push((x2, y2));
        point_labels.push(2.0f32);
        point_labels.push(3.0f32);
    }

    let mut mask_input = vec![0.0f32; area];
    let mut has_mask_input = 0.0f32;
    let mut logits = Vec::new();

    for i in 0..iters {
        let coords_flat: Vec<f32> = point_coords.iter().flat_map(|&(x, y)| [x, y]).collect();
        let t_point_coords = Tensor::from_array(Array::from_shape_vec(
            (1, point_coords.len(), 2),
            coords_flat,
        )?)?;
        let t_point_labels = Tensor::from_array(Array::from_shape_vec(
            (1, point_labels.len()),
            point_labels.clone(),
        )?)?;
        let t_mask_input =
            Tensor::from_array(Array::from_shape_vec((1, 1, n, n), mask_input.clone())?)?;
        let t_has_mask = Tensor::from_array(Array::from_elem(1, has_mask_input))?;

        let (masks, iou): (Vec<f32>, Vec<f32>) = {
            let mut session = decoder.lock().unwrap();
            let outputs = session.run(ort::inputs![
                Tensor::from_array(embeddings.image_embed.clone())?,
                Tensor::from_array(embeddings.high_res_feats_0.clone())?,
                Tensor::from_array(embeddings.high_res_feats_1.clone())?,
                t_point_coords,
                t_point_labels,
                t_mask_input,
                t_has_mask
            ])?;
            (
                outputs["masks"]
                    .try_extract_array::<f32>()?
                    .iter()
                    .copied()
                    .collect(),
                outputs["iou_predictions"]
                    .try_extract_array::<f32>()?
                    .iter()
                    .copied()
                    .collect(),
            )
        };
        if masks.len() != 4 * area || iou.len() != 4 {
            return Err(anyhow::anyhow!("Unexpected SAM decoder output size"));
        }

        let selected = select_sam2_mask(&masks, &iou, is_point && i == 0);

        if i == iters - 1 {
            logits = selected.to_vec();
            break;
        }

        // Second pass: re-prompt with the first mask's most interior point, the most distant
        // background point inside its bounding box, the box itself, and the mask as a prior.
        let binary_mask: Vec<bool> = selected.iter().map(|&v| v > 0.0).collect();
        let mut mask_area = 0.0;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (n, n, 0, 0);
        for (idx, _) in binary_mask
            .iter()
            .enumerate()
            .filter(|(_, inside)| **inside)
        {
            let (x, y) = (idx % n, idx / n);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            mask_area += 1.0;
        }

        if mask_area == 0.0 {
            logits = selected.to_vec();
            break;
        }

        let dt_in = edt_2d(&binary_mask, n, n);
        let (pos_idx, max_in) =
            dt_in
                .iter()
                .copied()
                .enumerate()
                .fold(
                    (0, 0.0f32),
                    |best, (idx, v)| if v > best.1 { (idx, v) } else { best },
                );

        let rev_mask: Vec<bool> = binary_mask.iter().map(|&inside| !inside).collect();
        let dt_out = edt_2d(&rev_mask, n, n);
        let neg_idx = dt_out
            .iter()
            .copied()
            .enumerate()
            .filter(|(idx, _)| {
                let (x, y) = (idx % n, idx / n);
                (min_x..=max_x).contains(&x) && (min_y..=max_y).contains(&y)
            })
            .fold(
                (0, 0.0f32),
                |best, (idx, v)| if v > best.1 { (idx, v) } else { best },
            )
            .0;

        point_coords = vec![
            (cell_to_input(pos_idx % n), cell_to_input(pos_idx / n)),
            (cell_to_input(neg_idx % n), cell_to_input(neg_idx / n)),
            (cell_to_input(min_x), cell_to_input(min_y)),
            (cell_to_input(max_x), cell_to_input(max_y)),
        ];
        point_labels = vec![1.0, 0.0, 2.0, 3.0];

        let variance = (mask_area / 4.0_f32).max(1.0_f32);
        for idx in 0..area {
            mask_input[idx] = if binary_mask[idx] {
                let diff = dt_in[idx] - max_in;
                let weight = (-(diff * diff) / variance).exp();
                15.0 * if weight > 0.0 { weight } else { 1.0 }
            } else {
                -15.0
            };
        }
        has_mask_input = 1.0;
    }

    let (out_width, out_height) =
        original_image.map_or(embeddings.original_size, |img| img.dimensions());
    let binary_mask = upscale_grid(&logits, n, n, out_width, out_height, |v| {
        if v > 0.0 { 255 } else { 0 }
    });

    if let Some(img) = original_image {
        let guide_hr = img.to_luma8();

        let long_edge = out_width.max(out_height) as f32;
        let radius = (long_edge * 0.0075).clamp(8.0, 24.0);

        let feathered_coarse_mask = image::imageops::blur(&binary_mask, radius / 3.0);

        let mut refined_mask =
            fast_guided_filter(&guide_hr, &feathered_coarse_mask, radius as usize, 0.01);

        for p in refined_mask.pixels_mut() {
            let v = p[0] as f32 / 255.0;
            p[0] = (((v - 0.03) / 0.94).clamp(0.0, 1.0) * 255.0).round() as u8;
        }

        Ok(refined_mask)
    } else {
        Ok(image::imageops::blur(&binary_mask, 2.0))
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub fn run_esam3_image_encoder(
    image: &DynamicImage,
    encoder_session: &Mutex<Session>,
) -> Result<Esam3Features> {
    let size = ESAM3_INPUT_SIZE as usize;
    let padding = ESAM3_INPUT_PADDING as i64;
    let inner = ESAM3_INPUT_SIZE - 2 * ESAM3_INPUT_PADDING;
    let resized_rgb = image
        .resize_exact(inner, inner, FilterType::Triangle)
        .into_rgb8();

    let reflect = |i: usize| -> u32 {
        let (i, n) = (i as i64 - padding, inner as i64);
        let i = if i < 0 { -i } else { i };
        (if i >= n { 2 * n - 2 - i } else { i }) as u32
    };
    let mut input_tensor = Array4::<f32>::zeros((1, 3, size, size));
    for y in 0..size {
        let src_y = reflect(y);
        for x in 0..size {
            let pixel = resized_rgb.get_pixel(reflect(x), src_y);
            for c in 0..3 {
                input_tensor[[0, c, y, x]] = pixel[c] as f32 / 127.5 - 1.0;
            }
        }
    }

    let mut session = encoder_session.lock().unwrap();
    let outputs =
        gpu_inference(session.run(ort::inputs!["image" => Tensor::from_array(input_tensor)?]))?;
    let extract = |name: &str| -> Result<Array<f32, IxDyn>> {
        Ok(outputs[name].try_extract_array::<f32>()?.to_owned())
    };

    Ok(Esam3Features {
        path_hash: String::new(),
        fpn: [extract("fpn_0")?, extract("fpn_1")?, extract("fpn_2")?],
        pos: extract("pos_2")?,
    })
}

fn run_esam3_queries<T>(
    decoder_session: &Mutex<Session>,
    features: &Esam3Features,
    prompt: &Esam3Prompt,
    read: impl FnOnce(Vec<f32>, ArrayViewD<f32>, ArrayViewD<f32>) -> T,
) -> Result<T> {
    let exemplar_boxes = Array::<f32, _>::zeros((ESAM3_EXEMPLAR_SLOTS, 1, 4));
    let exemplar_labels = Array::<i64, _>::zeros((ESAM3_EXEMPLAR_SLOTS, 1));
    let exemplar_mask = Array::<f32, _>::ones((1, ESAM3_EXEMPLAR_SLOTS));

    let mut session = decoder_session.lock().unwrap();
    let outputs = gpu_inference(session.run(ort::inputs![
        "fpn_0" => TensorRef::from_array_view(&features.fpn[0])?,
        "fpn_1" => TensorRef::from_array_view(&features.fpn[1])?,
        "fpn_2" => TensorRef::from_array_view(&features.fpn[2])?,
        "pos_2" => TensorRef::from_array_view(&features.pos)?,
        "language_features" => TensorRef::from_array_view(&prompt.features)?,
        "language_padding" => TensorRef::from_array_view(&prompt.padding)?,
        "exemplar_boxes" => Tensor::from_array(exemplar_boxes)?,
        "exemplar_labels" => Tensor::from_array(exemplar_labels)?,
        "exemplar_mask" => Tensor::from_array(exemplar_mask)?,
    ]))?;

    let presence = outputs["presence_logit"]
        .try_extract_array::<f32>()?
        .iter()
        .next()
        .map_or(0.0, |&v| sigmoid(v));
    let scores = outputs["pred_logits"]
        .try_extract_array::<f32>()?
        .iter()
        .map(|&logit| sigmoid(logit) * presence)
        .collect();
    Ok(read(
        scores,
        outputs["pred_boxes"].try_extract_array::<f32>()?,
        outputs["pred_masks"].try_extract_array::<f32>()?,
    ))
}

pub fn run_esam3_boxes(
    decoder_session: &Mutex<Session>,
    features: &Esam3Features,
    prompt: &Esam3Prompt,
    score_threshold: f32,
) -> Result<Vec<(f32, [f32; 4])>> {
    let mut detections =
        run_esam3_queries(decoder_session, features, prompt, |scores, boxes, _| {
            scores
                .iter()
                .enumerate()
                .filter(|&(_, &score)| score > score_threshold)
                .map(|(query, &score)| {
                    let size = ESAM3_INPUT_SIZE as f32;
                    let padding = ESAM3_INPUT_PADDING as f32;
                    let inner = size - 2.0 * padding;
                    let [cx, cy, w, h]: [f32; 4] = std::array::from_fn(|i| {
                        let v = boxes[[0, query, i]] * size;
                        if i < 2 {
                            (v - padding) / inner
                        } else {
                            v / inner
                        }
                    });
                    (
                        score,
                        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
                    )
                })
                .collect::<Vec<_>>()
        })?;
    detections.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(detections)
}

pub fn run_esam3_decoder(
    decoder_session: &Mutex<Session>,
    features: &Esam3Features,
    prompt: &Esam3Prompt,
    image: &DynamicImage,
    score_threshold: f32,
    refine_eps: f32,
) -> Result<Option<GrayImage>> {
    let (coarse_mask, mask_w, mask_h) =
        run_esam3_queries(decoder_session, features, prompt, |scores, _, masks| {
            let (mask_h, mask_w) = (masks.shape()[2], masks.shape()[3]);
            let mut coarse_mask: Option<Vec<f32>> = None;
            for (query, &score) in scores.iter().enumerate() {
                if score <= score_threshold {
                    continue;
                }
                let combined = coarse_mask.get_or_insert_with(|| vec![0.0; mask_h * mask_w]);
                let query_mask = masks.slice(s![0, query, .., ..]);
                for (out, &value) in combined.iter_mut().zip(query_mask.iter()) {
                    *out = out.max(sigmoid(value));
                }
            }
            (coarse_mask, mask_w, mask_h)
        })?;

    let Some(coarse_mask) = coarse_mask else {
        return Ok(None);
    };

    let coarse_mask = GrayImage::from_raw(
        mask_w as u32,
        mask_h as u32,
        coarse_mask
            .iter()
            .map(|&v| {
                let v = ((v - ESAM3_MASK_LOW) / (ESAM3_MASK_HIGH - ESAM3_MASK_LOW)).clamp(0.0, 1.0);
                (v * 255.0).round() as u8
            })
            .collect(),
    )
    .ok_or_else(|| anyhow::anyhow!("Failed to create mask from EfficientSAM3 output"))?;

    let input_mask = imageops::resize(
        &coarse_mask,
        ESAM3_INPUT_SIZE,
        ESAM3_INPUT_SIZE,
        FilterType::Triangle,
    );
    let inner = ESAM3_INPUT_SIZE - 2 * ESAM3_INPUT_PADDING;
    let image_mask = imageops::crop_imm(
        &input_mask,
        ESAM3_INPUT_PADDING,
        ESAM3_INPUT_PADDING,
        inner,
        inner,
    )
    .to_image();

    let (orig_width, orig_height) = image.dimensions();
    let scale = (ESAM3_REFINE_SIZE as f32 / orig_width.max(orig_height) as f32).min(1.0);
    let refine_w = ((orig_width as f32 * scale).round() as u32).max(1);
    let refine_h = ((orig_height as f32 * scale).round() as u32).max(1);
    let refine_mask = imageops::resize(&image_mask, refine_w, refine_h, FilterType::Triangle);

    Ok(Some(fast_color_guided_filter(
        &image.to_rgb8(),
        &refine_mask,
        ESAM3_REFINE_RADIUS,
        refine_eps,
    )))
}

pub fn run_esam3_zoomed_decoder(
    encoder_session: &Mutex<Session>,
    decoder_session: &Mutex<Session>,
    features: &Esam3Features,
    prompt: &Esam3Prompt,
    image: &DynamicImage,
    score_threshold: f32,
    refine_eps: f32,
) -> Result<Option<GrayImage>> {
    let Some(mut mask) = run_esam3_decoder(
        decoder_session,
        features,
        prompt,
        image,
        score_threshold,
        refine_eps,
    )?
    else {
        return Ok(None);
    };

    let (width, height) = image.dimensions();
    let grid_size = ZOOM_MIN_SIDE as u32;
    let grid = imageops::resize(&mask, grid_size, grid_size, FilterType::Triangle);
    if let Some((x, y, crop_width, crop_height)) = zoom_region(&grid, width, height) {
        let crop = image.crop_imm(x, y, crop_width, crop_height);
        let crop_features = run_esam3_image_encoder(&crop, encoder_session)?;
        if let Some(detail) = run_esam3_decoder(
            decoder_session,
            &crop_features,
            prompt,
            &crop,
            score_threshold,
            refine_eps,
        )? && mask_iou(&mask, &detail, x, y) >= ESAM3_ZOOM_MIN_IOU
        {
            blend_feathered(&mut mask, &detail, x, y);
        }
    }

    Ok(Some(mask))
}

fn mask_iou(mask: &GrayImage, detail: &GrayImage, x0: u32, y0: u32) -> f32 {
    let (mut intersection, mut union) = (0u64, 0u64);
    for (u, v, refined) in detail.enumerate_pixels() {
        let base = mask.get_pixel(x0 + u, y0 + v)[0] >= 128;
        let refined = refined[0] >= 128;
        intersection += (base && refined) as u64;
        union += (base || refined) as u64;
    }
    if union == 0 {
        0.0
    } else {
        intersection as f32 / union as f32
    }
}

fn blend_feathered(mask: &mut GrayImage, detail: &GrayImage, x0: u32, y0: u32) {
    let (width, height) = mask.dimensions();
    let (crop_width, crop_height) = detail.dimensions();
    let feather = (crop_width.min(crop_height) as f32 * ZOOM_FEATHER).max(1.0);
    let ramp = |start: u32, length: u32, extent: u32| -> Vec<f32> {
        (0..length)
            .map(|i| {
                let head = if start == 0 { f32::MAX } else { i as f32 + 0.5 };
                let tail = if start + length == extent {
                    f32::MAX
                } else {
                    (length - i) as f32 - 0.5
                };
                (head.min(tail) / feather).min(1.0)
            })
            .collect()
    };
    let weights_x = ramp(x0, crop_width, width);
    let weights_y = ramp(y0, crop_height, height);

    for (v, weight_y) in weights_y.iter().enumerate() {
        for (u, weight_x) in weights_x.iter().enumerate() {
            let weight = weight_x.min(*weight_y);
            let base = mask.get_pixel(x0 + u as u32, y0 + v as u32)[0] as f32;
            let refined = detail.get_pixel(u as u32, v as u32)[0] as f32;
            mask.put_pixel(
                x0 + u as u32,
                y0 + v as u32,
                Luma([(base + (refined - base) * weight).round() as u8]),
            );
        }
    }
}

fn zoom_region(coarse: &GrayImage, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, pixel) in coarse.enumerate_pixels() {
        if pixel[0] >= 128 {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x + 1);
            max_y = max_y.max(y + 1);
        }
    }
    if min_x == u32::MAX {
        return None;
    }

    let scale_x = width as f32 / coarse.width() as f32;
    let scale_y = height as f32 / coarse.height() as f32;
    let long_side = width.max(height) as f32;
    let subject_side = ((max_x - min_x) as f32 * scale_x).max((max_y - min_y) as f32 * scale_y);
    let side = (subject_side * (1.0 + 2.0 * ZOOM_MARGIN))
        .max(ZOOM_MIN_SIDE)
        .min(long_side);
    if side > ZOOM_MAX_FRACTION * long_side {
        return None;
    }

    let place = |min: u32, max: u32, scale: f32, extent: u32| {
        let center = (min + max) as f32 * 0.5 * scale;
        let length = side.min(extent as f32);
        let start = (center - length * 0.5).clamp(0.0, extent as f32 - length);
        (start as u32, (length as u32).min(extent - start as u32))
    };
    let (x, crop_width) = place(min_x, max_x, scale_x, width);
    let (y, crop_height) = place(min_y, max_y, scale_y, height);
    Some((x, y, crop_width, crop_height))
}

/// Sky mask from SkyWater-Seg. The model sees the whole frame stretched to its square input, and
/// a 2x2 grid of overlapping tiles from a copy about 1.6x that size, which recovers small patches
/// of sky (under arms, between branches) the whole-frame pass misses. The averaged probabilities
/// are then fitted to the photo's edges with two colour guided filters: a coarse one that turns
/// the model's blurry boundary into a clean edge, and a finer one whose coefficients are applied
/// to the full-resolution image to recover detail like antennas and spikes.
pub fn run_sky_seg_model(image: &DynamicImage, sky_session: &Mutex<Session>) -> Result<GrayImage> {
    let (width, height) = image.dimensions();
    let rgb = image.to_rgb8();
    let size = SKY_INPUT_SIZE as usize;

    let global = sky_probabilities(
        sky_session,
        imagenet_tensor(&imageops::thumbnail(&rgb, SKY_INPUT_SIZE, SKY_INPUT_SIZE)),
    )?;

    let scale = 1.6 * SKY_INPUT_SIZE as f32 / width.max(height) as f32;
    let tiled_w = ((width as f32 * scale).round() as u32).max(SKY_INPUT_SIZE);
    let tiled_h = ((height as f32 * scale).round() as u32).max(SKY_INPUT_SIZE);
    let tiled_image = imageops::thumbnail(&rgb, tiled_w, tiled_h);
    let (tw, th) = (tiled_w as usize, tiled_h as usize);
    let mut tiled = vec![0.0f32; tw * th];
    let mut counts = vec![0u8; tw * th];
    let starts = |len: usize| {
        if len > size {
            vec![0, len - size]
        } else {
            vec![0]
        }
    };
    for &y0 in &starts(th) {
        for &x0 in &starts(tw) {
            let tile = imageops::crop_imm(
                &tiled_image,
                x0 as u32,
                y0 as u32,
                SKY_INPUT_SIZE,
                SKY_INPUT_SIZE,
            )
            .to_image();
            let probabilities = sky_probabilities(sky_session, imagenet_tensor(&tile))?;
            for (y, row) in probabilities.chunks_exact(size).enumerate() {
                let offset = (y0 + y) * tw + x0;
                for (x, &v) in row.iter().enumerate() {
                    tiled[offset + x] += v;
                    counts[offset + x] += 1;
                }
            }
        }
    }
    for (v, &n) in tiled.iter_mut().zip(&counts) {
        *v /= n.max(1) as f32;
    }

    // Coarse pass at ~768px: average the two predictions and stretch them so faint detections
    // (below 0.1) drop out and confident ones (above 0.6) count as full sky.
    let (w1, h1) = fit_long_edge(width, height, 768);
    let global_1 = resample_grid(&global, size, size, w1, h1);
    let tiled_1 = resample_grid(&tiled, tw, th, w1, h1);
    let fused: Vec<f32> = global_1
        .iter()
        .zip(&tiled_1)
        .map(|(&g, &t)| ((0.5 * (g + t) - 0.1) / 0.5).clamp(0.0, 1.0))
        .collect();
    let guide_1 = rgb_planes(&imageops::thumbnail(&rgb, w1 as u32, h1 as u32));
    let (a, b) = guided_filter_rgb(&guide_1, &fused, w1, h1, 6, 1e-3);
    let coarse: Vec<f32> = (0..w1 * h1)
        .into_par_iter()
        .map(|i| {
            let q =
                a[0][i] * guide_1[0][i] + a[1][i] * guide_1[1][i] + a[2][i] * guide_1[2][i] + b[i];
            let t = ((q - 0.2) / 0.6).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .collect();

    // Fine pass at ~1536px, with its linear model applied to the full-resolution pixels.
    let (w2, h2) = fit_long_edge(width, height, 1536);
    let guide_2 = rgb_planes(&imageops::thumbnail(&rgb, w2 as u32, h2 as u32));
    let coarse_2 = resample_grid(&coarse, w1, h1, w2, h2);
    let (a, b) = guided_filter_rgb(&guide_2, &coarse_2, w2, h2, 3, 4e-3);
    Ok(apply_guided_coefficients(&rgb, &a, &b, w2, h2))
}

/// Runs SkyWater-Seg on one normalised 512x512 tensor and returns the per-pixel sky probability
/// (softmax over the four classes).
fn sky_probabilities(sky_session: &Mutex<Session>, input: Array4<f32>) -> Result<Vec<f32>> {
    let size = SKY_INPUT_SIZE as usize;
    let plane = size * size;
    let logits: Vec<f32> = {
        let mut session = sky_session.lock().unwrap();
        let outputs = session.run(ort::inputs![Tensor::from_array(input.into_dyn())?])?;
        outputs[0]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect()
    };
    if logits.len() != SKY_NUM_CLASSES * plane {
        return Err(anyhow::anyhow!("Unexpected sky model output size"));
    }
    Ok((0..plane)
        .into_par_iter()
        .map(|i| {
            let max = (0..SKY_NUM_CLASSES)
                .map(|c| logits[c * plane + i])
                .fold(f32::MIN, f32::max);
            let sum: f32 = (0..SKY_NUM_CLASSES)
                .map(|c| (logits[c * plane + i] - max).exp())
                .sum();
            (logits[SKY_CLASS * plane + i] - max).exp() / sum
        })
        .collect())
}

/// Scales `width` x `height` down so its long edge is at most `long_edge`.
fn fit_long_edge(width: u32, height: u32, long_edge: u32) -> (usize, usize) {
    let scale = (long_edge as f32 / width.max(height) as f32).min(1.0);
    (
        ((width as f32 * scale).round() as usize).max(1),
        ((height as f32 * scale).round() as usize).max(1),
    )
}

/// Bilinear resize of a float grid (pixel centres aligned, edges clamped).
fn resample_grid(src: &[f32], src_w: usize, src_h: usize, w: usize, h: usize) -> Vec<f32> {
    let cols: Vec<(usize, usize, f32)> = (0..w).map(|x| bilinear_tap(x, w, src_w)).collect();
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (y0, y1, wy) = bilinear_tap(y, h, src_h);
        let r0 = &src[y0 * src_w..(y0 + 1) * src_w];
        let r1 = &src[y1 * src_w..(y1 + 1) * src_w];
        for (o, &(x0, x1, wx)) in row.iter_mut().zip(&cols) {
            let top = r0[x0] + (r0[x1] - r0[x0]) * wx;
            let bottom = r1[x0] + (r1[x1] - r1[x0]) * wx;
            *o = top + (bottom - top) * wy;
        }
    });
    out
}

/// Source indices and weight for sampling output pixel `dst` of `dst_len` from `src_len` pixels.
fn bilinear_tap(dst: usize, dst_len: usize, src_len: usize) -> (usize, usize, f32) {
    let f = ((dst as f32 + 0.5) * src_len as f32 / dst_len as f32 - 0.5)
        .clamp(0.0, (src_len - 1) as f32);
    let i0 = f as usize;
    (i0, (i0 + 1).min(src_len - 1), f - i0 as f32)
}

fn rgb_planes(image: &image::RgbImage) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        image
            .as_raw()
            .par_chunks_exact(3)
            .map(|px| px[c] as f32 / 255.0)
            .collect()
    })
}

fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut dest = vec![0.0; w * h];
    let mut temp1 = vec![0.0; w * h];
    let mut temp2 = vec![0.0; w * h];
    box_filter_opt(src, &mut dest, &mut temp1, &mut temp2, w, h, r);
    dest
}

/// Colour guided filter (He et al.): fits `q = a . I + b` to `p` in every (2r+1)^2 window of the
/// RGB guide `guide`, and returns the window-averaged coefficients `a` (per channel) and `b`.
fn guided_filter_rgb(
    guide: &[Vec<f32>; 3],
    p: &[f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
) -> ([Vec<f32>; 3], Vec<f32>) {
    let product =
        |x: &[f32], y: &[f32]| -> Vec<f32> { x.par_iter().zip(y).map(|(a, b)| a * b).collect() };
    let mean_i: [Vec<f32>; 3] = std::array::from_fn(|c| box_mean(&guide[c], w, h, r));
    let mean_p = box_mean(p, w, h, r);
    let mean_ip: [Vec<f32>; 3] = std::array::from_fn(|c| box_mean(&product(&guide[c], p), w, h, r));
    // Upper triangle of the guide's covariance: rr, rg, rb, gg, gb, bb.
    const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let mean_ii: Vec<Vec<f32>> = PAIRS
        .iter()
        .map(|&(i, j)| box_mean(&product(&guide[i], &guide[j]), w, h, r))
        .collect();

    let coefficients: Vec<[f32; 4]> = (0..w * h)
        .into_par_iter()
        .map(|k| {
            let mi = [mean_i[0][k], mean_i[1][k], mean_i[2][k]];
            let mp = mean_p[k];
            let cov: [f32; 3] = std::array::from_fn(|c| mean_ip[c][k] - mi[c] * mp);
            let s: [f32; 6] = std::array::from_fn(|n| {
                let (i, j) = PAIRS[n];
                mean_ii[n][k] - mi[i] * mi[j] + if i == j { eps } else { 0.0 }
            });
            let a = solve_symmetric_3x3(s, cov);
            [
                a[0],
                a[1],
                a[2],
                mp - a[0] * mi[0] - a[1] * mi[1] - a[2] * mi[2],
            ]
        })
        .collect();

    let a = std::array::from_fn(|c| {
        let plane: Vec<f32> = coefficients.par_iter().map(|v| v[c]).collect();
        box_mean(&plane, w, h, r)
    });
    let b: Vec<f32> = coefficients.par_iter().map(|v| v[3]).collect();
    (a, box_mean(&b, w, h, r))
}

/// Solves `S x = v` for a symmetric 3x3 `S` given as its upper triangle (xx, xy, xz, yy, yz, zz).
fn solve_symmetric_3x3(s: [f32; 6], v: [f32; 3]) -> [f32; 3] {
    let [a, b, c, d, e, f] = s;
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-20 {
        return [0.0; 3];
    }
    [
        (c00 * v[0] + c01 * v[1] + c02 * v[2]) / det,
        (c01 * v[0] + c11 * v[1] + c12 * v[2]) / det,
        (c02 * v[0] + c12 * v[1] + c22 * v[2]) / det,
    ]
}

/// Evaluates a guided filter's `q = a . I + b` at full resolution, bilinearly upsampling the
/// low-resolution coefficients (the "fast guided filter").
fn apply_guided_coefficients(
    image: &image::RgbImage,
    a: &[Vec<f32>; 3],
    b: &[f32],
    grid_w: usize,
    grid_h: usize,
) -> GrayImage {
    let (width, height) = image.dimensions();
    let (w, h) = (width as usize, height as usize);
    let cols: Vec<(usize, usize, f32)> = (0..w).map(|x| bilinear_tap(x, w, grid_w)).collect();
    let pixels = image.as_raw();
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (y0, y1, wy) = bilinear_tap(y, h, grid_h);
        let sample = |grid: &[f32], x0: usize, x1: usize, wx: f32| {
            let r0 = &grid[y0 * grid_w..(y0 + 1) * grid_w];
            let r1 = &grid[y1 * grid_w..(y1 + 1) * grid_w];
            let top = r0[x0] + (r0[x1] - r0[x0]) * wx;
            let bottom = r1[x0] + (r1[x1] - r1[x0]) * wx;
            top + (bottom - top) * wy
        };
        let src = &pixels[y * w * 3..(y + 1) * w * 3];
        for (x, (o, &(x0, x1, wx))) in row.iter_mut().zip(&cols).enumerate() {
            let mut q = sample(b, x0, x1, wx);
            for c in 0..3 {
                q += sample(&a[c], x0, x1, wx) * (src[x * 3 + c] as f32 / 255.0);
            }
            *o = (q.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    GrayImage::from_raw(width, height, out).expect("buffer matches dimensions")
}

/// Foreground mask from BiRefNet. The model expects a plain (stretched) resize to its square
/// input with ImageNet normalisation, and returns per-pixel probabilities.
pub fn run_birefnet_model(
    image: &DynamicImage,
    birefnet_session: &Mutex<Session>,
) -> Result<GrayImage> {
    run_birefnet_pass(image, &mut birefnet_session.lock().unwrap())
}

/// BiRefNet's foreground mask for `image` at its size, on a session the caller holds.
pub fn run_birefnet_pass(image: &DynamicImage, session: &mut Session) -> Result<GrayImage> {
    let (orig_width, orig_height) = image.dimensions();
    let size = BIREFNET_INPUT_SIZE as usize;

    let t_input =
        Tensor::from_array(imagenet_square_tensor(image, BIREFNET_INPUT_SIZE).into_dyn())?;

    let probabilities: Vec<f32> = {
        let outputs = session.run(ort::inputs![t_input])?;
        outputs[0]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect()
    };
    if probabilities.len() != size * size {
        return Err(anyhow::anyhow!("Unexpected BiRefNet output size"));
    }

    Ok(upscale_grid(
        &probabilities,
        size,
        size,
        orig_width,
        orig_height,
        |v| (v.clamp(0.0, 1.0) * 255.0).round() as u8,
    ))
}

/// Stretches `image` to a `size` x `size` square and normalises it with the ImageNet mean/std:
/// the input BiRefNet and SAM 2 both expect.
fn imagenet_square_tensor(image: &DynamicImage, size: u32) -> Array4<f32> {
    // Area-average downscale. Convert to 8-bit first: image's thumbnail mis-scales f32 pixels.
    imagenet_tensor(&imageops::thumbnail(&image.to_rgb8(), size, size))
}

/// Normalises an RGB image with the ImageNet mean/std into a 1x3xHxW tensor.
fn imagenet_tensor(rgb: &image::RgbImage) -> Array4<f32> {
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];

    let (width, height) = rgb.dimensions();
    let mut tensor = Array4::zeros((1, 3, height as usize, width as usize));
    for (x, y, pixel) in rgb.enumerate_pixels() {
        for c in 0..3 {
            tensor[[0, c, y as usize, x as usize]] = (pixel[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    tensor
}

/// Bilinearly resizes a low-res grid of model outputs to a `width` x `height` mask, mapping each
/// interpolated value to a pixel with `to_pixel`. Runs in parallel over rows: several times
/// faster than `imageops::resize` for full-resolution photo masks.
fn upscale_grid(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    width: u32,
    height: u32,
    to_pixel: impl Fn(f32) -> u8 + Sync,
) -> GrayImage {
    let (w, h) = (width as usize, height as usize);
    let cols: Vec<(usize, usize, f32)> = (0..w).map(|x| bilinear_tap(x, w, src_w)).collect();

    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, wy) = bilinear_tap(y, h, src_h);
            let r0 = &src[y0 * src_w..(y0 + 1) * src_w];
            let r1 = &src[y1 * src_w..(y1 + 1) * src_w];
            for (o, &(x0, x1, wx)) in row.iter_mut().zip(&cols) {
                let top = r0[x0] + (r0[x1] - r0[x0]) * wx;
                let bottom = r1[x0] + (r1[x1] - r1[x0]) * wx;
                *o = to_pixel(top + (bottom - top) * wy);
            }
        });
    GrayImage::from_raw(width, height, out).expect("buffer matches dimensions")
}

/// Depth Anything 3's relative depth as disparity (near is bright, sky is black), the way
/// Depth Anything V2 reported it, so depth masks, lens blur and fog read it as before. The map has
/// the photo's aspect ratio with its long side at the model's 756px.
pub fn run_depth_anything_model(
    image: &DynamicImage,
    depth_session: &Mutex<Session>,
) -> Result<GrayImage> {
    let (depth, sky) = run_depth_anything_outputs(image, &mut depth_session.lock().unwrap())?;
    Ok(disparity_map(
        depth,
        &sky,
        (DEPTH_INPUT_WIDTH as usize, DEPTH_INPUT_HEIGHT as usize),
        depth_output_size(image),
    ))
}

/// Unscaled disparity for video depth maps, which set their own range: the width, height and
/// values of a grid with the photo's aspect ratio and its long side at the model's 756px.
pub fn run_depth_anything_raw(
    image: &DynamicImage,
    session: &mut Session,
) -> Result<(u32, u32, Vec<f32>)> {
    let (depth, sky) = run_depth_anything_outputs(image, session)?;
    let (out_width, out_height) = depth_output_size(image);
    let values = resample_grid(
        &depth_disparity(depth, &sky),
        DEPTH_INPUT_WIDTH as usize,
        DEPTH_INPUT_HEIGHT as usize,
        out_width as usize,
        out_height as usize,
    );
    Ok((out_width, out_height, values))
}

/// Depth Anything 3's depth and sky outputs for the photo stretched to the model's input.
fn run_depth_anything_outputs(
    image: &DynamicImage,
    session: &mut Session,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (width, height) = (DEPTH_INPUT_WIDTH as usize, DEPTH_INPUT_HEIGHT as usize);
    let t_input = Tensor::from_array(
        imagenet_tensor(&imageops::thumbnail(
            &image.to_rgb8(),
            DEPTH_INPUT_WIDTH,
            DEPTH_INPUT_HEIGHT,
        ))
        .into_dyn(),
    )?;

    let outputs = session.run(ort::inputs![t_input])?;
    let depth: Vec<f32> = outputs["depth"]
        .try_extract_array::<f32>()?
        .iter()
        .copied()
        .collect();
    let sky: Vec<f32> = outputs["sky"]
        .try_extract_array::<f32>()?
        .iter()
        .copied()
        .collect();
    if depth.len() != width * height || sky.len() != depth.len() {
        return Err(anyhow::anyhow!("Unexpected Depth Anything output size"));
    }
    Ok((depth, sky))
}

/// The depth map's size: the photo's aspect ratio with its long side at the model's width.
fn depth_output_size(image: &DynamicImage) -> (u32, u32) {
    let (orig_width, orig_height) = image.dimensions();
    let fit = DEPTH_INPUT_WIDTH as f32 / orig_width.max(orig_height).max(1) as f32;
    (
        ((orig_width as f32 * fit).round() as u32).max(1),
        ((orig_height as f32 * fit).round() as u32).max(1),
    )
}

/// Depth Anything 3's depth as disparity, with the sky as far as the farthest of the rest of the
/// photo, like Depth Anything 3 itself.
fn depth_disparity(mut depth: Vec<f32>, sky: &[f32]) -> Vec<f32> {
    let mut ground: Vec<f32> = depth
        .iter()
        .zip(sky)
        .filter(|&(_, &s)| s < DEPTH_SKY_THRESHOLD)
        .map(|(&d, _)| d)
        .collect();
    if ground.len() > 10 && depth.len() - ground.len() > 10 {
        let far = crate::library::culling::percentile(&mut ground, 0.99);
        for (d, &s) in depth.iter_mut().zip(sky) {
            *d = if s < DEPTH_SKY_THRESHOLD {
                d.min(far)
            } else {
                far
            };
        }
    }
    depth.iter().map(|&d| 1.0 / d.max(1e-6)).collect()
}

/// Turns Depth Anything 3's depth and sky outputs into an 8-bit disparity map at the output size.
fn disparity_map(
    depth: Vec<f32>,
    sky: &[f32],
    (width, height): (usize, usize),
    (out_width, out_height): (u32, u32),
) -> GrayImage {
    let disparity = depth_disparity(depth, sky);
    // Stretch between the 0.5th and 99.5th percentiles, so a few stray pixels can't flatten it.
    let mut sorted = disparity.clone();
    let low = crate::library::culling::percentile(&mut sorted, 0.005);
    let high = crate::library::culling::percentile(&mut sorted, 0.995);
    let scale = if high - low > 1e-6 {
        255.0 / (high - low)
    } else {
        0.0
    };

    upscale_grid(&disparity, width, height, out_width, out_height, |v| {
        ((v - low) * scale).clamp(0.0, 255.0).round() as u8
    })
}

fn build_normal_depth(points: &[f32], mask: &[f32]) -> Vec<u8> {
    let valid = |point: &[f32; 3], m: f32| {
        m >= 0.5 && point.iter().all(|v| v.is_finite()) && point[2] > 0.0
    };

    let mut depths: Vec<f32> = points
        .as_chunks::<3>()
        .0
        .iter()
        .zip(mask)
        .filter(|(point, m)| valid(point, **m))
        .map(|(point, _)| point[2])
        .collect();

    if depths.len() < 16 {
        return vec![255; mask.len()];
    }

    depths.sort_unstable_by(|a, b| a.total_cmp(b));
    let percentile = |p: f32| depths[((depths.len() - 1) as f32 * p) as usize];
    let near = percentile(0.005);
    let range = (percentile(0.995) - near).max(1e-6);

    points
        .as_chunks::<3>()
        .0
        .iter()
        .zip(mask)
        .map(|(point, m)| {
            if valid(point, *m) {
                (((point[2] - near) / range).clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                255
            }
        })
        .collect()
}

/// MoGe-3's geometry for a photo, on a grid with the photo's aspect ratio and its long side at
/// most NORMAL_MAX_SIZE. Points and normals are in camera space: x right, y down, z forward.
pub struct NormalGeometry {
    pub width: u32,
    pub height: u32,
    /// Three values per pixel. Only meaningful where `mask` is at least 0.5.
    pub points: Vec<f32>,
    /// Three values per pixel, not quite unit length after resampling.
    pub normals: Vec<f32>,
    /// One value per pixel, 0 to 1: below 0.5 there's no surface, as in the sky.
    pub mask: Vec<f32>,
}

impl NormalGeometry {
    /// Packs the geometry and a texture for the 3D view: width, height, texture width and
    /// texture height as little-endian u32s, then the points and normals as f32s, the mask as
    /// one byte per pixel and the texture as RGBA. The f32s start on 4-byte boundaries.
    pub fn to_view_bytes(&self, texture: &RgbaImage) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            16 + (self.points.len() + self.normals.len()) * 4
                + self.mask.len()
                + texture.as_raw().len(),
        );
        for value in [self.width, self.height, texture.width(), texture.height()] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in self.points.iter().chain(&self.normals) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend(
            self.mask
                .iter()
                .map(|&m| (m.clamp(0.0, 1.0) * 255.0).round() as u8),
        );
        bytes.extend_from_slice(texture.as_raw());
        bytes
    }
}

/// The normal map for a photo from MoGe-3, on its CoreML graphs where it can.
pub fn run_normal_map(image: &DynamicImage, normal_model: &NormalModel) -> Result<RgbaImage> {
    let geometry = run_normal_geometry(image, normal_model)?;
    Ok(pack_normal_map(&geometry))
}

/// The normal map for a video frame from the any-size MoGe-3 model on a session of its own.
pub fn run_normal_model(
    image: &DynamicImage,
    normal_session: &Mutex<Session>,
) -> Result<RgbaImage> {
    let resized_image = if image.width().max(image.height()) > NORMAL_MAX_SIZE {
        image.resize(NORMAL_MAX_SIZE, NORMAL_MAX_SIZE, FilterType::Triangle)
    } else {
        image.clone()
    };
    let input = resized_image.into_rgb8();
    let (iw, ih) = (input.width() as usize, input.height() as usize);
    let input_tensor = Array4::from_shape_fn((1, 3, ih, iw), |(_, c, y, x)| {
        input.as_raw()[(y * iw + x) * 3 + c] as f32 / 255.0
    });
    let t_image = Tensor::from_array(input_tensor.into_dyn())?;
    let t_num_tokens = Tensor::from_array(ndarray::arr0(NORMAL_NUM_TOKENS))?;

    let mut session = normal_session.lock().unwrap();
    let outputs = gpu_inference(session.run(ort::inputs![
        "image" => t_image,
        "num_tokens" => t_num_tokens,
    ]))?;
    let normal_tensor = outputs["normal"].try_extract_array::<f32>()?;
    let mask_tensor = outputs["mask"].try_extract_array::<f32>()?;
    let points_tensor = outputs["points"].try_extract_array::<f32>()?;
    if normal_tensor.shape() != [1, ih, iw, 3]
        || mask_tensor.shape() != [1, ih, iw]
        || points_tensor.shape() != [1, ih, iw, 3]
    {
        return Err(anyhow::anyhow!(
            "Unexpected normal model output shape: {:?} / {:?} / {:?}",
            normal_tensor.shape(),
            mask_tensor.shape(),
            points_tensor.shape()
        ));
    }
    Ok(pack_normal_map(&NormalGeometry {
        width: iw as u32,
        height: ih as u32,
        points: points_tensor.iter().copied().collect(),
        normals: normal_tensor.iter().copied().collect(),
        mask: mask_tensor.iter().copied().collect(),
    }))
}

/// Normal maps for several video frames. They run one at a time, as MoGe-3's any-size export
/// takes a single image.
pub fn run_normal_models(
    images: &[&DynamicImage],
    normal_session: &Mutex<Session>,
) -> Result<Vec<RgbaImage>> {
    images
        .iter()
        .map(|image| run_normal_model(image, normal_session))
        .collect()
}

/// Packs normals into RGB and MoGe's depth into alpha.
fn pack_normal_map(geometry: &NormalGeometry) -> RgbaImage {
    let depth = build_normal_depth(&geometry.points, &geometry.mask);

    let pack = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;

    let mut normal_data = Vec::with_capacity(geometry.mask.len() * 4);
    for (n, d) in geometry.normals.as_chunks::<3>().0.iter().zip(depth) {
        let (nx, ny, nz) = (n[0], -n[1], -n[2]);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len.is_finite() && len > 1e-6 {
            normal_data.extend_from_slice(&[pack(nx / len), pack(ny / len), pack(nz / len)]);
        } else {
            normal_data.extend_from_slice(&[128, 128, 255]);
        }
        normal_data.push(d);
    }

    RgbaImage::from_raw(geometry.width, geometry.height, normal_data)
        .expect("normal map buffer matches its size")
}

pub fn run_normal_geometry(
    image: &DynamicImage,
    normal_model: &NormalModel,
) -> Result<NormalGeometry> {
    let resized_image = if image.width().max(image.height()) > NORMAL_MAX_SIZE {
        image.resize(NORMAL_MAX_SIZE, NORMAL_MAX_SIZE, FilterType::Triangle)
    } else {
        image.clone()
    };
    let (resized_w, resized_h) = resized_image.dimensions();
    let rw = resized_w as usize;
    let rh = resized_h as usize;

    let graph = normal_model.fixed_graph_for(resized_w, resized_h);
    let (normals, mask, points) = normal_model.run(graph, |graph, session| {
        // A fixed graph gets the photo stretched to its size.
        let input = match graph {
            Some(g) => resized_image
                .resize_exact(g.width, g.height, FilterType::Triangle)
                .into_rgb8(),
            None => resized_image.to_rgb8(),
        };
        let (iw, ih) = (input.width() as usize, input.height() as usize);
        let input_tensor = Array4::from_shape_fn((1, 3, ih, iw), |(_, c, y, x)| {
            input.as_raw()[(y * iw + x) * 3 + c] as f32 / 255.0
        });
        let t_image = Tensor::from_array(input_tensor.into_dyn())?;

        let outputs = match graph {
            Some(_) => session.run(ort::inputs!["image" => t_image])?,
            None => session.run(ort::inputs![
                "image" => t_image,
                "num_tokens" => Tensor::from_array(ndarray::arr0(NORMAL_NUM_TOKENS))?,
            ])?,
        };

        let normal_tensor = outputs["normal"].try_extract_array::<f32>()?;
        let mask_tensor = outputs["mask"].try_extract_array::<f32>()?;
        let points_tensor = outputs["points"].try_extract_array::<f32>()?;

        if normal_tensor.shape() != [1, ih, iw, 3]
            || mask_tensor.shape() != [1, ih, iw]
            || points_tensor.shape() != [1, ih, iw, 3]
        {
            return Err(anyhow::anyhow!(
                "Unexpected normal model output shape: {:?} / {:?} / {:?}",
                normal_tensor.shape(),
                mask_tensor.shape(),
                points_tensor.shape()
            ));
        }

        // Back onto the photo's own grid.
        let to_photo = |values: Vec<f32>, channels: usize| {
            if (iw, ih) == (rw, rh) {
                return values;
            }
            let planes: Vec<Vec<f32>> = (0..channels)
                .map(|c| {
                    let plane: Vec<f32> =
                        values.iter().skip(c).step_by(channels).copied().collect();
                    resample_grid(&plane, iw, ih, rw, rh)
                })
                .collect();
            (0..rw * rh * channels)
                .map(|i| planes[i % channels][i / channels])
                .collect()
        };
        Ok((
            to_photo(normal_tensor.iter().copied().collect(), 3),
            to_photo(mask_tensor.iter().copied().collect(), 1),
            to_photo(points_tensor.iter().copied().collect(), 3),
        ))
    })?;

    Ok(NormalGeometry {
        width: resized_w,
        height: resized_h,
        points,
        normals,
        mask,
    })
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiSubjectMaskParameters {
    pub start_x: f64,
    pub start_y: f64,
    pub end_x: f64,
    pub end_y: f64,
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_space_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_space_height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiSkyMaskParameters {
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiTextMaskParameters {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiFaceMaskParameters {
    #[serde(default)]
    pub parts: Vec<String>,
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiForegroundMaskParameters {
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct AiDepthMaskParameters {
    #[serde(default)]
    pub min_depth: f32,
    #[serde(default)]
    pub max_depth: f32,
    #[serde(default)]
    pub min_fade: f32,
    #[serde(default)]
    pub max_fade: f32,
    #[serde(default)]
    pub feather: f32,
    #[serde(default)]
    pub mask_data_base64: Option<String>,
    #[serde(default)]
    pub rotation: Option<f32>,
    #[serde(default)]
    pub flip_horizontal: Option<bool>,
    #[serde(default)]
    pub flip_vertical: Option<bool>,
    #[serde(default)]
    pub orientation_steps: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_source: Option<String>,
}

#[cfg(test)]
mod depth_map_tests {
    use super::*;

    #[test]
    fn near_is_bright_sky_is_black_and_the_map_keeps_the_photo_shape() {
        let (width, height) = (60, 40);
        // Depth grows towards the top of the frame; the top quarter is sky.
        let depth: Vec<f32> = (0..width * height)
            .map(|i| 1.0 + 4.0 * (1.0 - (i / width) as f32 / height as f32))
            .collect();
        let sky: Vec<f32> = (0..width * height)
            .map(|i| if i / width < height / 4 { 0.9 } else { 0.0 })
            .collect();

        let map = disparity_map(depth, &sky, (width, height), (40, 60));
        assert_eq!(map.dimensions(), (40, 60));
        assert_eq!(map.get_pixel(20, 0)[0], 0, "sky is the farthest");
        assert_eq!(
            map.get_pixel(20, 59)[0],
            255,
            "the bottom row is the nearest"
        );
        assert!(map.get_pixel(20, 30)[0] > map.get_pixel(20, 20)[0]);
    }
}
