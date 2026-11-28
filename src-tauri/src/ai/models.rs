use crate::ai::processing::{CachedDepthMap, Esam3Features, ImageEmbeddings};
use crate::effects::maps::EffectMapKind;
use crate::masks::face::FaceAnalysis;
use anyhow::Result;
use ndarray::{Array, IxDyn};
use once_cell::sync::OnceCell;
use ort::editor::{Graph, Model, Node, ONNX_DOMAIN, Opset};
use ort::environment::Environment;
use ort::ep::CPU;
use ort::memory::Allocator;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, SessionBuilder};
use ort::value::{Outlet, Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager};
use tokenizers::Tokenizer;
use tokio::sync::Mutex as TokioMutex;

/// The CoreML compute units the fork's models run with. CoreML only exists on macOS, where this is
/// ort's type; elsewhere the stand-in is never used to build a session.
#[cfg(target_os = "macos")]
type CoreMLComputeUnits = ort::ep::coreml::ComputeUnits;

#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy, Debug)]
enum CoreMLComputeUnits {
    CPUAndGPU,
}

const ENCODER_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/sam2.1-v1/sam2.1_hiera_base_plus_encoder_coreml.onnx";

const DECODER_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/sam2.1-v1/sam2.1_hiera_base_plus_decoder.onnx";

const ENCODER_FILENAME: &str = "sam2.1_hiera_base_plus_encoder_coreml.onnx";

const DECODER_FILENAME: &str = "sam2.1_hiera_base_plus_decoder.onnx";

const ENCODER_SHA256: &str = "cda7bc3644a9ceb3ccb6bc333e3352b7155cab58d71fdbe210cadbaf3eb61c65";

const DECODER_SHA256: &str = "9c9142c6ba7e4830748f96e3b3c9c5b895c5221fbc0d91eddb79b25ab1c87161";

// BiRefNet (general, 1024px), re-exported so all of it runs in one CoreML partition; weights
// are stored as float16 and cast back to float32 at load. Outputs probabilities.
const BIREFNET_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/birefnet-v1/birefnet_general_1024_coreml.onnx";

const BIREFNET_FILENAME: &str = "birefnet_general_1024_coreml.onnx";

const BIREFNET_SHA256: &str = "5b243f8c509c05374f0c42c692e9c2dbf4c58ad151fd6531b55bfa8b4f8618e9";

// SkyWater-Seg (SegFormer-B2): background/sky/water/person segmentation trained on photos, so
// reflections in glass and bright windows stay out of the sky mask. Fixed to a 512x512 input so
// CoreML runs the whole graph; weights are stored as float16 and cast back to float32 at load.
// Gemm weights are stored transposed (transB=1), which keeps them in CoreML's weight file.
const SKY_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/sky-v2/skywater_segformer_b2_512.onnx";

const SKY_FILENAME: &str = "skywater_segformer_b2_512.onnx";

const SKY_SHA256: &str = "2cc52717a36a63bbba9b41cad3a4b29dfb15a9bd94e9d45cca6512e2dc98d8e4";

// SigLIP 2 (ViT-B/16, 224px) for natural-language photo search. The vision tower is fixed to a
// 1x3x224x224 input and patched so CoreML runs all of it, with float16 weights cast back to
// float32 at load and Gemm weights stored transposed (transB=1) to keep them in CoreML's weight
// file. The multilingual text tower (int8) and its tokenizer come unchanged from
// onnx-community's export, pinned to a revision.
const SEARCH_VISION_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/search-v2/siglip2_vision_b16_224.onnx";

const SEARCH_VISION_FILENAME: &str = "siglip2_vision_b16_224.onnx";

const SEARCH_VISION_SHA256: &str =
    "64aff7852f9c43198b968227f2bfb3f19d93d5455e65d5dd26cfbba43f2284f1";

const SEARCH_TEXT_URL: &str = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/ba1f3b0843f24bc5417d38e19c37b287d719b2f4/onnx/text_model_quantized.onnx";

const SEARCH_TEXT_FILENAME: &str = "siglip2_text_b16_int8.onnx";

const SEARCH_TEXT_SHA256: &str = "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400";

const SEARCH_TOKENIZER_URL: &str = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/ba1f3b0843f24bc5417d38e19c37b287d719b2f4/tokenizer.json";

const SEARCH_TOKENIZER_FILENAME: &str = "siglip2_tokenizer.json";

const SEARCH_TOKENIZER_SHA256: &str =
    "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322";

const CLIP_MODEL_URL: &str =
    "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/clip_model.onnx?download=true";

const CLIP_MODEL_FILENAME: &str = "clip_model.onnx";

const CLIP_TOKENIZER_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/clip_tokenizer.json?download=true";

const CLIP_TOKENIZER_FILENAME: &str = "clip_tokenizer.json";

const CLIP_MODEL_SHA256: &str = "57879bb1c23cdeb350d23569dd251ed4b740a96d747c529e94a2bb8040ac5d00";

const DENOISE_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/nind_denoise_utnet_684.onnx?download=true";

const DENOISE_FILENAME: &str = "nind_denoise_utnet_684.onnx";

const DENOISE_SHA256: &str = "ee3586279d514df557ff3f7dec6df37fafc51ba5d3a3435b2cc9ac2d9017e7fe";

// RawNIND UtNet2, linear Rec.2020 variant (darktable-ai's ONNX export, fixed 512x512 input).
// Denoises demosaiced raw data and outputs it at an arbitrary learned scale, so every tile is
// gain-matched to its input. Tiles overlap by RAWNIND_OVERLAP and are feathered together.
const RAWNIND_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/rawnind-v1/rawnind_utnet2_linear_512.onnx";

const RAWNIND_FILENAME: &str = "rawnind_utnet2_linear_512.onnx";

const RAWNIND_SHA256: &str = "df957efadcc152c007d5d3b0917bdff9e41c0d4a0efe56584ef30b36393cd181";

// RawNIND UtNet2, Bayer variant (same darktable-ai package). Denoises the sensor data itself,
// before demosaicing: input is a 512x512 tile of RGGB blocks packed into 4 channels, output is
// the full-resolution 1024x1024 tile in camera RGB, again at an arbitrary learned scale.
const RAWNIND_BAYER_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/rawnind-v1/rawnind_utnet2_bayer_512.onnx";

const RAWNIND_BAYER_FILENAME: &str = "rawnind_utnet2_bayer_512.onnx";

const RAWNIND_BAYER_SHA256: &str =
    "da27509dab6a2915da67e988acd86cf71f9d5bbc8d1aa0ed32933578a887b901";

// 2x super-resolution: Phhofm's 2xPublic_realplksr_dysample_layernorm_real (Apache-2.0), trained
// on photos degraded with blur, noise, JPEG and oversharpening, so it cleans those up while it
// upscales. Retargeted to a 512x512 sRGB tile and rewritten so CoreML runs the whole graph.
const REALPLKSR_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/upscale-v1/realplksr_2x_real_512.onnx";

const REALPLKSR_FILENAME: &str = "realplksr_2x_real_512.onnx";

const REALPLKSR_SHA256: &str = "3fb055da243bfa717212a39e032cf510bed80315c15d72e098adc05b1f7837b4";

const LAMA_URL: &str =
    "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/lama_fp16.onnx?download=true";

const LAMA_FILENAME: &str = "lama_fp16.onnx";

const LAMA_SHA256: &str = "2d6be6277c400d6f1b91819737f7c3da935e5c63d1b521d393be1196a2bfa82c";

// Depth Anything 3 Mono-Large (Apache-2.0): relative depth for single photos, plus a sky head.
// Fixed to a 756x504 input so CoreML runs the whole graph (~0.2s on an M3 Max GPU). Photos of
// other shapes are stretched to it, which changes the map far less than padding them would.
// Weights are stored as float16 and cast back to float32 at load.
const DEPTH_URL: &str = "https://github.com/Orion-jada/RapidRAW/releases/download/depth3-v1/da3_mono_large_756x504.onnx";

const DEPTH_FILENAME: &str = "da3_mono_large_756x504.onnx";

const DEPTH_SHA256: &str = "eebb44105382fcc2118de9e03ab22fcdbfee549cdf332d56231d2c3160ddcdab";

// MoGe-3 ViT-L (MIT): normals and points for Relight, without MoGe-3's CUDA-only sparse
// refiner, which only refines depth. Takes any photo shape and runs on the CPU (~4s). Weights
// are stored as float16 and cast back at load. The normal map has the photo's aspect ratio with
// its long side at most NORMAL_MAX_SIZE.
const NORMAL_URL: &str =
    "https://github.com/Orion-jada/RapidRAW/releases/download/moge3-v1/moge3_vitl_normal.onnx";

const NORMAL_FILENAME: &str = "moge3_vitl_normal.onnx";

const NORMAL_SHA256: &str = "651ee8b995f32ef12041f91b47fe080f97aaf402c1e49355d9c18439fdfed08e";

// The same model fixed to a landscape and a portrait size, so CoreML runs all of it (~0.4s on an
// M3 Max GPU), with `metric_scale` left out. These files hold only the graph: its weights are
// ONNX external data pointing into NORMAL_FILENAME, which must sit next to them, so they're
// rebuilt whenever NORMAL_FILENAME changes. A photo is stretched to the closer one. Up to
// NORMAL_MAX_STRETCH, that moves its normals ~4° on average from the CPU model's, as much as a
// different token count does; squarer or wider photos use the CPU model.
const NORMAL_FIXED: [FixedNormalGraph; 2] = [
    FixedNormalGraph {
        width: 768,
        height: 512,
        filename: "moge3_vitl_normal_768x512.onnx",
        url: "https://github.com/Orion-jada/RapidRAW/releases/download/moge3-v1/moge3_vitl_normal_768x512.onnx",
        sha256: "866af69673867047764a88d1a350aa59dc23e7378e7bb16aa3c186c0f4717f4d",
    },
    FixedNormalGraph {
        width: 512,
        height: 768,
        filename: "moge3_vitl_normal_512x768.onnx",
        url: "https://github.com/Orion-jada/RapidRAW/releases/download/moge3-v1/moge3_vitl_normal_512x768.onnx",
        sha256: "c4c62adae689a8cda0169009858ec574612a3e510e225ad95ada61ae7b0a9776",
    },
];

/// How far a photo's aspect ratio may be stretched to fit a fixed graph: 4:3, 16:9 and 5:4 fit
/// one, 1:1 and 2:1 don't.
const NORMAL_MAX_STRETCH: f32 = 1.2;

pub(crate) struct FixedNormalGraph {
    pub(crate) width: u32,
    pub(crate) height: u32,
    filename: &'static str,
    url: &'static str,
    sha256: &'static str,
}

const ESAM3_IMAGE_ENCODER_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/efficientsam3_ev_m_image_encoder.onnx?download=true";

const ESAM3_IMAGE_ENCODER_FILENAME: &str = "efficientsam3_ev_m_image_encoder.onnx";

const ESAM3_IMAGE_ENCODER_SHA256: &str =
    "2ed08306579138120dbf9f1110fd31784d1c20fe1b67fa2187a0a2a6d7c82729";

const ESAM3_DECODER_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/efficientsam3_ev_m_decoder.onnx?download=true";

const ESAM3_DECODER_FILENAME: &str = "efficientsam3_ev_m_decoder.onnx";

const ESAM3_DECODER_SHA256: &str =
    "16accc22a07ee99c73ef8a14e286ec567f94c116e0d8efa1a3a6c0bc9a2596a8";

const ESAM3_TEXT_ENCODER_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/efficientsam3_ev_m_text_encoder.onnx?download=true";

const ESAM3_TEXT_ENCODER_FILENAME: &str = "efficientsam3_ev_m_text_encoder.onnx";

const ESAM3_TEXT_ENCODER_SHA256: &str =
    "3065ea6116f21f6e22bc70a0c041e5da9ae05fdec7b48df953394f5657609590";

const ESAM3_FACE_PROMPT_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/efficientsam3_face_prompt.bin?download=true";

const ESAM3_FACE_PROMPT_FILENAME: &str = "efficientsam3_face_prompt.bin";

const ESAM3_FACE_PROMPT_SHA256: &str =
    "8fdbe63ef853756b1da9cdc642c277a6e422452f3feaf35f4297e6aea3a1ffb9";

const FACE_LANDMARKS_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/mediapipe_face_landmarks.onnx?download=true";

const FACE_LANDMARKS_FILENAME: &str = "mediapipe_face_landmarks.onnx";

const FACE_LANDMARKS_SHA256: &str =
    "6524d596b4d9151b0d8d590844566261f21de5186ac38125bdcd1de6974b0bb4";

const FACE_SEGMENTER_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/mediapipe_selfie_multiclass.onnx?download=true";

const FACE_SEGMENTER_FILENAME: &str = "mediapipe_selfie_multiclass.onnx";

const FACE_SEGMENTER_SHA256: &str =
    "a198470a4edec350a33b8182c149e417effc5e61c0506b947f226e7a81b9a08e";

const UPSCALE_URL: &str = "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/2xBHI_small_span_rapidraw.onnx?download=true";

const UPSCALE_FILENAME: &str = "2xBHI_small_span_rapidraw.onnx";

const UPSCALE_SHA256: &str = "9d3a51deab2518cde257048180070b078840f2aa32326b8bf0e86f15f2a689a0";

const UPSCALE_SPATIAL_DIMS: [&str; 2] = ["h", "w"];

type SharedSession = Arc<Mutex<Session>>;

const GPU_IDLE: u8 = 0;

const GPU_ACTIVE: u8 = 1;

const GPU_FAILED: u8 = 2;

const GPU_DISABLED: u8 = 3;

static GPU_STATUS: AtomicU8 = AtomicU8::new(GPU_IDLE);

const PARKED_SESSION_IDLE: Duration = Duration::from_secs(30);

static PARKED_SESSIONS: Mutex<Vec<(EffectMapKind, Session, Instant)>> = Mutex::new(Vec::new());

static REAPING_SESSIONS: AtomicBool = AtomicBool::new(false);

struct ModelAsset {
    filename: &'static str,
    url: &'static str,
    sha256: Option<&'static str>,
    name: &'static str,
}

const SAM_ENCODER_ASSET: ModelAsset = ModelAsset {
    filename: ENCODER_FILENAME,
    url: ENCODER_URL,
    sha256: Some(ENCODER_SHA256),
    name: "SAM Encoder",
};

const SAM_DECODER_ASSET: ModelAsset = ModelAsset {
    filename: DECODER_FILENAME,
    url: DECODER_URL,
    sha256: Some(DECODER_SHA256),
    name: "SAM Decoder",
};

const BIREFNET_ASSET: ModelAsset = ModelAsset {
    filename: BIREFNET_FILENAME,
    url: BIREFNET_URL,
    sha256: Some(BIREFNET_SHA256),
    name: "Foreground Model",
};

const SKY_ASSET: ModelAsset = ModelAsset {
    filename: SKY_FILENAME,
    url: SKY_URL,
    sha256: Some(SKY_SHA256),
    name: "Sky Model",
};

const ESAM3_IMAGE_ENCODER_ASSET: ModelAsset = ModelAsset {
    filename: ESAM3_IMAGE_ENCODER_FILENAME,
    url: ESAM3_IMAGE_ENCODER_URL,
    sha256: Some(ESAM3_IMAGE_ENCODER_SHA256),
    name: "EfficientSAM3 Encoder",
};

const ESAM3_DECODER_ASSET: ModelAsset = ModelAsset {
    filename: ESAM3_DECODER_FILENAME,
    url: ESAM3_DECODER_URL,
    sha256: Some(ESAM3_DECODER_SHA256),
    name: "EfficientSAM3 Decoder",
};

const ESAM3_TEXT_ENCODER_ASSET: ModelAsset = ModelAsset {
    filename: ESAM3_TEXT_ENCODER_FILENAME,
    url: ESAM3_TEXT_ENCODER_URL,
    sha256: Some(ESAM3_TEXT_ENCODER_SHA256),
    name: "EfficientSAM3 Text Encoder",
};

const ESAM3_FACE_PROMPT_ASSET: ModelAsset = ModelAsset {
    filename: ESAM3_FACE_PROMPT_FILENAME,
    url: ESAM3_FACE_PROMPT_URL,
    sha256: Some(ESAM3_FACE_PROMPT_SHA256),
    name: "Face Prompt",
};

const FACE_LANDMARKS_ASSET: ModelAsset = ModelAsset {
    filename: FACE_LANDMARKS_FILENAME,
    url: FACE_LANDMARKS_URL,
    sha256: Some(FACE_LANDMARKS_SHA256),
    name: "Face Landmarks Model",
};

const FACE_SEGMENTER_ASSET: ModelAsset = ModelAsset {
    filename: FACE_SEGMENTER_FILENAME,
    url: FACE_SEGMENTER_URL,
    sha256: Some(FACE_SEGMENTER_SHA256),
    name: "Face Segmentation Model",
};

const DEPTH_ASSET: ModelAsset = ModelAsset {
    filename: DEPTH_FILENAME,
    url: DEPTH_URL,
    sha256: Some(DEPTH_SHA256),
    name: "Depth Model",
};

const CLIP_MODEL_ASSET: ModelAsset = ModelAsset {
    filename: CLIP_MODEL_FILENAME,
    url: CLIP_MODEL_URL,
    sha256: Some(CLIP_MODEL_SHA256),
    name: "CLIP Model",
};

const CLIP_TOKENIZER_ASSET: ModelAsset = ModelAsset {
    filename: CLIP_TOKENIZER_FILENAME,
    url: CLIP_TOKENIZER_URL,
    sha256: None,
    name: "CLIP Tokenizer",
};

const DENOISE_ASSET: ModelAsset = ModelAsset {
    filename: DENOISE_FILENAME,
    url: DENOISE_URL,
    sha256: Some(DENOISE_SHA256),
    name: "NIND Denoise Model",
};

const RAWNIND_ASSET: ModelAsset = ModelAsset {
    filename: RAWNIND_FILENAME,
    url: RAWNIND_URL,
    sha256: Some(RAWNIND_SHA256),
    name: "RawNIND Denoise Model",
};

const RAWNIND_BAYER_ASSET: ModelAsset = ModelAsset {
    filename: RAWNIND_BAYER_FILENAME,
    url: RAWNIND_BAYER_URL,
    sha256: Some(RAWNIND_BAYER_SHA256),
    name: "RawNIND Bayer Denoise Model",
};

const REALPLKSR_ASSET: ModelAsset = ModelAsset {
    filename: REALPLKSR_FILENAME,
    url: REALPLKSR_URL,
    sha256: Some(REALPLKSR_SHA256),
    name: "Upscale Model",
};

const SEARCH_VISION_ASSET: ModelAsset = ModelAsset {
    filename: SEARCH_VISION_FILENAME,
    url: SEARCH_VISION_URL,
    sha256: Some(SEARCH_VISION_SHA256),
    name: "Search Image Model",
};

const SEARCH_TEXT_ASSET: ModelAsset = ModelAsset {
    filename: SEARCH_TEXT_FILENAME,
    url: SEARCH_TEXT_URL,
    sha256: Some(SEARCH_TEXT_SHA256),
    name: "Search Text Model",
};

const SEARCH_TOKENIZER_ASSET: ModelAsset = ModelAsset {
    filename: SEARCH_TOKENIZER_FILENAME,
    url: SEARCH_TOKENIZER_URL,
    sha256: Some(SEARCH_TOKENIZER_SHA256),
    name: "Search Tokenizer",
};

const UPSCALE_ASSET: ModelAsset = ModelAsset {
    filename: UPSCALE_FILENAME,
    url: UPSCALE_URL,
    sha256: Some(UPSCALE_SHA256),
    name: "Super Resolution Model",
};

const LAMA_ASSET: ModelAsset = ModelAsset {
    filename: LAMA_FILENAME,
    url: LAMA_URL,
    sha256: Some(LAMA_SHA256),
    name: "Inpainting Model",
};

const NORMAL_ASSET: ModelAsset = ModelAsset {
    filename: NORMAL_FILENAME,
    url: NORMAL_URL,
    sha256: Some(NORMAL_SHA256),
    name: "Normal Model",
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AiMaskModel {
    Subject,
    Foreground,
    Sky,
    Text,
    Face,
    Depth,
}

impl AiMaskModel {
    fn assets(self) -> &'static [ModelAsset] {
        match self {
            AiMaskModel::Subject => &[SAM_ENCODER_ASSET, SAM_DECODER_ASSET],
            AiMaskModel::Foreground => &[BIREFNET_ASSET],
            AiMaskModel::Sky => &[SKY_ASSET],
            AiMaskModel::Text => &[
                ESAM3_IMAGE_ENCODER_ASSET,
                ESAM3_DECODER_ASSET,
                ESAM3_TEXT_ENCODER_ASSET,
                CLIP_TOKENIZER_ASSET,
            ],
            AiMaskModel::Face => &[
                ESAM3_IMAGE_ENCODER_ASSET,
                ESAM3_DECODER_ASSET,
                ESAM3_FACE_PROMPT_ASSET,
                FACE_LANDMARKS_ASSET,
                FACE_SEGMENTER_ASSET,
            ],
            AiMaskModel::Depth => &[DEPTH_ASSET],
        }
    }
}

pub struct AiModels {
    models_dir: PathBuf,
    use_gpu: bool,
    downloaded: Mutex<HashSet<AiMaskModel>>,
    sam_encoder: Mutex<Option<SharedSession>>,
    sam_decoder: Mutex<Option<SharedSession>>,
    birefnet: Mutex<Option<SharedSession>>,
    sky: Mutex<Option<SharedSession>>,
    esam3_image_encoder: Mutex<Option<SharedSession>>,
    esam3_decoder: Mutex<Option<SharedSession>>,
    esam3_text_encoder: Mutex<Option<SharedSession>>,
    esam3_face_prompt: Mutex<Option<Arc<Esam3Prompt>>>,
    clip_tokenizer: Mutex<Option<Arc<Tokenizer>>>,
    face_landmarks: Mutex<Option<SharedSession>>,
    face_segmenter: Mutex<Option<SharedSession>>,
    depth_anything: Mutex<Option<SharedSession>>,
}

impl AiModels {
    fn session(
        &self,
        slot: &Mutex<Option<SharedSession>>,
        filename: &str,
        use_gpu: bool,
    ) -> Result<SharedSession> {
        let mut slot = slot.lock().unwrap();
        if let Some(session) = slot.as_ref() {
            return Ok(Arc::clone(session));
        }
        let session = Arc::new(Mutex::new(build_session(
            &self.models_dir.join(filename),
            SessionKind::OneShot,
            self.use_gpu && use_gpu,
            None,
        )?));
        *slot = Some(Arc::clone(&session));
        Ok(session)
    }

    /// Loads one of this fork's models the first time it's used: on macOS with CoreML, which
    /// it's verified to run correctly and faster with, and on the CPU elsewhere. `upgrading`
    /// starts a model CoreML takes seconds to prepare on the CPU, until CoreML is ready.
    fn coreml_session(
        &self,
        slot: &Mutex<Option<SharedSession>>,
        asset: &ModelAsset,
        upgrading: bool,
    ) -> Result<SharedSession> {
        let mut slot = slot.lock().unwrap();
        if let Some(session) = slot.as_ref() {
            return Ok(Arc::clone(session));
        }
        let path = self.models_dir.join(asset.filename);
        let sha256 = asset
            .sha256
            .expect("models compiled for CoreML have a known hash");
        let units = self.use_gpu.then_some(CoreMLComputeUnits::CPUAndGPU);
        let session = if upgrading {
            build_session_upgrading(&path, sha256, units)?
        } else {
            Arc::new(Mutex::new(build_coreml_or_cpu_session(
                &path,
                sha256,
                units,
                SessionKind::OneShot,
            )?))
        };
        *slot = Some(Arc::clone(&session));
        Ok(session)
    }

    pub fn sam_encoder(&self) -> Result<SharedSession> {
        self.coreml_session(&self.sam_encoder, &SAM_ENCODER_ASSET, false)
    }

    pub fn sam_decoder(&self) -> Result<SharedSession> {
        self.session(&self.sam_decoder, DECODER_FILENAME, false)
    }

    pub fn birefnet(&self) -> Result<SharedSession> {
        self.coreml_session(&self.birefnet, &BIREFNET_ASSET, false)
    }

    pub fn sky(&self) -> Result<SharedSession> {
        self.coreml_session(&self.sky, &SKY_ASSET, false)
    }

    pub fn esam3_image_encoder(&self) -> Result<SharedSession> {
        self.session(
            &self.esam3_image_encoder,
            ESAM3_IMAGE_ENCODER_FILENAME,
            gpu_allowed_on_platform(),
        )
    }

    pub fn esam3_decoder(&self) -> Result<SharedSession> {
        self.session(
            &self.esam3_decoder,
            ESAM3_DECODER_FILENAME,
            gpu_allowed_on_platform(),
        )
    }

    pub fn depth_anything(&self) -> Result<SharedSession> {
        self.coreml_session(&self.depth_anything, &DEPTH_ASSET, true)
    }

    /// A session of its own for video depth maps, which run frame after frame and park it
    /// between blocks.
    fn depth_anything_stream(&self) -> Result<Session> {
        build_coreml_or_cpu_session(
            &self.models_dir.join(DEPTH_FILENAME),
            DEPTH_SHA256,
            self.use_gpu.then_some(CoreMLComputeUnits::CPUAndGPU),
            SessionKind::Persistent,
        )
    }

    pub fn face_landmarks(&self) -> Result<SharedSession> {
        self.session(&self.face_landmarks, FACE_LANDMARKS_FILENAME, false)
    }

    pub fn face_segmenter(&self) -> Result<SharedSession> {
        self.session(&self.face_segmenter, FACE_SEGMENTER_FILENAME, false)
    }

    pub fn esam3_face_prompt(&self) -> Result<Arc<Esam3Prompt>> {
        self.stored_prompt(&self.esam3_face_prompt, ESAM3_FACE_PROMPT_FILENAME)
    }

    fn stored_prompt(
        &self,
        slot: &Mutex<Option<Arc<Esam3Prompt>>>,
        filename: &str,
    ) -> Result<Arc<Esam3Prompt>> {
        let mut slot = slot.lock().unwrap();
        if let Some(prompt) = slot.as_ref() {
            return Ok(Arc::clone(prompt));
        }
        let bytes = fs::read(self.models_dir.join(filename))?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        let feature_len = ESAM3_PROMPT_TOKENS * ESAM3_EMBED_DIM;
        if values.len() != feature_len + ESAM3_PROMPT_TOKENS {
            return Err(anyhow::anyhow!("Invalid prompt embedding {}", filename));
        }
        let prompt = Arc::new(Esam3Prompt {
            features: Array::from_shape_vec(
                IxDyn(&[ESAM3_PROMPT_TOKENS, 1, ESAM3_EMBED_DIM]),
                values[..feature_len].to_vec(),
            )?,
            padding: Array::from_shape_vec(
                IxDyn(&[1, ESAM3_PROMPT_TOKENS]),
                values[feature_len..].to_vec(),
            )?,
        });
        *slot = Some(Arc::clone(&prompt));
        Ok(prompt)
    }

    pub fn esam3_text_prompt(&self, text: &str) -> Result<Esam3Prompt> {
        let tokenizer = {
            let mut slot = self.clip_tokenizer.lock().unwrap();
            match slot.as_ref() {
                Some(tokenizer) => Arc::clone(tokenizer),
                None => {
                    let tokenizer = Arc::new(
                        Tokenizer::from_file(self.models_dir.join(CLIP_TOKENIZER_FILENAME))
                            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
                    );
                    *slot = Some(Arc::clone(&tokenizer));
                    tokenizer
                }
            }
        };
        let encoding = tokenizer
            .encode(text.trim(), true)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let ids = encoding.get_ids();
        let mut tokens = Array::<i64, _>::zeros((1, ESAM3_PROMPT_TOKENS));
        let kept = ids.len().min(ESAM3_PROMPT_TOKENS);
        for (i, &id) in ids[..kept].iter().enumerate() {
            tokens[[0, i]] = id as i64;
        }
        if let Some(&end) = ids.last()
            && ids.len() > ESAM3_PROMPT_TOKENS
        {
            tokens[[0, ESAM3_PROMPT_TOKENS - 1]] = end as i64;
        }

        let session = self.session(&self.esam3_text_encoder, ESAM3_TEXT_ENCODER_FILENAME, false)?;
        let mut session = session.lock().unwrap();
        let outputs = session.run(ort::inputs!["tokens" => Tensor::from_array(tokens)?])?;
        Ok(Esam3Prompt {
            features: outputs["language_features"]
                .try_extract_array::<f32>()?
                .to_owned(),
            padding: outputs["language_padding"]
                .try_extract_array::<f32>()?
                .to_owned(),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionKind {
    OneShot,
    Persistent,
}

static ENVIRONMENT: OnceCell<Environment> = OnceCell::new();

fn environment() -> ort::Result<&'static Environment> {
    ENVIRONMENT.get_or_try_init(|| {
        let environment = ort::init().with_name("AI").build()?;
        crate::register_exit_handler();
        Ok(environment)
    })
}

pub fn session_builder() -> ort::Result<SessionBuilder> {
    Ok(Session::builder(environment()?)?.with_auto_device(AutoDevicePolicy::PreferCPU)?)
}

#[cfg(target_os = "windows")]
fn high_performance_dml_device_id() -> Option<i32> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory6,
    };

    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let preferred: IDXGIAdapter1 = factory
            .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            .ok()?;
        let luid = preferred.GetDesc1().ok()?.AdapterLuid;
        (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .position(|adapter| {
                adapter
                    .GetDesc1()
                    .is_ok_and(|desc| desc.AdapterLuid == luid)
            })
            .map(|index| index as i32)
    }
}

#[cfg(target_os = "windows")]
fn add_gpu_provider(builder: SessionBuilder) -> ort::Result<SessionBuilder> {
    let directml = ort::ep::DirectML::default()
        .with_device_id(high_performance_dml_device_id().unwrap_or(0))
        .build()
        .error_on_failure();
    Ok(builder.with_execution_providers([directml])?)
}

#[cfg(target_os = "macos")]
fn add_gpu_provider(builder: SessionBuilder) -> ort::Result<SessionBuilder> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat};

    let coreml = ort::ep::CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::All)
        .build()
        .error_on_failure();
    Ok(builder.with_execution_providers([coreml])?)
}

#[cfg(target_os = "linux")]
const WEBGPU_EP: &str = "WebGpuExecutionProvider";

#[cfg(target_os = "linux")]
const WEBGPU_PLUGIN_LIBRARY: &str = "libonnxruntime_providers_webgpu.so";

#[cfg(target_os = "linux")]
fn webgpu_devices(environment: &Environment) -> impl Iterator<Item = ort::device::Device<'_>> {
    environment
        .devices()
        .filter(|device| device.ep().is_ok_and(|ep| ep == WEBGPU_EP))
}

#[cfg(target_os = "linux")]
fn register_webgpu_plugin(environment: &Environment) -> bool {
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .map(|runtime| Path::new(&runtime).with_file_name(WEBGPU_PLUGIN_LIBRARY))
        .unwrap_or_else(|| PathBuf::from(WEBGPU_PLUGIN_LIBRARY));
    let reason = if !path.exists() {
        format!("{} is missing", path.display())
    } else if let Err(e) = environment.register_ep_library(WEBGPU_EP, &path) {
        e.to_string()
    } else if webgpu_devices(environment).next().is_none() {
        "no WebGPU adapter was found".to_string()
    } else {
        log::info!("AI models use WebGPU through {}", path.display());
        return true;
    };
    log::warn!(
        "WebGPU acceleration for AI models is unavailable: {}",
        reason
    );
    false
}

#[cfg(target_os = "linux")]
fn webgpu_device() -> Option<ort::device::Device<'static>> {
    static REGISTERED: OnceCell<bool> = OnceCell::new();
    let environment = environment().ok()?;
    if !*REGISTERED.get_or_init(|| register_webgpu_plugin(environment)) {
        return None;
    }
    webgpu_devices(environment).next()
}

#[cfg(target_os = "linux")]
fn add_gpu_provider(builder: SessionBuilder) -> ort::Result<SessionBuilder> {
    let device = webgpu_device().ok_or_else(|| ort::Error::new("No WebGPU adapter"))?;
    let options = [(
        format!("{}.powerPreference", WEBGPU_EP),
        "high-performance".to_string(),
    )];
    Ok(builder.with_devices([device], Some(&options[..]))?)
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn add_gpu_provider(builder: SessionBuilder) -> ort::Result<SessionBuilder> {
    Ok(builder)
}

#[cfg(target_os = "linux")]
fn gpu_provider_available() -> bool {
    webgpu_device().is_some()
}

#[cfg(not(target_os = "linux"))]
fn gpu_provider_available() -> bool {
    cfg!(any(target_os = "windows", target_os = "macos"))
}

fn gpu_allowed_on_platform() -> bool {
    !cfg!(target_os = "macos")
}

type ModelPatch = fn() -> ort::Result<Model>;

fn i64_initializer(values: &[i64]) -> ort::Result<Tensor<i64>> {
    let mut tensor = Tensor::<i64>::new(&Allocator::default(), [values.len()])?;
    tensor.extract_tensor_mut().1.copy_from_slice(values);
    Ok(tensor)
}

fn create_session(
    model_path: &Path,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
    fixed_dims: &[(&str, i64)],
) -> ort::Result<Session> {
    let mut builder = session_builder()?;
    if use_gpu || kind == SessionKind::OneShot {
        builder = builder.with_memory_pattern(false)?;
    }
    if use_gpu && kind == SessionKind::OneShot {
        builder = builder.with_config_entry("ep.dml.disable_memory_arena", "1")?;
    }
    for &(name, size) in fixed_dims {
        builder = builder.with_dimension_override(name, size)?;
    }
    if use_gpu {
        builder = add_gpu_provider(builder)?;
    }
    let cpu = CPU::default()
        .with_arena_allocator(kind == SessionKind::Persistent)
        .build();
    let mut builder = builder.with_execution_providers([cpu])?;
    match patch {
        Some(patch) => {
            let model = patch()?;
            let mut session = builder.edit_from_file(model_path)?;
            session.apply_model(&model)?;
            session.into_session()
        }
        None => builder.commit_from_file(model_path),
    }
}

fn build_session(
    model_path: &Path,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
) -> Result<Session> {
    build_session_with_dims(model_path, kind, use_gpu, patch, &[])
}

fn build_session_with_dims(
    model_path: &Path,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
    fixed_dims: &[(&str, i64)],
) -> Result<Session> {
    if use_gpu && GPU_STATUS.load(Ordering::Acquire) < GPU_FAILED && gpu_provider_available() {
        match create_session(model_path, kind, true, patch, fixed_dims) {
            Ok(session) => {
                let _ = GPU_STATUS.compare_exchange(
                    GPU_IDLE,
                    GPU_ACTIVE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return Ok(session);
            }
            Err(e) => log::warn!(
                "GPU acceleration unavailable for {}, falling back to CPU: {}",
                model_path.display(),
                e
            ),
        }
    }
    Ok(create_session(model_path, kind, false, patch, fixed_dims)?)
}

pub fn gpu_acceleration_enabled(app_handle: &tauri::AppHandle) -> bool {
    GPU_STATUS.load(Ordering::Acquire) < GPU_FAILED
        && crate::app::settings::load_settings(app_handle.clone())
            .map(|settings| settings.ai_gpu_acceleration)
            .unwrap_or(true)
}

pub fn gpu_inference<T>(result: ort::Result<T>) -> Result<T> {
    result.map_err(|e| {
        if GPU_STATUS
            .compare_exchange(GPU_ACTIVE, GPU_FAILED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            log::warn!(
                "GPU inference failed, using the CPU for AI models from now on: {}",
                e
            );
            PARKED_SESSIONS.lock().unwrap().clear();
        }
        e.into()
    })
}

pub fn reset_ai_sessions(ai_state_mutex: &Mutex<Option<AiState>>) {
    if let Some(ai_state) = ai_state_mutex.lock().unwrap().as_mut() {
        ai_state.release_sessions();
    }
    PARKED_SESSIONS.lock().unwrap().clear();
    GPU_STATUS.store(GPU_IDLE, Ordering::Release);
}

/// Models that have been replaced, as the file names they were saved under and the SHA-256 their
/// CoreML cache is keyed by.
const SUPERSEDED_MODELS: &[(&[&str], &str)] = &[
    // SAM 1 (ViT-B), replaced by SAM 2.1
    (
        &["sam_vit_b_01ec64_encoder.onnx"],
        "16ab73d9c824886f0de2938c19df22fb9ec3deebfd0de58e65177e479213d7d1",
    ),
    (
        &["sam_vit_b_01ec64_decoder.onnx"],
        "85d0d672cf5b7fe763edcde429e5533e62f674af4b15c7d688b7673b0ef00bf7",
    ),
    // U²-Net foreground, replaced by BiRefNet
    (
        &["u2net.onnx"],
        "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
    ),
    // U²-Net sky, replaced by SkyWater-Seg
    (
        &["skyseg_u2net.onnx", "skyseg-u2net.onnx"],
        "ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39",
    ),
    // Depth Anything V2 Small, replaced by Depth Anything 3 Mono-Large
    (
        &["depth_anything_v2_vits.onnx"],
        "d2b11a11c1d4a12b47608fa65a17ee9a4c605b55ee1730c8e3b526304f2562be",
    ),
    // MoGe-2 ViT-S, replaced by MoGe-3 ViT-L
    (
        &["moge-2-vits-normal-onnx.onnx"],
        "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0",
    ),
];

/// Compiled CoreML models live in this folder of the models folder, one subfolder per model hash.
/// It's renamed whenever the way models are handed to CoreML changes, so every model is compiled
/// afresh; the folders in `OLD_COREML_CACHES` are deleted at startup.
const COREML_CACHE: &str = "coreml_cache_v2";

/// `coreml_cache` holds models compiled with MatMul + Add fused, at up to 4.8 GB each.
const OLD_COREML_CACHES: &[&str] = &["coreml_cache"];

/// Frees the disk space taken by models in `SUPERSEDED_MODELS` and by old CoreML caches. Nothing
/// else is touched.
pub fn remove_superseded_models(app_handle: &tauri::AppHandle) {
    if let Ok(data_dir) = app_handle.path().app_data_dir() {
        remove_superseded_models_in(&data_dir.join("models"));
    }
}

fn remove_superseded_models_in(models_dir: &Path) {
    let superseded = SUPERSEDED_MODELS.iter().flat_map(|(filenames, sha256)| {
        filenames
            .iter()
            .map(|filename| models_dir.join(filename))
            .chain([models_dir.join(COREML_CACHE).join(&sha256[..16])])
    });
    let old_caches = OLD_COREML_CACHES.iter().map(|dir| models_dir.join(dir));
    for path in superseded.chain(old_caches) {
        let removed = match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(&path),
            Ok(_) => fs::remove_file(&path),
            Err(_) => continue,
        };
        match removed {
            Ok(()) => log::info!("Removed superseded {}", path.display()),
            Err(e) => log::warn!("Failed to remove {}: {}", path.display(), e),
        }
    }
}

/// Creates a session for one of this fork's models. On macOS, `coreml_units` hands the model to
/// CoreML (GPU or Neural Engine), falling back to CPU if CoreML can't compile it; `None` keeps it
/// on CPU, as do other platforms.
///
/// Only enable CoreML for models verified to run correctly and faster with it. Models that are
/// int8-quantized, split into many CoreML/CPU partitions, or fail inside CoreML at run time
/// (which the load-time fallback can't catch) must stay on CPU.
/// Set `RAPIDRAW_AI_CPU_ONLY=1` to force CPU for every model.
fn build_coreml_or_cpu_session(
    model_path: &Path,
    model_sha256: &str,
    coreml_units: Option<CoreMLComputeUnits>,
    kind: SessionKind,
) -> Result<Session> {
    #[cfg(target_os = "macos")]
    if let Some(units) = coreml_units
        && std::env::var_os("RAPIDRAW_AI_CPU_ONLY").is_none()
    {
        match build_coreml_session(model_path, model_sha256, units) {
            Ok(session) => {
                log::info!("Loaded {} with CoreML ({:?})", model_path.display(), units);
                return Ok(session);
            }
            Err(e) => log::warn!(
                "CoreML failed for {}, falling back to CPU: {}",
                model_path.display(),
                e
            ),
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (model_sha256, coreml_units);

    Ok(create_session(model_path, kind, false, None, &[])?)
}

/// Keyed by the model's hash so updated weights never reuse a stale compiled model.
#[cfg(target_os = "macos")]
fn coreml_cache_dir(model_path: &Path, model_sha256: &str) -> PathBuf {
    model_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(COREML_CACHE)
        .join(&model_sha256[..16])
}

/// A failed build deletes the cache, so the next attempt compiles from scratch instead of
/// reusing a broken one.
#[cfg(target_os = "macos")]
fn build_coreml_session(
    model_path: &Path,
    model_sha256: &str,
    units: CoreMLComputeUnits,
) -> Result<Session> {
    use ort::ep::coreml::ModelFormat;

    let cache_dir = coreml_cache_dir(model_path, model_sha256);
    fs::create_dir_all(&cache_dir)?;

    let coreml = ort::ep::CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(units)
        .with_model_cache_dir(cache_dir.display())
        .build()
        .error_on_failure();

    // ORT fuses MatMul + Add into Gemm, and its CoreML EP passes a Gemm weight to CoreML by
    // transposing it and writing it into the model as text instead of into weight.bin. For a
    // ViT that's gigabytes of cache and minutes of compiling. Unfused, CoreML gets matmul + add
    // with the weights in weight.bin, and the output and speed are identical. (The value is a
    // `;`-separated list.)
    let session = (|| -> ort::Result<Session> {
        session_builder()?
            .with_config_entry(
                "optimization.disable_specified_optimizers",
                "MatMulAddFusion",
            )?
            .with_execution_providers([coreml])?
            .commit_from_file(model_path)
    })();
    match session {
        Ok(session) => {
            remove_coreml_sources(&cache_dir);
            Ok(session)
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&cache_dir);
            Err(e.into())
        }
    }
}

/// ORT keeps the CoreML model it wrote (`Manifest.json`, `Data`) next to the compiled copy it
/// runs (`compiled_model.mlmodelc`), and once the compiled copy exists it never reads the source
/// again, so deleting it halves the cache. `model` itself must stay: it's how ORT tells the
/// model is cached.
#[cfg(target_os = "macos")]
fn remove_coreml_sources(cache_dir: &Path) {
    let partitions = fs::read_dir(cache_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|model| fs::read_dir(model.path()).ok())
        .flatten()
        .flatten();
    for partition in partitions {
        let package = partition.path().join("model");
        if !package.join("compiled_model.mlmodelc").is_dir() {
            continue;
        }
        for source in ["Manifest.json", "Data", "tmp"] {
            let path = package.join(source);
            let _ = match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(&path),
                Ok(_) => fs::remove_file(&path),
                Err(_) => continue,
            };
        }
    }
}

/// Like `build_coreml_or_cpu_session`, for big models CoreML takes several seconds to prepare on first load
/// (and again whenever macOS drops its cache). Returns a CPU session at once and swaps in the
/// CoreML one when it's ready, so nothing waits on the compile.
fn build_session_upgrading(
    model_path: &Path,
    model_sha256: &str,
    coreml_units: Option<CoreMLComputeUnits>,
) -> Result<Arc<Mutex<Session>>> {
    let session = Arc::new(Mutex::new(create_session(
        model_path,
        SessionKind::Persistent,
        false,
        None,
        &[],
    )?));

    #[cfg(target_os = "macos")]
    if let Some(coreml_units) = coreml_units
        && std::env::var_os("RAPIDRAW_AI_CPU_ONLY").is_none()
    {
        let target = Arc::downgrade(&session);
        let path = model_path.to_path_buf();
        let sha = model_sha256.to_string();
        std::thread::spawn(
            move || match build_coreml_session(&path, &sha, coreml_units) {
                Ok(coreml) => {
                    if let Some(target) = target.upgrade() {
                        *target.lock().unwrap() = coreml;
                        log::info!("Switched {} to CoreML ({:?})", path.display(), coreml_units);
                    }
                }
                Err(e) => {
                    log::warn!(
                        "CoreML failed for {}, staying on CPU: {}",
                        path.display(),
                        e
                    );
                }
            },
        );
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (model_sha256, coreml_units);

    Ok(session)
}

/// The CoreML compute units this fork's models run with on macOS, unless GPU acceleration is
/// turned off in the settings.
fn coreml_units(app_handle: &tauri::AppHandle) -> Option<CoreMLComputeUnits> {
    gpu_acceleration_enabled(app_handle).then_some(CoreMLComputeUnits::CPUAndGPU)
}

/// SigLIP 2 image and text towers for natural-language search.
pub struct SearchModels {
    /// Starts on CPU while CoreML compiles the model for the first time, then swaps to CoreML.
    pub vision: Arc<Mutex<Session>>,
    pub text: Mutex<Session>,
    pub tokenizer: Tokenizer,
}

pub struct ClipModels {
    pub model: Mutex<Session>,
    pub tokenizer: Tokenizer,
}

fn get_models_dir(app_handle: &tauri::AppHandle) -> Result<PathBuf> {
    let models_dir = app_handle.path().app_data_dir()?.join("models");
    if !models_dir.exists() {
        fs::create_dir_all(&models_dir)?;
    }
    Ok(models_dir)
}

type Cancelled<'a> = &'a (dyn Fn() -> bool + Sync);

async fn download_model(
    app_handle: &tauri::AppHandle,
    asset: &ModelAsset,
    dest: &Path,
    cancelled: Cancelled<'_>,
) -> Result<()> {
    let parent = dest.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot determine parent directory for downloaded asset {}",
            dest.display()
        )
    })?;
    fs::create_dir_all(parent)?;
    let file_name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid downloaded asset path {}", dest.display()))?;
    let tmp_path = dest.with_file_name(format!(".{}.download", file_name));

    let written = async {
        let mut response = reqwest::get(asset.url).await?.error_for_status()?;
        let total = response.content_length().unwrap_or(0);
        let mut file = fs::File::create(&tmp_path)?;
        let mut written = 0u64;
        let mut last_progress = Instant::now();
        let report = |current: u64| {
            let _ = app_handle.emit(
                "ai-model-download-progress",
                serde_json::json!({ "name": asset.name, "current": current, "total": total }),
            );
        };
        while let Some(chunk) = response.chunk().await? {
            if cancelled() {
                anyhow::bail!("Download cancelled");
            }
            file.write_all(&chunk)?;
            written += chunk.len() as u64;
            if total > 0 && last_progress.elapsed() >= Duration::from_millis(200) {
                last_progress = Instant::now();
                report(written);
            }
        }
        if total > 0 {
            report(written);
        }
        file.sync_all()?;
        anyhow::Ok(written)
    }
    .await;
    let written = written.inspect_err(|_| {
        let _ = fs::remove_file(&tmp_path);
    })?;
    if written == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Err(anyhow::anyhow!(
            "Downloaded asset for {} was empty",
            dest.display()
        ));
    }

    fs::rename(&tmp_path, dest).or_else(|rename_error| -> std::io::Result<()> {
        if dest.exists() {
            fs::remove_file(dest)?;
            fs::rename(&tmp_path, dest)?;
            Ok(())
        } else {
            Err(rename_error)
        }
    })?;
    Ok(())
}

fn verify_sha256(path: &Path, expected_hash: &str) -> Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 8192];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let hash = hasher.finalize();
    let hex_hash = hex::encode(hash);
    Ok(hex_hash == expected_hash)
}

async fn download_and_verify_model(
    app_handle: &tauri::AppHandle,
    models_dir: &Path,
    asset: &ModelAsset,
) -> Result<()> {
    download_and_verify_model_until(app_handle, models_dir, asset, &|| false).await
}

async fn download_and_verify_model_until(
    app_handle: &tauri::AppHandle,
    models_dir: &Path,
    asset: &ModelAsset,
    cancelled: Cancelled<'_>,
) -> Result<()> {
    let dest_path = models_dir.join(asset.filename);
    let is_valid = match asset.sha256 {
        Some(expected_hash) => verify_sha256(&dest_path, expected_hash)?,
        None => dest_path.exists(),
    };

    if !is_valid {
        if dest_path.exists() {
            println!("Model {} has incorrect hash. Re-downloading.", asset.name);
            fs::remove_file(&dest_path)?;
        }
        let _ = app_handle.emit("ai-model-download-start", asset.name);
        let download_result = async {
            download_model(app_handle, asset, &dest_path, cancelled).await?;
            if let Some(expected_hash) = asset.sha256
                && !verify_sha256(&dest_path, expected_hash)?
            {
                return Err(anyhow::anyhow!(
                    "Failed to verify model {} after download. Hash mismatch.",
                    asset.name
                ));
            }
            Ok(())
        }
        .await;
        let _ = app_handle.emit(
            "ai-model-download-finish",
            serde_json::json!({
                "name": asset.name,
                "error": download_result.as_ref().err().map(|e| e.to_string()),
                "cancelled": download_result.is_err() && cancelled(),
            }),
        );
        download_result?;
    }
    Ok(())
}

pub async fn get_or_init_ai_models(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
    model: AiMaskModel,
) -> Result<Arc<AiModels>> {
    let is_downloaded = |models: &AiModels| models.downloaded.lock().unwrap().contains(&model);

    if let Some(models) = cached_ai_state(ai_state_mutex, |state| state.models.clone())
        && is_downloaded(&models)
    {
        return Ok(models);
    }

    let _guard = ai_init_lock.lock().await;

    let models = match cached_ai_state(ai_state_mutex, |state| state.models.clone()) {
        Some(models) => models,
        None => {
            let models = Arc::new(AiModels {
                models_dir: get_models_dir(app_handle)?,
                use_gpu: gpu_acceleration_enabled(app_handle),
                downloaded: Mutex::new(HashSet::new()),
                sam_encoder: Mutex::new(None),
                sam_decoder: Mutex::new(None),
                birefnet: Mutex::new(None),
                sky: Mutex::new(None),
                esam3_image_encoder: Mutex::new(None),
                esam3_decoder: Mutex::new(None),
                esam3_text_encoder: Mutex::new(None),
                esam3_face_prompt: Mutex::new(None),
                clip_tokenizer: Mutex::new(None),
                face_landmarks: Mutex::new(None),
                face_segmenter: Mutex::new(None),
                depth_anything: Mutex::new(None),
            });
            ai_state_mutex
                .lock()
                .unwrap()
                .get_or_insert_with(AiState::default)
                .models = Some(models.clone());
            models
        }
    };

    if !is_downloaded(&models) {
        for asset in model.assets() {
            download_and_verify_model(app_handle, &models.models_dir, asset).await?;
        }
        models.downloaded.lock().unwrap().insert(model);
    }

    Ok(models)
}

const SPEECH_DIR: &str = "parakeet-tdt-0.6b-v3";

const SPEECH_ASSETS: [ModelAsset; 4] = [
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/vocab.txt",
        url: "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/vocab.txt?download=true",
        sha256: Some("d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
        name: "Speech Recognition",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/nemo128.onnx",
        url: "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/nemo128.onnx?download=true",
        sha256: Some("a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f"),
        name: "Speech Recognition",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/decoder_joint-model.int8.onnx",
        url: "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/decoder_joint-model.int8.onnx?download=true",
        sha256: Some("eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70"),
        name: "Speech Recognition",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/encoder-model.int8.onnx",
        url: "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/encoder-model.int8.onnx?download=true",
        sha256: Some("6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09"),
        name: "Speech Recognition",
    },
];

static SPEECH_DOWNLOAD: TokioMutex<bool> = TokioMutex::const_new(false);

pub fn speech_model_downloaded(app_handle: &tauri::AppHandle) -> bool {
    get_models_dir(app_handle).is_ok_and(|models_dir| {
        SPEECH_ASSETS
            .iter()
            .all(|asset| models_dir.join(asset.filename).exists())
    })
}

pub async fn get_or_download_speech_model(
    app_handle: &tauri::AppHandle,
    cancelled: Cancelled<'_>,
) -> Result<PathBuf> {
    let models_dir = get_models_dir(app_handle)?;
    let mut verified = SPEECH_DOWNLOAD.lock().await;
    if !*verified {
        for asset in &SPEECH_ASSETS {
            download_and_verify_model_until(app_handle, &models_dir, asset, cancelled).await?;
        }
        *verified = true;
    }
    Ok(models_dir.join(SPEECH_DIR))
}

pub async fn get_or_init_denoise_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(denoise_model) =
        cached_ai_state(ai_state_mutex, |state| state.denoise_model.clone())
    {
        return Ok(denoise_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(denoise_model) =
        cached_ai_state(ai_state_mutex, |state| state.denoise_model.clone())
    {
        return Ok(denoise_model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &DENOISE_ASSET).await?;

    let model_path = models_dir.join(DENOISE_FILENAME);
    // On macOS it runs with CoreML, compiled and cached as this fork's models are.
    let session = if cfg!(target_os = "macos") {
        build_coreml_or_cpu_session(
            &model_path,
            DENOISE_SHA256,
            coreml_units(app_handle),
            SessionKind::Persistent,
        )?
    } else {
        build_session(
            &model_path,
            SessionKind::Persistent,
            gpu_acceleration_enabled(app_handle),
            Some(denoise_crop_as_slice),
        )?
    };
    let denoise_model = Arc::new(Mutex::new(session));

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .denoise_model = Some(denoise_model.clone());

    Ok(denoise_model)
}

pub async fn get_or_init_raw_denoise_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(model) = cached_ai_state(ai_state_mutex, |state| state.raw_denoise_model.clone()) {
        return Ok(model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(model) = cached_ai_state(ai_state_mutex, |state| state.raw_denoise_model.clone()) {
        return Ok(model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &RAWNIND_ASSET).await?;

    let session = build_coreml_or_cpu_session(
        &models_dir.join(RAWNIND_FILENAME),
        RAWNIND_SHA256,
        coreml_units(app_handle),
        SessionKind::Persistent,
    )?;
    let model = Arc::new(Mutex::new(session));

    crate::register_exit_handler();

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .raw_denoise_model = Some(model.clone());

    Ok(model)
}

pub async fn get_or_init_raw_bayer_denoise_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(model) = cached_ai_state(ai_state_mutex, |state| {
        state.raw_bayer_denoise_model.clone()
    }) {
        return Ok(model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(model) = cached_ai_state(ai_state_mutex, |state| {
        state.raw_bayer_denoise_model.clone()
    }) {
        return Ok(model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &RAWNIND_BAYER_ASSET).await?;

    let session = build_coreml_or_cpu_session(
        &models_dir.join(RAWNIND_BAYER_FILENAME),
        RAWNIND_BAYER_SHA256,
        coreml_units(app_handle),
        SessionKind::Persistent,
    )?;
    let model = Arc::new(Mutex::new(session));

    crate::register_exit_handler();

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .raw_bayer_denoise_model = Some(model.clone());

    Ok(model)
}

pub async fn get_or_init_upscale_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(upscale_model) =
        cached_ai_state(ai_state_mutex, |state| state.upscale_model.clone())
    {
        return Ok(upscale_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(upscale_model) =
        cached_ai_state(ai_state_mutex, |state| state.upscale_model.clone())
    {
        return Ok(upscale_model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &UPSCALE_ASSET).await?;

    let tile = crate::ai::tiling::UPSCALE_TILE_SIZE as i64;
    let session = build_session_with_dims(
        &models_dir.join(UPSCALE_FILENAME),
        SessionKind::Persistent,
        gpu_acceleration_enabled(app_handle),
        None,
        &UPSCALE_SPATIAL_DIMS.map(|dim| (dim, tile)),
    )?;
    let upscale_model = Arc::new(Mutex::new(session));

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .upscale_model = Some(upscale_model.clone());

    Ok(upscale_model)
}

/// RealPLKSR, for AI upscaling on export.
pub async fn get_or_init_realplksr_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(model) = cached_ai_state(ai_state_mutex, |state| state.realplksr_model.clone()) {
        return Ok(model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(model) = cached_ai_state(ai_state_mutex, |state| state.realplksr_model.clone()) {
        return Ok(model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &REALPLKSR_ASSET).await?;

    let session = build_coreml_or_cpu_session(
        &models_dir.join(REALPLKSR_FILENAME),
        REALPLKSR_SHA256,
        coreml_units(app_handle),
        SessionKind::Persistent,
    )?;
    let model = Arc::new(Mutex::new(session));

    crate::register_exit_handler();

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .realplksr_model = Some(model.clone());

    Ok(model)
}

pub async fn get_or_init_clip_models(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<ClipModels>> {
    if let Some(clip_models) = cached_ai_state(ai_state_mutex, |state| state.clip_models.clone()) {
        return Ok(clip_models);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(clip_models) = cached_ai_state(ai_state_mutex, |state| state.clip_models.clone()) {
        return Ok(clip_models);
    }

    let models_dir = get_models_dir(app_handle)?;

    download_and_verify_model(app_handle, &models_dir, &CLIP_MODEL_ASSET).await?;
    download_and_verify_model(app_handle, &models_dir, &CLIP_TOKENIZER_ASSET).await?;
    let clip_tokenizer_path = models_dir.join(CLIP_TOKENIZER_FILENAME);

    let clip_model_path = models_dir.join(CLIP_MODEL_FILENAME);
    let model = Mutex::new(build_session(
        &clip_model_path,
        SessionKind::Persistent,
        gpu_allowed_on_platform() && gpu_acceleration_enabled(app_handle),
        None,
    )?);
    let tokenizer =
        Tokenizer::from_file(clip_tokenizer_path).map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let clip_models = Arc::new(ClipModels { model, tokenizer });

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .clip_models = Some(clip_models.clone());

    Ok(clip_models)
}

pub async fn get_or_init_search_models(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<SearchModels>> {
    if let Some(search_models) =
        cached_ai_state(ai_state_mutex, |state| state.search_models.clone())
    {
        return Ok(search_models);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(search_models) =
        cached_ai_state(ai_state_mutex, |state| state.search_models.clone())
    {
        return Ok(search_models);
    }

    let models_dir = get_models_dir(app_handle)?;
    for asset in [
        &SEARCH_VISION_ASSET,
        &SEARCH_TEXT_ASSET,
        &SEARCH_TOKENIZER_ASSET,
    ] {
        download_and_verify_model(app_handle, &models_dir, asset).await?;
    }

    let vision = build_session_upgrading(
        &models_dir.join(SEARCH_VISION_FILENAME),
        SEARCH_VISION_SHA256,
        coreml_units(app_handle),
    )?;
    // int8: stays on CPU, where a short query takes ~15 ms.
    let text = Mutex::new(build_coreml_or_cpu_session(
        &models_dir.join(SEARCH_TEXT_FILENAME),
        SEARCH_TEXT_SHA256,
        None,
        SessionKind::Persistent,
    )?);
    let tokenizer = Tokenizer::from_file(models_dir.join(SEARCH_TOKENIZER_FILENAME))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    crate::register_exit_handler();

    let search_models = Arc::new(SearchModels {
        vision,
        text,
        tokenizer,
    });

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .search_models = Some(search_models.clone());

    Ok(search_models)
}

pub async fn get_or_init_lama_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<Mutex<Session>>> {
    if let Some(lama_model) = cached_ai_state(ai_state_mutex, |state| state.lama_model.clone()) {
        return Ok(lama_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(lama_model) = cached_ai_state(ai_state_mutex, |state| state.lama_model.clone()) {
        return Ok(lama_model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &LAMA_ASSET).await?;

    let model_path = models_dir.join(LAMA_FILENAME);
    let session = build_session(&model_path, SessionKind::OneShot, false, None)?;
    let lama_model = Arc::new(Mutex::new(session));

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .lama_model = Some(lama_model.clone());

    Ok(lama_model)
}

/// MoGe-3 for Relight. Sessions load when a photo needs them, and only one is kept, as each holds
/// about 2 GB: switching between landscape and portrait photos reloads the compiled CoreML model,
/// which takes under a second.
pub struct NormalModel {
    models_dir: PathBuf,
    /// Whether the fixed graphs may run with CoreML (GPU acceleration is on).
    use_coreml: bool,
    /// The session, and the index in NORMAL_FIXED of the graph it runs (`None`: any-size model).
    loaded: Mutex<Option<(Option<usize>, Session)>>,
    /// Fixed graphs that couldn't be downloaded or compiled; their photos use the CPU model.
    unavailable: [AtomicBool; NORMAL_FIXED.len()],
}

impl NormalModel {
    /// The fixed graph to run a `width` x `height` photo through, if CoreML can.
    pub(crate) fn fixed_graph_for(&self, width: u32, height: u32) -> Option<usize> {
        if !cfg!(target_os = "macos")
            || !self.use_coreml
            || std::env::var_os("RAPIDRAW_AI_CPU_ONLY").is_some()
        {
            return None;
        }
        fixed_normal_graph(width, height).filter(|&i| !self.unavailable[i].load(Ordering::Relaxed))
    }

    /// Runs `f` with the session for `graph`, loading it in place of the last one if needed. If
    /// CoreML can't compile a fixed graph, the any-size model runs instead, then and from then on.
    pub(crate) fn run<R>(
        &self,
        graph: Option<usize>,
        f: impl FnOnce(Option<&FixedNormalGraph>, &mut Session) -> Result<R>,
    ) -> Result<R> {
        let mut loaded = self.loaded.lock().unwrap();
        if loaded.as_ref().map(|(g, _)| *g) != Some(graph) {
            // Free the old session before the new one loads.
            *loaded = None;
            *loaded = Some(self.load(graph)?);
        }
        let (graph, session) = loaded.as_mut().unwrap();
        f(graph.map(|i| &NORMAL_FIXED[i]), session)
    }

    fn load(&self, graph: Option<usize>) -> Result<(Option<usize>, Session)> {
        #[cfg(target_os = "macos")]
        if let Some(index) = graph {
            let path = self.models_dir.join(NORMAL_FIXED[index].filename);
            match build_coreml_session(
                &path,
                NORMAL_FIXED[index].sha256,
                CoreMLComputeUnits::CPUAndGPU,
            ) {
                Ok(session) => {
                    log::info!("Loaded {} with CoreML", path.display());
                    return Ok((graph, session));
                }
                Err(e) => {
                    log::warn!(
                        "CoreML failed for {}, using the CPU model: {}",
                        path.display(),
                        e
                    );
                    self.unavailable[index].store(true, Ordering::Relaxed);
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = graph;

        let session = create_session(
            &self.models_dir.join(NORMAL_FILENAME),
            SessionKind::OneShot,
            false,
            None,
            &[],
        )?;
        Ok((None, session))
    }
}

/// Index of the fixed graph closest to a `width` x `height` photo's aspect ratio, if it's within
/// NORMAL_MAX_STRETCH of it.
fn fixed_normal_graph(width: u32, height: u32) -> Option<usize> {
    let aspect = width as f32 / height.max(1) as f32;
    NORMAL_FIXED
        .iter()
        .map(|g| {
            let graph_aspect = g.width as f32 / g.height as f32;
            (aspect / graph_aspect).max(graph_aspect / aspect)
        })
        .enumerate()
        .filter(|&(_, stretch)| stretch <= NORMAL_MAX_STRETCH)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| index)
}

pub async fn get_or_init_normal_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<NormalModel>> {
    if let Some(normal_model) = cached_ai_state(ai_state_mutex, |state| state.normal_model.clone())
    {
        return Ok(normal_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(normal_model) = cached_ai_state(ai_state_mutex, |state| state.normal_model.clone())
    {
        return Ok(normal_model);
    }

    let models_dir = get_models_dir(app_handle)?;
    download_and_verify_model(app_handle, &models_dir, &NORMAL_ASSET).await?;

    // The fixed graphs are only for CoreML. Without them, photos use the CPU model.
    let use_coreml = coreml_units(app_handle).is_some();
    let unavailable = std::array::from_fn(|_| AtomicBool::new(!cfg!(target_os = "macos")));
    if cfg!(target_os = "macos") && use_coreml {
        for (fixed, unavailable) in NORMAL_FIXED.iter().zip(&unavailable) {
            let asset = ModelAsset {
                filename: fixed.filename,
                url: fixed.url,
                sha256: Some(fixed.sha256),
                name: NORMAL_ASSET.name,
            };
            if let Err(e) = download_and_verify_model(app_handle, &models_dir, &asset).await {
                log::warn!(
                    "Couldn't get {}, using the CPU model: {}",
                    fixed.filename,
                    e
                );
                unavailable.store(true, Ordering::Relaxed);
            }
        }
    }

    let normal_model = Arc::new(NormalModel {
        models_dir,
        use_coreml,
        loaded: Mutex::new(None),
        unavailable,
    });

    crate::register_exit_handler();

    ai_state_mutex
        .lock()
        .unwrap()
        .get_or_insert_with(AiState::default)
        .normal_model = Some(normal_model.clone());

    Ok(normal_model)
}

/// The any-size MoGe-3 model on its own session, for video normal maps.
async fn normal_model_stream(
    app_handle: &tauri::AppHandle,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Session> {
    let models_dir = get_models_dir(app_handle)?;
    {
        let _guard = ai_init_lock.lock().await;
        download_and_verify_model(app_handle, &models_dir, &NORMAL_ASSET).await?;
    }
    build_session(
        &models_dir.join(NORMAL_FILENAME),
        SessionKind::Persistent,
        gpu_allowed_on_platform() && gpu_acceleration_enabled(app_handle),
        None,
    )
}

pub async fn effect_map_session(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
    kind: EffectMapKind,
) -> Result<Session> {
    let parked = {
        let mut parked = PARKED_SESSIONS.lock().unwrap();
        parked
            .iter()
            .position(|(parked, ..)| *parked == kind)
            .map(|index| parked.swap_remove(index).1)
    };
    if let Some(session) = parked {
        return Ok(session);
    }
    match kind {
        EffectMapKind::Depth => {
            get_or_init_ai_models(app_handle, ai_state_mutex, ai_init_lock, AiMaskModel::Depth)
                .await?
                .depth_anything_stream()
        }
        EffectMapKind::Normal => normal_model_stream(app_handle, ai_init_lock).await,
    }
}

pub fn park_effect_map_session(kind: EffectMapKind, session: Session) {
    let mut parked = PARKED_SESSIONS.lock().unwrap();
    parked.push((kind, session, Instant::now()));
    if !REAPING_SESSIONS.swap(true, Ordering::Relaxed) {
        std::thread::spawn(reap_parked_sessions);
    }
}

fn reap_parked_sessions() {
    loop {
        std::thread::sleep(PARKED_SESSION_IDLE);
        let mut parked = PARKED_SESSIONS.lock().unwrap();
        parked.retain(|(.., since)| since.elapsed() < PARKED_SESSION_IDLE);
        if parked.is_empty() {
            REAPING_SESSIONS.store(false, Ordering::Relaxed);
            return;
        }
    }
}

const ESAM3_PROMPT_TOKENS: usize = 16;

const ESAM3_EMBED_DIM: usize = 256;

pub struct Esam3Prompt {
    pub features: Array<f32, IxDyn>,
    pub padding: Array<f32, IxDyn>,
}

#[derive(Default)]
pub struct AiState {
    pub models: Option<Arc<AiModels>>,
    pub denoise_model: Option<Arc<Mutex<Session>>>,
    pub raw_denoise_model: Option<Arc<Mutex<Session>>>,
    pub raw_bayer_denoise_model: Option<Arc<Mutex<Session>>>,
    pub upscale_model: Option<Arc<Mutex<Session>>>,
    pub realplksr_model: Option<Arc<Mutex<Session>>>,
    pub clip_models: Option<Arc<ClipModels>>,
    pub search_models: Option<Arc<SearchModels>>,
    pub lama_model: Option<Arc<Mutex<Session>>>,
    pub normal_model: Option<Arc<NormalModel>>,
    pub embeddings: Option<ImageEmbeddings>,
    pub esam3_features: Option<Arc<Esam3Features>>,
    pub face_analysis: Option<Arc<FaceAnalysis>>,
    pub depth_map: Option<CachedDepthMap>,
}

impl AiState {
    pub fn release_sessions(&mut self) {
        self.models = None;
        self.denoise_model = None;
        self.raw_denoise_model = None;
        self.raw_bayer_denoise_model = None;
        self.upscale_model = None;
        self.realplksr_model = None;
        self.clip_models = None;
        self.search_models = None;
        self.lama_model = None;
    }
}

fn cached_ai_state<T>(
    ai_state_mutex: &Mutex<Option<AiState>>,
    get: impl Fn(&AiState) -> Option<T>,
) -> Option<T> {
    let mut ai_state = ai_state_mutex.lock().unwrap();
    if GPU_STATUS
        .compare_exchange(
            GPU_FAILED,
            GPU_DISABLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
        && let Some(ai_state) = ai_state.as_mut()
    {
        ai_state.release_sessions();
    }
    ai_state.as_ref().and_then(get)
}

pub const DENOISE_OUTPUT: &str = "denoised";

fn denoise_crop_as_slice() -> ort::Result<Model> {
    let output_type = ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape: Shape::new([1, 3, -1, -1]),
        dimension_symbols: SymbolicDimensions::empty(4),
    };

    let mut graph = Graph::new()?;
    graph.add_initializer("crop_starts", i64_initializer(&[2, 2])?, false)?;
    graph.add_initializer("crop_ends", i64_initializer(&[-2, -2])?, false)?;
    graph.add_initializer("crop_axes", i64_initializer(&[2, 3])?, false)?;
    graph.add_node(Node::new(
        "Slice",
        ONNX_DOMAIN,
        "crop_slice",
        ["conv2d_9", "crop_starts", "crop_ends", "crop_axes"],
        [DENOISE_OUTPUT],
        [],
    )?)?;
    graph.set_outputs([Outlet::new(DENOISE_OUTPUT, output_type)])?;

    let mut model = Model::new([Opset::new(ONNX_DOMAIN, 18)?])?;
    model.set_graph(graph)?;
    Ok(model)
}

#[cfg(test)]
mod model_cache_tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rapidraw-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn startup_removes_superseded_models_and_old_coreml_caches_only() {
        let models = scratch_dir("superseded-test");
        let (old_filenames, old_sha256) = SUPERSEDED_MODELS[0];
        let old_cache = models.join(COREML_CACHE).join(&old_sha256[..16]);
        let current_cache = models.join(COREML_CACHE).join(&DEPTH_SHA256[..16]);
        let unfixed_cache = models.join(OLD_COREML_CACHES[0]).join(&DEPTH_SHA256[..16]);
        for dir in [&old_cache, &current_cache, &unfixed_cache] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(models.join(old_filenames[0]), b"old").unwrap();
        fs::write(models.join(DEPTH_FILENAME), b"current").unwrap();

        remove_superseded_models_in(&models);

        assert!(!models.join(old_filenames[0]).exists());
        assert!(!old_cache.exists());
        assert!(!models.join(OLD_COREML_CACHES[0]).exists());
        assert!(models.join(DEPTH_FILENAME).exists());
        assert!(current_cache.exists());
        fs::remove_dir_all(&models).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn only_compiled_coreml_models_lose_their_source() {
        let cache = scratch_dir("coreml-sources-test");
        let compiled = cache.join("123/0_dynamic_mlprogram/model");
        let uncompiled = cache.join("123/1_dynamic_mlprogram/model");
        for package in [&compiled, &uncompiled] {
            fs::create_dir_all(package.join("Data/com.microsoft.OnnxRuntime/weights")).unwrap();
            fs::write(package.join("Manifest.json"), b"{}").unwrap();
        }
        fs::create_dir_all(compiled.join("compiled_model.mlmodelc/weights")).unwrap();
        fs::write(cache.join("123/model.txt"), b"model path").unwrap();

        remove_coreml_sources(&cache);

        assert!(!compiled.join("Data").exists());
        assert!(!compiled.join("Manifest.json").exists());
        assert!(compiled.join("compiled_model.mlmodelc/weights").is_dir());
        assert!(
            uncompiled.join("Data").is_dir() && uncompiled.join("Manifest.json").exists(),
            "a model that isn't compiled yet still needs its source"
        );
        assert!(cache.join("123/model.txt").exists());
        fs::remove_dir_all(&cache).unwrap();
    }
}

#[cfg(test)]
mod normal_model_tests {
    use super::*;
    use crate::ai::processing::NormalGeometry;
    use image::RgbaImage;

    #[test]
    fn view_bytes_hold_sizes_then_points_normals_mask_and_texture() {
        let geometry = NormalGeometry {
            width: 2,
            height: 1,
            points: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            normals: vec![0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            mask: vec![1.0, 0.0],
        };
        let texture = RgbaImage::from_raw(1, 1, vec![10, 20, 30, 255]).unwrap();
        let bytes = geometry.to_view_bytes(&texture);

        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let f32_at = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        assert_eq!([u32_at(0), u32_at(4), u32_at(8), u32_at(12)], [2, 1, 1, 1]);
        assert_eq!(f32_at(16), 1.0);
        assert_eq!(f32_at(16 + 5 * 4), 6.0);
        assert_eq!(f32_at(16 + 8 * 4), -1.0);
        assert_eq!(&bytes[64..66], &[255, 0]);
        assert_eq!(&bytes[66..], &[10, 20, 30, 255]);
    }

    #[test]
    fn photos_use_the_fixed_graph_of_their_orientation_within_the_stretch_limit() {
        let (landscape, portrait) = (Some(0), Some(1));
        assert_eq!(NORMAL_FIXED[0].width, 768);
        assert_eq!(NORMAL_FIXED[1].height, 768);
        for (width, height, expected) in [
            (768, 512, landscape),
            (512, 768, portrait),
            (768, 576, landscape), // 4:3
            (576, 768, portrait),
            (768, 432, landscape), // 16:9
            (432, 768, portrait),
            (5000, 4000, landscape), // 5:4, stretched by exactly NORMAL_MAX_STRETCH
            (768, 768, None),
            (768, 384, None), // 2:1
        ] {
            assert_eq!(
                fixed_normal_graph(width, height),
                expected,
                "{width}x{height}"
            );
        }
    }
}
