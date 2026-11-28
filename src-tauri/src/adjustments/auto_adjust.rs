use crate::app::state::AppState;
use crate::render::options::resolve_render_options_from_handle;
use serde::Deserialize;
use tauri::Manager;

/// How strongly auto adjust applies its corrections.
#[derive(Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AutoAdjustMode {
    Subtle,
    #[default]
    Normal,
    Strong,
}

#[tauri::command]
pub async fn calculate_auto_adjustments(
    js_adjustments: serde_json::Value,
    mode: Option<AutoAdjustMode>,
    app_handle: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<AppState>();
        let loaded_image = state
            .original_image
            .lock()
            .unwrap()
            .clone()
            .ok_or("No image loaded for auto adjustments")?;
        let context = crate::render::gpu::context::get_or_init_gpu_context(&state, &app_handle)?;

        let proxy = crate::auto_enhance::proxy_from_image(&loaded_image.image, &js_adjustments);
        crate::auto_enhance::compute_auto_adjustments(
            &context,
            &state,
            proxy,
            &js_adjustments,
            loaded_image.is_raw,
            loaded_image.as_shot,
            resolve_render_options_from_handle(&app_handle, loaded_image.is_raw),
            crate::auto_enhance::proxy_cache_key(&loaded_image.path),
            mode.unwrap_or_default(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}
