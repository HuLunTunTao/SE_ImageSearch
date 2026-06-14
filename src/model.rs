use image::RgbImage;
use image::imageops::FilterType;
use std::path::Path;
use tract_onnx::prelude::*;

pub(crate) type RunnableModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Clone, Copy)]
pub(crate) enum ModelProfile {
    MobileClipS1,
    MobileNetV2,
}

impl ModelProfile {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "mobileclip-s1" => Ok(Self::MobileClipS1),
            "mobilenetv2" => Ok(Self::MobileNetV2),
            _ => Err(format!("unsupported model.profile: {value}")),
        }
    }

    fn image_size(self) -> usize {
        match self {
            Self::MobileClipS1 => 256,
            Self::MobileNetV2 => 224,
        }
    }
}

pub(crate) fn load_model(path: &Path, profile: ModelProfile) -> TractResult<RunnableModel> {
    let size = profile.image_size();
    let model = tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact([1, 3, size, size]).into())?;
    let model = match profile {
        ModelProfile::MobileClipS1 => model,
        ModelProfile::MobileNetV2 => {
            model.with_output_names(["mobilenetv20_features_pool0_fwd"])?
        }
    };
    model.into_optimized()?.into_runnable()
}

fn preprocess(path: &Path, profile: ModelProfile) -> Result<tract_ndarray::Array4<f32>, String> {
    let image = image::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .to_rgb8();
    preprocess_rgb(image, profile)
}

fn preprocess_bytes(
    bytes: &[u8],
    profile: ModelProfile,
) -> Result<tract_ndarray::Array4<f32>, String> {
    let image = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image bytes: {e}"))?
        .to_rgb8();
    preprocess_rgb(image, profile)
}

fn preprocess_rgb(
    image: RgbImage,
    profile: ModelProfile,
) -> Result<tract_ndarray::Array4<f32>, String> {
    let size = profile.image_size();
    let resized = match profile {
        ModelProfile::MobileClipS1 => {
            let scale = size as f32 / image.width().min(image.height()) as f32;
            let width = (image.width() as f32 * scale).round() as u32;
            let height = (image.height() as f32 * scale).round() as u32;
            let resized = image::imageops::resize(&image, width, height, FilterType::Triangle);
            let left = (width - size as u32) / 2;
            let top = (height - size as u32) / 2;
            image::imageops::crop_imm(&resized, left, top, size as u32, size as u32).to_image()
        }
        ModelProfile::MobileNetV2 => {
            image::imageops::resize(&image, size as u32, size as u32, FilterType::Triangle)
        }
    };
    Ok(tract_ndarray::Array4::from_shape_fn(
        (1, 3, size, size),
        |(_, channel, y, x)| {
            let pixel = resized.get_pixel(x as u32, y as u32)[channel] as f32 / 255.0;
            let (mean, std) = match profile {
                ModelProfile::MobileClipS1 => (0.0, 1.0),
                ModelProfile::MobileNetV2 => (
                    [0.485, 0.456, 0.406][channel],
                    [0.229, 0.224, 0.225][channel],
                ),
            };
            (pixel - mean) / std
        },
    ))
}

pub(crate) fn embed(
    model: &RunnableModel,
    path: &Path,
    profile: ModelProfile,
) -> Result<Vec<f32>, String> {
    let tensor = preprocess(path, profile)?;
    embed_tensor(model, tensor)
}

pub(crate) fn embed_image_bytes(
    model: &RunnableModel,
    bytes: &[u8],
    profile: ModelProfile,
) -> Result<Vec<f32>, String> {
    let tensor = preprocess_bytes(bytes, profile)?;
    embed_tensor(model, tensor)
}

fn embed_tensor(
    model: &RunnableModel,
    tensor: tract_ndarray::Array4<f32>,
) -> Result<Vec<f32>, String> {
    let result = model
        .run(tvec!(tensor.into_tensor().into()))
        .map_err(|e| e.to_string())?;
    let mut values: Vec<f32> = result[0]
        .to_array_view::<f32>()
        .map_err(|e| e.to_string())?
        .iter()
        .copied()
        .collect();
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut values {
            *value /= norm;
        }
    }
    Ok(values)
}

pub(crate) fn vector_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}
