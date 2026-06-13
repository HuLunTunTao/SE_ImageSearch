use image::imageops::FilterType;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tract_onnx::prelude::*;

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AppConfig {
    #[serde(default)]
    app: AppSection,
    model: ModelSection,
    #[serde(default)]
    benchmark: BenchmarkSection,
    #[serde(default)]
    database: DatabaseSection,
    #[serde(default)]
    image: ImageSection,
    #[serde(default)]
    search: SearchSection,
    #[serde(default)]
    worker: WorkerSection,
    #[serde(default)]
    logger: LoggerSection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AppSection {
    #[serde(default = "default_env")]
    env: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelSection {
    name: String,
    profile: String,
    model_path: PathBuf,
    #[serde(default)]
    expected_sha256: Option<String>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BenchmarkSection {
    dataset_root: PathBuf,
    #[serde(default = "default_label_file")]
    label_file: PathBuf,
    #[serde(default = "default_max_classes")]
    max_classes: usize,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DatabaseSection {
    #[serde(default)]
    url: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageSection {
    #[serde(default = "default_image_max_bytes")]
    max_bytes: usize,
    #[serde(default = "default_allowed_mimes")]
    allowed_mimes: Vec<String>,
    #[serde(default)]
    storage: ImageStorageSection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageStorageSection {
    #[serde(default = "default_storage_provider")]
    provider: String,
    #[serde(default)]
    cos: CosSection,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CosSection {
    #[serde(default)]
    bucket: String,
    #[serde(default)]
    region: String,
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    public_base_url: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchSection {
    #[serde(default = "default_top_k")]
    top_k: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkerSection {
    #[serde(default = "default_temp_dir")]
    temp_dir: PathBuf,
    #[serde(default = "default_one")]
    inference_concurrency: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoggerSection {
    #[serde(default = "default_log_level")]
    level: String,
}

impl Default for AppSection {
    fn default() -> Self {
        Self { env: default_env() }
    }
}

impl Default for BenchmarkSection {
    fn default() -> Self {
        Self {
            dataset_root: PathBuf::from("data/Stanford_Online_Products"),
            label_file: default_label_file(),
            max_classes: default_max_classes(),
        }
    }
}

impl Default for ImageSection {
    fn default() -> Self {
        Self {
            max_bytes: default_image_max_bytes(),
            allowed_mimes: default_allowed_mimes(),
            storage: ImageStorageSection::default(),
        }
    }
}

impl Default for ImageStorageSection {
    fn default() -> Self {
        Self {
            provider: default_storage_provider(),
            cos: CosSection::default(),
        }
    }
}

impl Default for SearchSection {
    fn default() -> Self {
        Self {
            top_k: default_top_k(),
        }
    }
}

impl Default for WorkerSection {
    fn default() -> Self {
        Self {
            temp_dir: default_temp_dir(),
            inference_concurrency: default_one(),
        }
    }
}

impl Default for LoggerSection {
    fn default() -> Self {
        Self {
            level: default_log_level(),
        }
    }
}

fn default_env() -> String {
    "development".to_string()
}

fn default_label_file() -> PathBuf {
    PathBuf::from("Ebay_test.txt")
}

fn default_max_classes() -> usize {
    1000
}

fn default_image_max_bytes() -> usize {
    2 * 1024 * 1024
}

fn default_allowed_mimes() -> Vec<String> {
    ["image/jpeg", "image/png", "image/webp", "image/gif"]
        .into_iter()
        .map(str::to_string)
        .collect()
}

fn default_storage_provider() -> String {
    "cos".to_string()
}

fn default_top_k() -> usize {
    5
}

fn default_temp_dir() -> PathBuf {
    PathBuf::from("/tmp/swe-image-search")
}

fn default_one() -> usize {
    1
}

fn default_log_level() -> String {
    "info".to_string()
}

#[derive(Clone)]
struct Sample {
    class_id: u32,
    path: PathBuf,
}

struct Embedding {
    class_id: u32,
    values: Vec<f32>,
}

enum Command {
    Benchmark,
    EmbedImage { image_path: PathBuf },
    Health,
}

struct Cli {
    config_path: PathBuf,
    command: Command,
}

struct ImageSearchWorker {
    config: AppConfig,
    profile: ModelProfile,
    model: RunnableModel,
}

#[derive(Clone, Copy)]
enum ModelProfile {
    MobileClipS1,
    MobileNetV2,
}

impl ModelProfile {
    fn parse(value: &str) -> Result<Self, String> {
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

fn usage(exit_code: i32) -> ! {
    eprintln!(
        "Usage:
  swe-image-search [--config <path>] benchmark
  swe-image-search [--config <path>] embed-image --image <path>
  swe-image-search [--config <path>] health

If no subcommand is provided, benchmark is used."
    );
    std::process::exit(exit_code);
}

fn parse_cli() -> Cli {
    let mut args = env::args().skip(1);
    let mut config_path = None;
    let mut command = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = args.next().map(PathBuf::from),
            "--help" | "-h" => usage(0),
            "benchmark" => command = Some(Command::Benchmark),
            "health" => command = Some(Command::Health),
            "embed-image" => {
                let mut image_path = None;
                while let Some(embed_arg) = args.next() {
                    match embed_arg.as_str() {
                        "--image" => image_path = args.next().map(PathBuf::from),
                        "--help" | "-h" => usage(0),
                        _ => {
                            eprintln!("unknown embed-image argument: {embed_arg}");
                            usage(1);
                        }
                    }
                }
                command = Some(Command::EmbedImage {
                    image_path: image_path.unwrap_or_else(|| {
                        eprintln!("embed-image requires --image <path>");
                        usage(1);
                    }),
                });
            }
            _ => {
                eprintln!("unknown argument: {arg}");
                usage(1);
            }
        }
    }

    Cli {
        config_path: config_path.unwrap_or_else(|| PathBuf::from("config/config.development.yaml")),
        command: command.unwrap_or(Command::Benchmark),
    }
}

fn load_config(config_path: &Path) -> Result<AppConfig, String> {
    let contents = fs::read_to_string(config_path)
        .map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
    serde_yaml::from_str(&contents)
        .map_err(|e| format!("failed to parse {}: {e}", config_path.display()))
}

fn load_samples(config: &BenchmarkSection) -> Result<(Vec<Sample>, Vec<Sample>), String> {
    let labels = fs::read_to_string(config.dataset_root.join(&config.label_file))
        .map_err(|e| e.to_string())?;
    let mut by_class: BTreeMap<u32, Vec<PathBuf>> = BTreeMap::new();

    for line in labels.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 {
            continue;
        }
        let class_id = fields[1].parse::<u32>().map_err(|e| e.to_string())?;
        by_class
            .entry(class_id)
            .or_default()
            .push(config.dataset_root.join(fields[3]));
    }

    let mut gallery = Vec::new();
    let mut queries = Vec::new();
    for (class_id, paths) in by_class.into_iter().filter(|(_, paths)| paths.len() >= 2) {
        gallery.push(Sample {
            class_id,
            path: paths[0].clone(),
        });
        queries.push(Sample {
            class_id,
            path: paths[1].clone(),
        });
        if gallery.len() >= config.max_classes {
            break;
        }
    }
    Ok((gallery, queries))
}

fn load_model(path: &Path, profile: ModelProfile) -> TractResult<RunnableModel> {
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

fn embed(model: &RunnableModel, path: &Path, profile: ModelProfile) -> Result<Vec<f32>, String> {
    let tensor = preprocess(path, profile)?;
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

fn vector_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn percentile(samples: &[Duration], percentile: f64) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index]
}

fn embed_all(
    model: &RunnableModel,
    samples: &[Sample],
    profile: ModelProfile,
) -> Result<(Vec<Embedding>, Vec<Duration>), String> {
    let mut embeddings = Vec::with_capacity(samples.len());
    let mut durations = Vec::with_capacity(samples.len());
    for (index, sample) in samples.iter().enumerate() {
        let started = Instant::now();
        let values = embed(model, &sample.path, profile)?;
        durations.push(started.elapsed());
        embeddings.push(Embedding {
            class_id: sample.class_id,
            values,
        });
        if (index + 1) % 25 == 0 || index + 1 == samples.len() {
            eprintln!("embedded {}/{}", index + 1, samples.len());
        }
    }
    Ok((embeddings, durations))
}

fn evaluate(
    gallery: &[Embedding],
    queries: &[Embedding],
    top_k: usize,
) -> (f64, f64, Duration, Duration) {
    let mut recall_1 = 0;
    let mut recall_k = 0;
    let mut search_durations = Vec::with_capacity(queries.len());

    for query in queries {
        let started = Instant::now();
        let mut ranked: Vec<(u32, f32)> = gallery
            .iter()
            .map(|candidate| {
                let similarity = query
                    .values
                    .iter()
                    .zip(&candidate.values)
                    .map(|(left, right)| left * right)
                    .sum::<f32>();
                (candidate.class_id, similarity)
            })
            .collect();
        ranked.sort_unstable_by(|left, right| right.1.total_cmp(&left.1));
        search_durations.push(started.elapsed());
        if ranked
            .first()
            .is_some_and(|result| result.0 == query.class_id)
        {
            recall_1 += 1;
        }
        if ranked
            .iter()
            .take(top_k)
            .any(|result| result.0 == query.class_id)
        {
            recall_k += 1;
        }
    }

    (
        recall_1 as f64 / queries.len() as f64,
        recall_k as f64 / queries.len() as f64,
        percentile(&search_durations, 0.50),
        percentile(&search_durations, 0.95),
    )
}

impl ImageSearchWorker {
    fn load(config_path: &Path) -> Result<Self, String> {
        let config = load_config(config_path)?;
        let profile = ModelProfile::parse(&config.model.profile)?;
        print_config_summary(&config);

        let model_started = Instant::now();
        let model = load_model(&config.model.model_path, profile).map_err(|e| e.to_string())?;
        println!(
            "model_load_ms={:.2}",
            model_started.elapsed().as_secs_f64() * 1000.0
        );

        Ok(Self {
            config,
            profile,
            model,
        })
    }

    fn health(&self) {
        println!("status=ok");
        println!("model_loaded=true");
        println!("model_path={}", self.config.model.model_path.display());
        println!("profile={}", self.config.model.profile);
    }

    fn embed_image(&self, image_path: &Path) -> Result<(), String> {
        let metadata = fs::metadata(image_path)
            .map_err(|e| format!("failed to stat {}: {e}", image_path.display()))?;
        if metadata.len() as usize > self.config.image.max_bytes {
            return Err(format!(
                "image exceeds image.maxBytes: {} > {}",
                metadata.len(),
                self.config.image.max_bytes
            ));
        }

        let started = Instant::now();
        let values = embed(&self.model, image_path, self.profile)?;
        let elapsed = started.elapsed();
        let preview = values
            .iter()
            .take(8)
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(",");

        println!("image={}", image_path.display());
        println!("embedding_dimensions={}", values.len());
        println!("embedding_norm={:.6}", vector_norm(&values));
        println!("embedding_preview=[{preview}]");
        println!("embedding_ms={:.2}", elapsed.as_secs_f64() * 1000.0);
        Ok(())
    }

    fn benchmark(&self) -> Result<(), String> {
        let (gallery, queries) = load_samples(&self.config.benchmark)?;
        println!(
            "classes={} gallery={} queries={}",
            gallery.len(),
            gallery.len(),
            queries.len()
        );

        let (gallery_embeddings, mut embed_durations) =
            embed_all(&self.model, &gallery, self.profile)?;
        let (query_embeddings, query_durations) = embed_all(&self.model, &queries, self.profile)?;
        embed_durations.extend(query_durations);

        let (recall_1, recall_k, search_p50, search_p95) = evaluate(
            &gallery_embeddings,
            &query_embeddings,
            self.config.search.top_k,
        );
        println!(
            "embedding_dimensions={}",
            gallery_embeddings[0].values.len()
        );
        println!(
            "embedding_p50_ms={:.2} embedding_p95_ms={:.2}",
            percentile(&embed_durations, 0.50).as_secs_f64() * 1000.0,
            percentile(&embed_durations, 0.95).as_secs_f64() * 1000.0
        );
        println!(
            "exact_search_p50_ms={:.3} exact_search_p95_ms={:.3}",
            search_p50.as_secs_f64() * 1000.0,
            search_p95.as_secs_f64() * 1000.0
        );
        println!(
            "recall_at_1={recall_1:.4} recall_at_{}={recall_k:.4}",
            self.config.search.top_k
        );
        Ok(())
    }
}

fn print_config_summary(config: &AppConfig) {
    println!(
        "env={} model={} profile={} log_level={}",
        config.app.env, config.model.name, config.model.profile, config.logger.level
    );
    println!(
        "database_configured={} image_max_bytes={} allowed_mimes={} storage_provider={} cos_bucket_configured={} cos_region_configured={} cos_prefix={} cos_public_base_url_configured={} temp_dir={} inference_concurrency={}",
        !config.database.url.is_empty(),
        config.image.max_bytes,
        config.image.allowed_mimes.len(),
        config.image.storage.provider,
        !config.image.storage.cos.bucket.is_empty(),
        !config.image.storage.cos.region.is_empty(),
        config.image.storage.cos.prefix,
        !config.image.storage.cos.public_base_url.is_empty(),
        config.worker.temp_dir.display(),
        config.worker.inference_concurrency
    );
    if let Some(source) = &config.model.source {
        println!("model_source={source}");
    }
    if let Some(license) = &config.model.license {
        println!("model_license={license}");
    }
    if let Some(sha256) = &config.model.expected_sha256 {
        println!("model_expected_sha256={sha256}");
    }
}

fn main() -> Result<(), String> {
    let cli = parse_cli();
    let worker = ImageSearchWorker::load(&cli.config_path)?;
    match cli.command {
        Command::Benchmark => worker.benchmark()?,
        Command::EmbedImage { image_path } => worker.embed_image(&image_path)?,
        Command::Health => worker.health(),
    }
    Ok(())
}
