use image::RgbImage;
use image::imageops::FilterType;
use postgres::{Client, NoTls, Row};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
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
    #[serde(default = "default_model_name")]
    name: String,
    profile: String,
    #[serde(alias = "imageEncoderPath")]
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
    #[serde(default = "default_task_dir")]
    task_dir: PathBuf,
    #[serde(default = "default_poll_fallback_milliseconds")]
    poll_fallback_milliseconds: u64,
    #[serde(default = "default_one")]
    inference_concurrency: usize,
    #[serde(default = "default_lease_seconds")]
    lease_seconds: u64,
    #[serde(default = "default_max_attempts")]
    max_attempts: usize,
    #[serde(default = "default_retry_backoff_seconds")]
    retry_backoff_seconds: Vec<u64>,
    #[serde(default = "default_query_retry_backoff_seconds")]
    query_retry_backoff_seconds: Vec<u64>,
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
            task_dir: default_task_dir(),
            poll_fallback_milliseconds: default_poll_fallback_milliseconds(),
            inference_concurrency: default_one(),
            lease_seconds: default_lease_seconds(),
            max_attempts: default_max_attempts(),
            retry_backoff_seconds: default_retry_backoff_seconds(),
            query_retry_backoff_seconds: default_query_retry_backoff_seconds(),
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

fn default_model_name() -> String {
    "image-encoder".to_string()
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

fn default_task_dir() -> PathBuf {
    PathBuf::from("/tmp/swe-image-search/tasks")
}

fn default_poll_fallback_milliseconds() -> u64 {
    1000
}

fn default_one() -> usize {
    1
}

fn default_lease_seconds() -> u64 {
    300
}

fn default_max_attempts() -> usize {
    4
}

fn default_retry_backoff_seconds() -> Vec<u64> {
    vec![30, 300, 1800]
}

fn default_query_retry_backoff_seconds() -> Vec<u64> {
    vec![1, 3, 5]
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
    EnqueueLocal {
        image_path: PathBuf,
    },
    EmbedImage {
        image_path: PathBuf,
    },
    Health,
    HealthDb,
    Worker {
        once: bool,
        max_tasks: Option<usize>,
    },
    WorkerDb {
        once: bool,
        max_tasks: Option<usize>,
    },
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

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct LocalTask {
    task_id: String,
    image_path: PathBuf,
    output_path: PathBuf,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct LocalTaskSuccess {
    task_id: String,
    image_path: PathBuf,
    status: String,
    dimensions: usize,
    norm: f32,
    embedding_ms: f64,
    embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct LocalTaskFailure {
    task_id: String,
    image_path: PathBuf,
    status: String,
    error: String,
}

struct DbTask {
    id: i32,
    task_type: String,
    image_id: i32,
    item_id: Option<i32>,
    attempts: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DbTaskErrorKind {
    Retryable,
    Permanent,
}

#[derive(Debug)]
struct DbTaskError {
    kind: DbTaskErrorKind,
    message: String,
}

impl DbTaskError {
    fn retryable(message: impl Into<String>) -> Self {
        Self {
            kind: DbTaskErrorKind::Retryable,
            message: message.into(),
        }
    }

    fn permanent(message: impl Into<String>) -> Self {
        Self {
            kind: DbTaskErrorKind::Permanent,
            message: message.into(),
        }
    }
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
  swe-image-search [--config <path>] enqueue-local --image <path>
  swe-image-search [--config <path>] embed-image --image <path>
  swe-image-search [--config <path>] health
  swe-image-search [--config <path>] health-db
  swe-image-search [--config <path>] worker [--once] [--max-tasks <n>]
  swe-image-search [--config <path>] worker-db [--once] [--max-tasks <n>]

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
            "health-db" => command = Some(Command::HealthDb),
            "enqueue-local" => {
                let mut image_path = None;
                while let Some(enqueue_arg) = args.next() {
                    match enqueue_arg.as_str() {
                        "--image" => image_path = args.next().map(PathBuf::from),
                        "--help" | "-h" => usage(0),
                        _ => {
                            eprintln!("unknown enqueue-local argument: {enqueue_arg}");
                            usage(1);
                        }
                    }
                }
                command = Some(Command::EnqueueLocal {
                    image_path: image_path.unwrap_or_else(|| {
                        eprintln!("enqueue-local requires --image <path>");
                        usage(1);
                    }),
                });
            }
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
            "worker" => {
                let mut once = false;
                let mut max_tasks = None;
                while let Some(worker_arg) = args.next() {
                    match worker_arg.as_str() {
                        "--once" => once = true,
                        "--max-tasks" => {
                            let value = args.next().unwrap_or_else(|| {
                                eprintln!("worker --max-tasks requires a positive integer");
                                usage(1);
                            });
                            max_tasks = Some(value.parse::<usize>().unwrap_or_else(|e| {
                                eprintln!("invalid worker --max-tasks value: {e}");
                                usage(1);
                            }));
                        }
                        "--help" | "-h" => usage(0),
                        _ => {
                            eprintln!("unknown worker argument: {worker_arg}");
                            usage(1);
                        }
                    }
                }
                command = Some(Command::Worker { once, max_tasks });
            }
            "worker-db" => {
                let mut once = false;
                let mut max_tasks = None;
                while let Some(worker_arg) = args.next() {
                    match worker_arg.as_str() {
                        "--once" => once = true,
                        "--max-tasks" => {
                            let value = args.next().unwrap_or_else(|| {
                                eprintln!("worker-db --max-tasks requires a positive integer");
                                usage(1);
                            });
                            max_tasks = Some(value.parse::<usize>().unwrap_or_else(|e| {
                                eprintln!("invalid worker-db --max-tasks value: {e}");
                                usage(1);
                            }));
                        }
                        "--help" | "-h" => usage(0),
                        _ => {
                            eprintln!("unknown worker-db argument: {worker_arg}");
                            usage(1);
                        }
                    }
                }
                command = Some(Command::WorkerDb { once, max_tasks });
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

fn pending_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("pending")
}

fn done_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("done")
}

fn failed_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("failed")
}

fn ensure_task_dirs(config: &AppConfig) -> Result<(), String> {
    for path in [pending_dir(config), done_dir(config), failed_dir(config)] {
        fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    }
    Ok(())
}

fn unique_task_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("local-{}-{nanos}", std::process::id())
}

fn write_json_atomically<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    let tmp_path = path.with_extension("json.tmp");
    let contents = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    fs::write(&tmp_path, contents)
        .map_err(|e| format!("failed to write {}: {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).map_err(|e| {
        format!(
            "failed to rename {} to {}: {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn enqueue_local_task(config: &AppConfig, image_path: &Path) -> Result<LocalTask, String> {
    ensure_task_dirs(config)?;
    let task_id = unique_task_id();
    let task = LocalTask {
        task_id: task_id.clone(),
        image_path: image_path.to_path_buf(),
        output_path: done_dir(config).join(format!("{task_id}.json")),
    };
    let task_path = pending_dir(config).join(format!("{task_id}.json"));
    write_json_atomically(&task_path, &task)?;
    Ok(task)
}

fn next_pending_task(config: &AppConfig) -> Result<Option<(PathBuf, LocalTask)>, String> {
    let pending = pending_dir(config);
    let entries = match fs::read_dir(&pending) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("failed to read {}: {e}", pending.display())),
    };

    let mut task_paths = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect::<Vec<_>>();
    task_paths.sort();

    let Some(task_path) = task_paths.into_iter().next() else {
        return Ok(None);
    };

    let contents = fs::read_to_string(&task_path)
        .map_err(|e| format!("failed to read {}: {e}", task_path.display()))?;
    let task = serde_json::from_str::<LocalTask>(&contents)
        .map_err(|e| format!("failed to parse {}: {e}", task_path.display()))?;
    Ok(Some((task_path, task)))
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

fn embed(model: &RunnableModel, path: &Path, profile: ModelProfile) -> Result<Vec<f32>, String> {
    let tensor = preprocess(path, profile)?;
    embed_tensor(model, tensor)
}

fn embed_image_bytes(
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

fn vector_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn vector_literal(values: &[f32]) -> String {
    let body = values
        .iter()
        .map(|value| format!("{value:.8}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn row_to_db_task(row: &Row) -> DbTask {
    DbTask {
        id: row.get("id"),
        task_type: row.get("taskType"),
        image_id: row.get("imageId"),
        item_id: row.get("itemId"),
        attempts: row.get("attempts"),
    }
}

fn retry_delay_seconds(schedule: &[u64], attempts: i32) -> u64 {
    let index = usize::try_from(attempts.saturating_sub(1)).unwrap_or_default();
    schedule
        .get(index)
        .or_else(|| schedule.last())
        .copied()
        .unwrap_or(1)
}

fn is_retryable_http_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || status.is_server_error()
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

    fn health_db(&self) -> Result<(), String> {
        let mut client = self.connect_db()?;
        let row = client
            .query_one("SELECT 1::INT AS ok", &[])
            .map_err(|e| e.to_string())?;
        let ok: i32 = row.get("ok");
        println!("status=ok");
        println!("database_connected={}", ok == 1);
        println!("model_loaded=true");
        println!("profile={}", self.config.model.profile);
        Ok(())
    }

    fn embed_image(&self, image_path: &Path) -> Result<(), String> {
        let (values, elapsed) = self.embed_image_values(image_path)?;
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

    fn embed_image_values(&self, image_path: &Path) -> Result<(Vec<f32>, Duration), String> {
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
        Ok((values, elapsed))
    }

    fn run_local_worker(&self, once: bool, max_tasks: Option<usize>) -> Result<(), String> {
        ensure_task_dirs(&self.config)?;
        println!("worker_status=started");
        println!("task_dir={}", self.config.worker.task_dir.display());
        println!(
            "poll_fallback_milliseconds={}",
            self.config.worker.poll_fallback_milliseconds
        );

        let mut processed = 0usize;
        loop {
            let Some((task_path, task)) = next_pending_task(&self.config)? else {
                if once {
                    println!("worker_status=idle_once_complete processed={processed}");
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(
                    self.config.worker.poll_fallback_milliseconds,
                ));
                continue;
            };

            self.process_local_task(&task_path, task);
            processed += 1;

            if max_tasks.is_some_and(|limit| processed >= limit) {
                println!("worker_status=max_tasks_complete processed={processed}");
                return Ok(());
            }
            if once {
                println!("worker_status=once_complete processed={processed}");
                return Ok(());
            }
        }
    }

    fn run_db_worker(&self, once: bool, max_tasks: Option<usize>) -> Result<(), String> {
        let mut client = self.connect_db()?;
        println!("worker_status=started mode=db");
        println!(
            "poll_fallback_milliseconds={}",
            self.config.worker.poll_fallback_milliseconds
        );

        let mut processed = 0usize;
        loop {
            let task = self.claim_db_task(&mut client)?;
            let Some(task) = task else {
                if once {
                    println!("worker_status=idle_once_complete processed={processed}");
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(
                    self.config.worker.poll_fallback_milliseconds,
                ));
                continue;
            };

            self.process_db_task(&mut client, task);
            processed += 1;
            if max_tasks.is_some_and(|limit| processed >= limit) {
                println!("worker_status=max_tasks_complete processed={processed}");
                return Ok(());
            }
            if once {
                println!("worker_status=once_complete processed={processed}");
                return Ok(());
            }
        }
    }

    fn connect_db(&self) -> Result<Client, String> {
        if self.config.database.url.trim().is_empty() {
            return Err("database.url is required for database worker mode".to_string());
        }
        Client::connect(&self.config.database.url, NoTls).map_err(|e| e.to_string())
    }

    fn claim_db_task(&self, client: &mut Client) -> Result<Option<DbTask>, String> {
        let rows = client
            .query(
                r#"
                UPDATE "ImageSearchTask"
                SET
                  "status" = 'running',
                  "attempts" = "attempts" + 1,
                  "lockedAt" = CURRENT_TIMESTAMP,
                  "leaseUntil" = CURRENT_TIMESTAMP + ($3::bigint * INTERVAL '1 second'),
                  "updatedAt" = CURRENT_TIMESTAMP
                WHERE "id" = (
                  SELECT "id"
                  FROM "ImageSearchTask"
                  WHERE
                    "modelProfile" = $1
                    AND "modelSha256" = $2
                    AND (
                      "status" = 'pending'
                      OR ("status" = 'running' AND "leaseUntil" < CURRENT_TIMESTAMP)
                    )
                  ORDER BY
                    CASE WHEN "taskType" = 'query' THEN 0 ELSE 1 END,
                    "createdAt" ASC,
                    "id" ASC
                  FOR UPDATE SKIP LOCKED
                  LIMIT 1
                )
                RETURNING "id", "taskType", "imageId", "itemId", "attempts"
                "#,
                &[
                    &self.config.model.profile,
                    &self.config.model.expected_sha256.as_deref().unwrap_or(""),
                    &(self.config.worker.lease_seconds as i64),
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(rows.first().map(row_to_db_task))
    }

    fn process_db_task(&self, client: &mut Client, task: DbTask) {
        println!(
            "task_status=started task_id={} task_type={}",
            task.id, task.task_type
        );
        let result = self.process_db_task_inner(client, &task);
        match result {
            Ok(()) => println!("task_status=done task_id={}", task.id),
            Err(error) => {
                let can_retry = error.kind == DbTaskErrorKind::Retryable
                    && usize::try_from(task.attempts).unwrap_or(usize::MAX)
                        < self.config.worker.max_attempts;
                if can_retry {
                    let schedule = if task.task_type == "query" {
                        &self.config.worker.query_retry_backoff_seconds
                    } else {
                        &self.config.worker.retry_backoff_seconds
                    };
                    let delay_seconds = retry_delay_seconds(schedule, task.attempts);
                    if let Err(write_error) =
                        self.mark_db_task_retry(client, task.id, &error.message, delay_seconds)
                    {
                        eprintln!(
                            "task_status=retry_schedule_failed task_id={} error={} failure_write_error={}",
                            task.id, error.message, write_error
                        );
                    } else {
                        println!(
                            "task_status=retry_scheduled task_id={} attempts={} delay_seconds={} error={}",
                            task.id, task.attempts, delay_seconds, error.message
                        );
                    }
                } else if let Err(write_error) =
                    self.mark_db_task_failed(client, task.id, &error.message)
                {
                    eprintln!(
                        "task_status=failed task_id={} error={} failure_write_error={}",
                        task.id, error.message, write_error
                    );
                } else {
                    println!(
                        "task_status=failed task_id={} attempts={} error={}",
                        task.id, task.attempts, error.message
                    );
                }
            }
        }
    }

    fn process_db_task_inner(&self, client: &mut Client, task: &DbTask) -> Result<(), DbTaskError> {
        if task.task_type == "index_item" && !self.is_current_item_image(client, task)? {
            self.mark_db_task_done(client, task.id, None)
                .map_err(DbTaskError::retryable)?;
            println!(
                "task_status=stale_skipped task_id={} item_id={:?} image_id={}",
                task.id, task.item_id, task.image_id
            );
            return Ok(());
        }

        let image_url = self.load_image_url(client, task.image_id)?;
        let image_bytes = self.download_image(&image_url)?;
        let started = Instant::now();
        let embedding = embed_image_bytes(&self.model, &image_bytes, self.profile)
            .map_err(DbTaskError::permanent)?;
        let embedding_ms = started.elapsed().as_secs_f64() * 1000.0;
        let vector = vector_literal(&embedding);

        match task.task_type.as_str() {
            "index_item" => {
                let item_id = task
                    .item_id
                    .ok_or_else(|| DbTaskError::permanent("index_item task missing itemId"))?;
                self.upsert_item_embedding(client, item_id, task.image_id, &vector)?;
                self.mark_db_task_done(client, task.id, Some(&vector))
                    .map_err(DbTaskError::retryable)?;
            }
            "query" => self
                .mark_db_task_done(client, task.id, Some(&vector))
                .map_err(DbTaskError::retryable)?,
            _ => {
                return Err(DbTaskError::permanent(format!(
                    "unsupported taskType: {}",
                    task.task_type
                )));
            }
        }
        println!("embedding_ms={embedding_ms:.2}");
        Ok(())
    }

    fn is_current_item_image(
        &self,
        client: &mut Client,
        task: &DbTask,
    ) -> Result<bool, DbTaskError> {
        let item_id = task
            .item_id
            .ok_or_else(|| DbTaskError::permanent("index_item task missing itemId"))?;
        let row = client
            .query_opt(
                r#"SELECT "imageIds"[1] AS "firstImageId" FROM "Item" WHERE "id" = $1"#,
                &[&item_id],
            )
            .map_err(|e| DbTaskError::retryable(e.to_string()))?;
        let current_image_id = row.and_then(|row| row.get::<_, Option<i32>>("firstImageId"));
        Ok(current_image_id == Some(task.image_id))
    }

    fn load_image_url(&self, client: &mut Client, image_id: i32) -> Result<String, DbTaskError> {
        let row = client
            .query_opt(
                r#"SELECT "url" FROM "Image" WHERE "id" = $1 AND "deletedAt" IS NULL"#,
                &[&image_id],
            )
            .map_err(|e| DbTaskError::retryable(e.to_string()))?
            .ok_or_else(|| DbTaskError::permanent(format!("image not found: {image_id}")))?;
        Ok(row.get("url"))
    }

    fn download_image(&self, image_url: &str) -> Result<Vec<u8>, DbTaskError> {
        let response = reqwest::blocking::get(image_url)
            .map_err(|e| DbTaskError::retryable(format!("failed to download image: {e}")))?;
        if !response.status().is_success() {
            let message = format!("image download returned HTTP {}", response.status());
            return Err(if is_retryable_http_status(response.status()) {
                DbTaskError::retryable(message)
            } else {
                DbTaskError::permanent(message)
            });
        }
        let bytes = response
            .bytes()
            .map_err(|e| DbTaskError::retryable(format!("failed to read image response: {e}")))?;
        if bytes.len() > self.config.image.max_bytes {
            return Err(DbTaskError::permanent(format!(
                "downloaded image exceeds image.maxBytes: {} > {}",
                bytes.len(),
                self.config.image.max_bytes
            )));
        }
        Ok(bytes.to_vec())
    }

    fn upsert_item_embedding(
        &self,
        client: &mut Client,
        item_id: i32,
        image_id: i32,
        vector: &str,
    ) -> Result<(), DbTaskError> {
        client
            .execute(
                r#"
                INSERT INTO "ItemImageEmbedding" (
                  "itemId",
                  "imageId",
                  "embedding",
                  "modelProfile",
                  "modelSha256",
                  "createdAt",
                  "updatedAt"
                )
                VALUES ($1, $2, $3::text::vector, $4, $5, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT ("itemId", "modelProfile", "modelSha256")
                DO UPDATE SET
                  "imageId" = EXCLUDED."imageId",
                  "embedding" = EXCLUDED."embedding",
                  "updatedAt" = CURRENT_TIMESTAMP
                "#,
                &[
                    &item_id,
                    &image_id,
                    &vector,
                    &self.config.model.profile,
                    &self.config.model.expected_sha256.as_deref().unwrap_or(""),
                ],
            )
            .map_err(|e| DbTaskError::retryable(e.to_string()))?;
        Ok(())
    }

    fn mark_db_task_done(
        &self,
        client: &mut Client,
        task_id: i32,
        vector: Option<&str>,
    ) -> Result<(), String> {
        if let Some(vector_literal) = vector {
            client
                .execute(
                    r#"
                    UPDATE "ImageSearchTask"
                    SET
                      "status" = 'done',
                      "embedding" = $2::text::vector,
                      "error" = NULL,
                      "lockedAt" = NULL,
                      "leaseUntil" = NULL,
                      "updatedAt" = CURRENT_TIMESTAMP
                    WHERE "id" = $1
                    "#,
                    &[&task_id, &vector_literal],
                )
                .map_err(|e| e.to_string())?;
            return Ok(());
        }

        client
            .execute(
                r#"
                UPDATE "ImageSearchTask"
                SET
                  "status" = 'done',
                  "error" = NULL,
                  "lockedAt" = NULL,
                  "leaseUntil" = NULL,
                  "updatedAt" = CURRENT_TIMESTAMP
                WHERE "id" = $1
                "#,
                &[&task_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn mark_db_task_failed(
        &self,
        client: &mut Client,
        task_id: i32,
        error: &str,
    ) -> Result<(), String> {
        client
            .execute(
                r#"
                UPDATE "ImageSearchTask"
                SET
                  "status" = 'failed',
                  "error" = $2,
                  "lockedAt" = NULL,
                  "leaseUntil" = NULL,
                  "updatedAt" = CURRENT_TIMESTAMP
                WHERE "id" = $1
                "#,
                &[&task_id, &error],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn mark_db_task_retry(
        &self,
        client: &mut Client,
        task_id: i32,
        error: &str,
        delay_seconds: u64,
    ) -> Result<(), String> {
        client
            .execute(
                r#"
                UPDATE "ImageSearchTask"
                SET
                  "status" = 'running',
                  "error" = $2,
                  "lockedAt" = NULL,
                  "leaseUntil" = CURRENT_TIMESTAMP + ($3::bigint * INTERVAL '1 second'),
                  "updatedAt" = CURRENT_TIMESTAMP
                WHERE "id" = $1
                "#,
                &[&task_id, &error, &(delay_seconds as i64)],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn process_local_task(&self, task_path: &Path, task: LocalTask) {
        println!("task_status=started task_id={}", task.task_id);
        let result = self
            .embed_image_values(&task.image_path)
            .and_then(|(embedding, elapsed)| {
                let success = LocalTaskSuccess {
                    task_id: task.task_id.clone(),
                    image_path: task.image_path.clone(),
                    status: "done".to_string(),
                    dimensions: embedding.len(),
                    norm: vector_norm(&embedding),
                    embedding_ms: elapsed.as_secs_f64() * 1000.0,
                    embedding,
                };
                write_json_atomically(&task.output_path, &success)
            });

        match result {
            Ok(()) => {
                if let Err(e) = fs::remove_file(task_path) {
                    eprintln!(
                        "task_status=done task_id={} remove_pending_error={e}",
                        task.task_id
                    );
                } else {
                    println!(
                        "task_status=done task_id={} output_path={}",
                        task.task_id,
                        task.output_path.display()
                    );
                }
            }
            Err(error) => {
                let failure = LocalTaskFailure {
                    task_id: task.task_id.clone(),
                    image_path: task.image_path.clone(),
                    status: "failed".to_string(),
                    error,
                };
                let failure_path = failed_dir(&self.config).join(format!("{}.json", task.task_id));
                if let Err(e) = write_json_atomically(&failure_path, &failure) {
                    eprintln!(
                        "task_status=failed task_id={} failure_write_error={e}",
                        task.task_id
                    );
                }
                if let Err(e) = fs::remove_file(task_path) {
                    eprintln!(
                        "task_status=failed task_id={} remove_pending_error={e}",
                        task.task_id
                    );
                } else {
                    println!(
                        "task_status=failed task_id={} failure_path={}",
                        task.task_id,
                        failure_path.display()
                    );
                }
            }
        }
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
    println!(
        "task_dir={} poll_fallback_milliseconds={} lease_seconds={} max_attempts={} retry_backoff_seconds={:?} query_retry_backoff_seconds={:?}",
        config.worker.task_dir.display(),
        config.worker.poll_fallback_milliseconds,
        config.worker.lease_seconds,
        config.worker.max_attempts,
        config.worker.retry_backoff_seconds,
        config.worker.query_retry_backoff_seconds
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
    match cli.command {
        Command::EnqueueLocal { image_path } => {
            let config = load_config(&cli.config_path)?;
            let task = enqueue_local_task(&config, &image_path)?;
            println!("task_status=enqueued");
            println!("task_id={}", task.task_id);
            println!("image_path={}", task.image_path.display());
            println!("output_path={}", task.output_path.display());
        }
        Command::Benchmark => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.benchmark()?;
        }
        Command::EmbedImage { image_path } => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.embed_image(&image_path)?;
        }
        Command::Health => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.health();
        }
        Command::HealthDb => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.health_db()?;
        }
        Command::Worker { once, max_tasks } => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.run_local_worker(once, max_tasks)?;
        }
        Command::WorkerDb { once, max_tasks } => {
            let worker = ImageSearchWorker::load(&cli.config_path)?;
            worker.run_db_worker(once, max_tasks)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{is_retryable_http_status, retry_delay_seconds};
    use reqwest::StatusCode;

    #[test]
    fn retry_delay_uses_attempt_index_and_caps_at_last_value() {
        let schedule = [1, 3, 5];
        assert_eq!(retry_delay_seconds(&schedule, 1), 1);
        assert_eq!(retry_delay_seconds(&schedule, 2), 3);
        assert_eq!(retry_delay_seconds(&schedule, 3), 5);
        assert_eq!(retry_delay_seconds(&schedule, 9), 5);
    }

    #[test]
    fn retry_delay_defaults_when_schedule_is_empty() {
        assert_eq!(retry_delay_seconds(&[], 1), 1);
    }

    #[test]
    fn only_transient_http_statuses_are_retryable() {
        assert!(is_retryable_http_status(StatusCode::REQUEST_TIMEOUT));
        assert!(is_retryable_http_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_http_status(StatusCode::BAD_GATEWAY));
        assert!(!is_retryable_http_status(StatusCode::NOT_FOUND));
        assert!(!is_retryable_http_status(StatusCode::UNAUTHORIZED));
    }
}
