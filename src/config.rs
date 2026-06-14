use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AppConfig {
    #[serde(default)]
    pub(crate) app: AppSection,
    pub(crate) model: ModelSection,
    #[serde(default)]
    pub(crate) benchmark: BenchmarkSection,
    #[serde(default)]
    pub(crate) database: DatabaseSection,
    #[serde(default)]
    pub(crate) image: ImageSection,
    #[serde(default)]
    pub(crate) search: SearchSection,
    #[serde(default)]
    pub(crate) worker: WorkerSection,
    #[serde(default)]
    pub(crate) logger: LoggerSection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AppSection {
    #[serde(default = "default_env")]
    pub(crate) env: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelSection {
    #[serde(default = "default_model_name")]
    pub(crate) name: String,
    pub(crate) profile: String,
    #[serde(alias = "imageEncoderPath")]
    pub(crate) model_path: PathBuf,
    #[serde(default)]
    pub(crate) expected_sha256: Option<String>,
    #[serde(default)]
    pub(crate) license: Option<String>,
    #[serde(default)]
    pub(crate) source: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BenchmarkSection {
    pub(crate) dataset_root: PathBuf,
    #[serde(default = "default_label_file")]
    pub(crate) label_file: PathBuf,
    #[serde(default = "default_max_classes")]
    pub(crate) max_classes: usize,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DatabaseSection {
    #[serde(default)]
    pub(crate) url: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ImageSection {
    #[serde(default = "default_image_max_bytes")]
    pub(crate) max_bytes: usize,
    #[serde(default = "default_allowed_mimes")]
    pub(crate) allowed_mimes: Vec<String>,
    #[serde(default)]
    pub(crate) storage: ImageStorageSection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ImageStorageSection {
    #[serde(default = "default_storage_provider")]
    pub(crate) provider: String,
    #[serde(default)]
    pub(crate) cos: CosSection,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CosSection {
    #[serde(default)]
    pub(crate) bucket: String,
    #[serde(default)]
    pub(crate) region: String,
    #[serde(default)]
    pub(crate) prefix: String,
    #[serde(default)]
    pub(crate) public_base_url: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SearchSection {
    #[serde(default = "default_top_k")]
    pub(crate) top_k: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WorkerSection {
    #[serde(default = "default_temp_dir")]
    pub(crate) temp_dir: PathBuf,
    #[serde(default = "default_task_dir")]
    pub(crate) task_dir: PathBuf,
    #[serde(default = "default_poll_fallback_milliseconds")]
    pub(crate) poll_fallback_milliseconds: u64,
    #[serde(default = "default_one")]
    pub(crate) inference_concurrency: usize,
    #[serde(default = "default_lease_seconds")]
    pub(crate) lease_seconds: u64,
    #[serde(default = "default_max_attempts")]
    pub(crate) max_attempts: usize,
    #[serde(default = "default_retry_backoff_seconds")]
    pub(crate) retry_backoff_seconds: Vec<u64>,
    #[serde(default = "default_query_retry_backoff_seconds")]
    pub(crate) query_retry_backoff_seconds: Vec<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LoggerSection {
    #[serde(default = "default_log_level")]
    pub(crate) level: String,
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

pub(crate) fn load_config(config_path: &Path) -> Result<AppConfig, String> {
    let contents = fs::read_to_string(config_path)
        .map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
    serde_yaml::from_str(&contents)
        .map_err(|e| format!("failed to parse {}: {e}", config_path.display()))
}

pub(crate) fn print_config_summary(config: &AppConfig) {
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
