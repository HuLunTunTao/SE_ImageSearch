use crate::config::AppConfig;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LocalTask {
    pub(crate) task_id: String,
    pub(crate) image_path: PathBuf,
    pub(crate) output_path: PathBuf,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LocalTaskSuccess {
    pub(crate) task_id: String,
    pub(crate) image_path: PathBuf,
    pub(crate) status: String,
    pub(crate) dimensions: usize,
    pub(crate) norm: f32,
    pub(crate) embedding_ms: f64,
    pub(crate) embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LocalTaskFailure {
    pub(crate) task_id: String,
    pub(crate) image_path: PathBuf,
    pub(crate) status: String,
    pub(crate) error: String,
}

fn pending_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("pending")
}

fn done_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("done")
}

pub(crate) fn failed_dir(config: &AppConfig) -> PathBuf {
    config.worker.task_dir.join("failed")
}

pub(crate) fn ensure_task_dirs(config: &AppConfig) -> Result<(), String> {
    for path in [pending_dir(config), done_dir(config), failed_dir(config)] {
        fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    }
    Ok(())
}

pub(crate) fn unique_task_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("local-{}-{nanos}", std::process::id())
}

pub(crate) fn write_json_atomically<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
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

pub(crate) fn enqueue_local_task(
    config: &AppConfig,
    image_path: &Path,
) -> Result<LocalTask, String> {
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

pub(crate) fn next_pending_task(
    config: &AppConfig,
) -> Result<Option<(PathBuf, LocalTask)>, String> {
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
