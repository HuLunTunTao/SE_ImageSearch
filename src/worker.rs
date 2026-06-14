use crate::benchmark::{embed_all, evaluate, load_samples, percentile};
use crate::config::{AppConfig, load_config, print_config_summary};
use crate::local_queue::{
    LocalTask, LocalTaskFailure, LocalTaskSuccess, ensure_task_dirs, failed_dir, next_pending_task,
    write_json_atomically,
};
use crate::model::{ModelProfile, RunnableModel, embed, load_model, vector_norm};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

pub(crate) struct ImageSearchWorker {
    pub(crate) config: AppConfig,
    pub(crate) profile: ModelProfile,
    pub(crate) model: RunnableModel,
}

impl ImageSearchWorker {
    pub(crate) fn load(config_path: &Path) -> Result<Self, String> {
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

    pub(crate) fn health(&self) {
        println!("status=ok");
        println!("model_loaded=true");
        println!("model_path={}", self.config.model.model_path.display());
        println!("profile={}", self.config.model.profile);
    }

    pub(crate) fn embed_image(&self, image_path: &Path) -> Result<(), String> {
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

    pub(crate) fn run_local_worker(
        &self,
        once: bool,
        max_tasks: Option<usize>,
    ) -> Result<(), String> {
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

    pub(crate) fn benchmark(&self) -> Result<(), String> {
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
