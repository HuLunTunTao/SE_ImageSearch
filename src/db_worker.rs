use crate::model::embed_image_bytes;
use crate::worker::ImageSearchWorker;
use postgres::{Client, NoTls, Row};
use std::thread;
use std::time::{Duration, Instant};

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

impl ImageSearchWorker {
    pub(crate) fn health_db(&self) -> Result<(), String> {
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
    pub(crate) fn run_db_worker(&self, once: bool, max_tasks: Option<usize>) -> Result<(), String> {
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
