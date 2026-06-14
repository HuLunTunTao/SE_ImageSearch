mod benchmark;
mod cli;
mod config;
mod db_worker;
mod local_queue;
mod model;
mod worker;

use cli::{Command, parse_cli};
use config::load_config;
use local_queue::enqueue_local_task;
use worker::ImageSearchWorker;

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
