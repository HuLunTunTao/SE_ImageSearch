use std::env;
use std::path::PathBuf;

pub(crate) enum Command {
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

pub(crate) struct Cli {
    pub(crate) config_path: PathBuf,
    pub(crate) command: Command,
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

pub(crate) fn parse_cli() -> Cli {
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
