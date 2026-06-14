use crate::config::BenchmarkSection;
use crate::model::{ModelProfile, RunnableModel, embed};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub(crate) struct Sample {
    pub(crate) class_id: u32,
    pub(crate) path: PathBuf,
}

pub(crate) struct Embedding {
    pub(crate) class_id: u32,
    pub(crate) values: Vec<f32>,
}

pub(crate) fn load_samples(
    config: &BenchmarkSection,
) -> Result<(Vec<Sample>, Vec<Sample>), String> {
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

pub(crate) fn percentile(samples: &[Duration], percentile: f64) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index]
}

pub(crate) fn embed_all(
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

pub(crate) fn evaluate(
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
