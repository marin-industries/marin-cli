//! Declarative `marin.toml` project manifest loader for `[model]` and `[train]`.

use crate::output::CliFailure;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Manifest {
    #[serde(default)]
    pub model: Option<ModelManifest>,
    #[serde(default)]
    pub train: Option<TrainManifest>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    #[serde(default)]
    pub display_name: Option<String>,
    /// `hf:<org/repo>`, `ckpt:<job>/<name>`, `adapter:<job>/<name>`, or a container image reference.
    pub source: String,
    #[serde(default)]
    pub recipe: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub merge: bool,
    #[serde(default)]
    pub gpu: Option<String>,
    #[serde(default)]
    pub gpus_per_replica: Option<u32>,
    #[serde(default)]
    pub min_replicas: Option<u32>,
    #[serde(default)]
    pub max_replicas: Option<u32>,
    #[serde(default)]
    pub requests_per_replica: Option<u32>,
    /// Duration like `10m`, `300s`, or integer seconds.
    #[serde(default)]
    pub scale_down_after: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub health_path: Option<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainManifest {
    pub name: String,
    pub image: String,
    pub command: String,
    pub gpu: String,
    #[serde(default = "default_gpus")]
    pub gpus: u32,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub allow_hosts: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub max_hours: Option<u32>,
    #[serde(default)]
    pub max_gpu_hours: Option<f64>,
    #[serde(default)]
    pub keep_checkpoints: Option<toml_keep::KeepValue>,
}

fn default_gpus() -> u32 {
    1
}

pub mod toml_keep {
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(untagged)]
    pub enum KeepValue {
        All(String),
        Count(u32),
    }
}

/// Load `marin.toml` from an explicit path, or look for `./marin.toml`.
pub fn load_manifest(path: Option<&Path>) -> Result<Option<(PathBuf, Manifest)>> {
    let target = match path {
        Some(p) => {
            if !p.exists() {
                return Err(CliFailure::not_found(format!(
                    "Manifest file not found: {}",
                    p.display()
                ))
                .into());
            }
            p.to_path_buf()
        }
        None => {
            let p = PathBuf::from("marin.toml");
            if !p.exists() {
                return Ok(None);
            }
            p
        }
    };
    let raw = std::fs::read_to_string(&target)
        .with_context(|| format!("read {}", target.display()))?;
    let manifest: Manifest = basic_toml::from_str(&raw).map_err(|e| {
        CliFailure::validation(format!("Invalid TOML in {}: {e}", target.display()))
    })?;
    Ok(Some((target, manifest)))
}

/// Parse a human duration (`10m`, `2h`, `300s`, or bare seconds) into seconds.
pub fn parse_duration_secs(raw: &str) -> Result<u32> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(m) = s.strip_suffix('m') {
        let n: u32 = m
            .parse()
            .map_err(|_| CliFailure::validation(format!("invalid duration {raw:?}")))?;
        return Ok(n.saturating_mul(60));
    }
    if let Some(h) = s.strip_suffix('h') {
        let n: u32 = h
            .parse()
            .map_err(|_| CliFailure::validation(format!("invalid duration {raw:?}")))?;
        return Ok(n.saturating_mul(3600));
    }
    let trimmed = s.strip_suffix('s').unwrap_or(&s);
    trimmed
        .parse::<u32>()
        .map_err(|_| CliFailure::validation(format!("invalid duration {raw:?}")).into())
}

/// Parse a TTL duration (`2h`, `4`, `30m`) into whole hours (1..=24).
pub fn parse_ttl_hours(raw: &str) -> Result<u32> {
    let s = raw.trim().to_ascii_lowercase();
    let hours = if let Some(h) = s.strip_suffix('h') {
        h.parse::<u32>()
            .map_err(|_| CliFailure::validation(format!("invalid TTL {raw:?}")))?
    } else if let Some(m) = s.strip_suffix('m') {
        let mins = m
            .parse::<u32>()
            .map_err(|_| CliFailure::validation(format!("invalid TTL {raw:?}")))?;
        mins.div_ceil(60).max(1)
    } else {
        s.parse::<u32>()
            .map_err(|_| CliFailure::validation(format!("invalid TTL {raw:?}")))?
    };
    if !(1..=24).contains(&hours) {
        return Err(CliFailure::validation("TTL must be between 1h and 24h.").into());
    }
    Ok(hours)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_marin_toml() {
        let raw = r#"
[model]
name = "acme/support-v2"
source = "ckpt:job_8f2a/best"
recipe = "vllm-qwen"
gpu = "mi350x"
gpus_per_replica = 1
min_replicas = 0
max_replicas = 4
requests_per_replica = 32
scale_down_after = "10m"

[train]
name = "support-sft-v2"
image = "ghcr.io/acme/trainer:v3"
gpu = "mi350x"
gpus = 8
command = "torchrun --nproc_per_node=8 train.py"
inputs = ["data=dataset:support-v2:unpack"]
allow_hosts = ["huggingface.co"]
max_hours = 12
max_gpu_hours = 96
keep_checkpoints = 5
"#;
        let m: Manifest = basic_toml::from_str(raw).unwrap();
        let model = m.model.unwrap();
        assert_eq!(model.name, "acme/support-v2");
        assert_eq!(model.min_replicas, Some(0));
        assert_eq!(parse_duration_secs(model.scale_down_after.as_deref().unwrap()).unwrap(), 600);
        let train = m.train.unwrap();
        assert_eq!(train.gpus, 8);
        assert_eq!(train.allow_hosts, vec!["huggingface.co"]);
    }

    #[test]
    fn parses_durations_and_ttls() {
        assert_eq!(parse_duration_secs("10m").unwrap(), 600);
        assert_eq!(parse_duration_secs("2h").unwrap(), 7200);
        assert_eq!(parse_duration_secs("45s").unwrap(), 45);
        assert_eq!(parse_ttl_hours("4h").unwrap(), 4);
        assert_eq!(parse_ttl_hours("2").unwrap(), 2);
        assert!(parse_ttl_hours("48h").is_err());
    }
}
