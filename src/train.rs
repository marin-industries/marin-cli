//! `marin train` (plus backwards-compatible aliases `marin jobs`, `marin checkpoints`,
//! `marin offers`, `marin storage`): managed SFT/DPO fine-tuning, custom GPU training
//! jobs, checkpoints (download & serve), offers, and storage.

use crate::client::MarinClient;
use crate::dataset::{sha256_file, valid_store_path};
use crate::manifest::{load_manifest, toml_keep::KeepValue};
use crate::output::{CliFailure, Output, human_bytes};
use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use futures::StreamExt;
use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

#[derive(Subcommand, Debug, Clone)]
pub enum TrainCmd {
    /// Start or estimate a managed SFT / DPO fine-tune on Marin's trainer
    #[command(alias = "ft")]
    Finetune(FinetuneArgs),
    /// Create, monitor, inspect, and control custom GPU training jobs
    #[command(alias = "jobs")]
    Job {
        #[command(subcommand)]
        cmd: JobsCmd,
    },
    /// List, download, serve, and delete training checkpoints
    #[command(alias = "checkpoints", alias = "checkpoint")]
    Ckpt {
        #[command(subcommand)]
        cmd: CheckpointsCmd,
    },
    /// Show available training GPUs, VRAM, and queue depths
    Offers,
    /// Show training storage usage and quota
    Storage,
}

#[derive(Args, Debug, Clone)]
pub struct FinetuneArgs {
    /// Fine-tune run name
    #[arg(long)]
    pub name: Option<String>,
    /// Method: `sft` or `dpo`
    #[arg(long, default_value = "sft")]
    pub method: String,
    /// Base model ID, Hugging Face `org/repo`, or `checkpoint://<job>/<name>`
    #[arg(long)]
    pub base: String,
    /// Sealed dataset ID or name
    #[arg(long)]
    pub data: String,
    /// Train a LoRA adapter (default)
    #[arg(long, default_value_t = true, conflicts_with = "full")]
    pub lora: bool,
    /// Train every weight (full fine-tune)
    #[arg(long)]
    pub full: bool,
    /// LoRA adapter rank (default 16)
    #[arg(long)]
    pub rank: Option<u32>,
    /// Number of training epochs
    #[arg(long)]
    pub epochs: Option<u32>,
    /// Learning rate
    #[arg(long)]
    pub lr: Option<f64>,
    /// Tokens per optimizer step
    #[arg(long)]
    pub batch_tokens: Option<u32>,
    /// DPO beta parameter
    #[arg(long)]
    pub beta: Option<f64>,
    /// Maximum runtime in hours (default 24)
    #[arg(long)]
    pub max_hours: Option<u32>,
    /// Maximum spend cap in US dollars
    #[arg(long = "cap-usd", alias = "cap")]
    pub cap_usd: Option<f64>,
    /// Preview GPUs, tokens, duration, and cost without launching
    #[arg(long)]
    pub estimate: bool,
    /// Follow live logs and status until completion
    #[arg(short, long)]
    pub watch: bool,
}

#[derive(Subcommand, Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum JobsCmd {
    /// List training jobs
    #[command(alias = "ls")]
    List {
        #[arg(long)]
        state: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
    /// Show details for one job
    Get { id: String },
    /// Create and start a custom training job (from `marin.toml`, `--spec job.json`, or flags)
    #[command(alias = "run")]
    Create {
        /// Path to a `marin.toml` manifest
        #[arg(short = 'f', long)]
        file: Option<PathBuf>,
        /// Path to a JSON job specification matching `POST /v1/training/jobs`
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        image: Option<String>,
        #[arg(long)]
        registry: Option<String>,
        #[arg(long)]
        command: Option<String>,
        #[arg(long)]
        gpu_kind: Option<String>,
        #[arg(long, default_value_t = 1)]
        gpus: u32,
        /// Input mount in `name=source` or `name=source:unpack` form (repeatable)
        #[arg(long = "input")]
        inputs: Vec<String>,
        /// Environment variable `KEY=VALUE` (repeatable)
        #[arg(long = "env")]
        env: Vec<String>,
        /// Secret `KEY=VALUE` (repeatable, sealed at rest)
        #[arg(long = "secret")]
        secrets: Vec<String>,
        /// Allowed egress HTTPS host pattern (repeatable, e.g. huggingface.co)
        #[arg(long = "allow-host")]
        allow_hosts: Vec<String>,
        #[arg(long)]
        max_hours: Option<u32>,
        #[arg(long)]
        max_gpu_hours: Option<f64>,
        #[arg(long)]
        keep: Option<String>,
        /// Follow status and logs until the job finishes
        #[arg(short, long)]
        watch: bool,
    },
    /// Read or stream a job's logs
    Logs {
        id: String,
        #[arg(short, long)]
        follow: bool,
        #[arg(long)]
        tail: Option<u32>,
        #[arg(long)]
        source: Option<String>,
    },
    /// Fetch a job's metric series
    Metrics {
        id: String,
        #[arg(long)]
        keys: Option<String>,
        #[arg(long)]
        after_step: Option<i64>,
    },
    /// Poll status and stream logs until the job ends
    Watch { id: String },
    /// Stop a queued or running job
    Stop { id: String },
    /// Rerun a job (optionally resuming from one of its checkpoints)
    Rerun {
        id: String,
        #[arg(long)]
        resume_from: Option<String>,
        #[arg(long)]
        name: Option<String>,
    },
    /// Convert a managed fine-tune into an editable custom job specification
    Eject { id: String },
    /// Permanently delete an ended job and its unpinned checkpoints
    #[command(alias = "rm")]
    Delete { id: String },
}

#[derive(Subcommand, Debug, Clone)]
pub enum CheckpointsCmd {
    /// List checkpoints of a job
    #[command(alias = "ls")]
    List { job_id: String },
    /// Download all files of a saved checkpoint with resume and SHA-256 verification
    Download {
        job_id: String,
        checkpoint: String,
        /// Destination directory (defaults to ./<checkpoint>)
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Download as a single `.tar` file instead of individual files
        #[arg(long)]
        tar: bool,
    },
    /// Launch a saved checkpoint (`best` or explicit name) as a private model
    Serve {
        job_id: String,
        /// Checkpoint name or `best`
        checkpoint: String,
        /// Target model name (e.g. `acme/support-v2`)
        #[arg(long = "as")]
        name: String,
        /// Serve a LoRA adapter on Marin's shared replicas (per-token billing)
        #[arg(long)]
        on_marin: bool,
        /// Merge a LoRA checkpoint into full weights before serving on dedicated GPUs
        #[arg(long)]
        merge: bool,
        /// Marin serving recipe (for dedicated GPUs)
        #[arg(long)]
        recipe: Option<String>,
        /// GPU kind (for dedicated GPUs)
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long, default_value_t = 1)]
        gpus_per_replica: u32,
        #[arg(long, default_value_t = 0)]
        min: u32,
        #[arg(long, default_value_t = 1)]
        max: u32,
        /// Add as a new revision of an existing private model instead of creating a new one
        #[arg(long)]
        revision_of: Option<String>,
    },
    /// Delete a checkpoint
    #[command(alias = "rm")]
    Delete { job_id: String, checkpoint: String },
}

pub async fn run_train(cmd: TrainCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        TrainCmd::Finetune(args) => run_finetune(args, client, out).await,
        TrainCmd::Job { cmd } => run_jobs(cmd, client, out).await,
        TrainCmd::Ckpt { cmd } => run_checkpoints(cmd, client, out).await,
        TrainCmd::Offers => run_offers(client, out).await,
        TrainCmd::Storage => run_storage(client, out).await,
    }
}

pub async fn run_offers(client: &MarinClient, out: &Output) -> Result<()> {
    let v = client
        .compute(
            Method::GET,
            "/v1/training/offers",
            "/api/v1/training/offers",
            None,
        )
        .await?;
    if out.emit_json(&v)? {
        return Ok(());
    }
    let rows: Vec<Vec<String>> = v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|o| {
            vec![
                o["gpu_kind"].as_str().unwrap_or("?").to_string(),
                format!("{:.0} GB", o["vram_gb"].as_f64().unwrap_or(0.0)),
                o["nodes"].as_u64().unwrap_or(0).to_string(),
                o["free_jobs"]["1"].as_u64().unwrap_or(0).to_string(),
                o["queued_jobs"].as_u64().unwrap_or(0).to_string(),
            ]
        })
        .collect();
    if rows.is_empty() {
        println!("No training GPU offers available.");
    } else {
        out.table(&["GPU", "VRAM", "NODES", "FREE (1-GPU)", "QUEUED"], &rows);
    }
    Ok(())
}

pub async fn run_storage(client: &MarinClient, out: &Output) -> Result<()> {
    let v = client
        .compute(
            Method::GET,
            "/v1/training/storage",
            "/api/v1/training/storage",
            None,
        )
        .await?;
    if out.emit_json(&v)? {
        return Ok(());
    }
    let used = v["used_bytes"].as_u64().unwrap_or(0);
    let quota = v["quota_bytes"].as_u64().unwrap_or(0);
    println!("{} / {}", human_bytes(used), human_bytes(quota));
    Ok(())
}

async fn run_finetune(args: FinetuneArgs, client: &MarinClient, out: &Output) -> Result<()> {
    let lora = !args.full;
    let run_name = args.name.unwrap_or_else(|| {
        let ts = chrono::Utc::now().timestamp() % 100_000;
        format!("ft-{}-{ts}", args.method.to_ascii_lowercase())
    });
    let body = json!({
        "name": run_name,
        "method": args.method,
        "base": args.base,
        "dataset": args.data,
        "lora": lora,
        "rank": args.rank,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_tokens": args.batch_tokens,
        "beta": args.beta,
        "max_hours": args.max_hours,
        "cap_usd": args.cap_usd,
    });
    if args.estimate {
        let v = client
            .dashboard(Method::POST, "/api/v1/training/finetune/estimate", Some(body))
            .await?;
        if out.emit_json(&v)? {
            return Ok(());
        }
        out.heading("Fine-Tune Estimate");
        println!(
            "  gpus        {}× {}",
            v["gpus"]["count"].as_u64().unwrap_or(0),
            v["gpus"]["gpu_kind"].as_str().unwrap_or("?"),
        );
        if let Some(rows) = v["rows"].as_u64() {
            println!("  rows        {rows}");
        }
        if let Some(hr) = v.get("gpu_hours").filter(|h| !h.is_null()) {
            println!(
                "  gpu-hours   {:.2} - {:.2}",
                hr["low"].as_f64().unwrap_or(0.0),
                hr["high"].as_f64().unwrap_or(0.0),
            );
        }
        if let Some(cost) = v.get("cost_estimate").filter(|c| !c.is_null()) {
            println!(
                "  cost        ${:.2} - ${:.2}",
                cost["low_usd"].as_f64().unwrap_or(0.0),
                cost["high_usd"].as_f64().unwrap_or(0.0),
            );
        }
        return Ok(());
    }

    let created = client
        .dashboard(Method::POST, "/api/v1/training/finetune", Some(body))
        .await?;
    let id = created["id"].as_str().unwrap_or("").to_string();
    if !out.emit_json(&created)? && !out.emit_quiet(&id) {
        out.ok(&format!(
            "Started fine-tune {} ({id}) — state: {}",
            created["name"].as_str().unwrap_or(&run_name),
            created["state"].as_str().unwrap_or("queued"),
        ));
    }
    if args.watch && !id.is_empty() {
        watch_job(client, &id, None, Some(100)).await?;
    }
    Ok(())
}

pub async fn run_jobs(cmd: JobsCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        JobsCmd::List { state, limit } => {
            let mut q = format!("limit={limit}");
            if let Some(s) = state {
                q.push_str(&format!("&state={s}"));
            }
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/jobs?{q}"),
                    &format!("/api/v1/training/jobs?{q}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.quiet {
                for j in v["data"].as_array().into_iter().flatten() {
                    if let Some(id) = j["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["data"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|j| {
                    let gpus = format!(
                        "{}× {}",
                        j["gpus"]["count"].as_u64().unwrap_or(0),
                        j["gpus"]["gpu_kind"].as_str().unwrap_or("?")
                    );
                    let extra = j["queue"]["position"]
                        .as_u64()
                        .map(|p| format!("queue #{p}"))
                        .or_else(|| j["detail"].as_str().map(str::to_string))
                        .unwrap_or_default();
                    vec![
                        j["id"].as_str().unwrap_or("?").to_string(),
                        j["name"].as_str().unwrap_or("?").to_string(),
                        out.state_badge(j["state"].as_str().unwrap_or("?")),
                        gpus,
                        extra,
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No training jobs yet. Run `marin train finetune` or `marin train job run`.");
            } else {
                out.table(&["ID", "NAME", "STATE", "GPUS", "DETAIL"], &rows);
            }
        }
        JobsCmd::Get { id } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/jobs/{id}"),
                    &format!("/api/v1/training/jobs/{id}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading(&format!(
                "{}  ({})",
                v["name"].as_str().unwrap_or("?"),
                v["id"].as_str().unwrap_or(&id)
            ));
            println!(
                "  state   {}",
                out.state_badge(v["state"].as_str().unwrap_or("?"))
            );
            println!(
                "  gpus    {}× {}",
                v["gpus"]["count"].as_u64().unwrap_or(0),
                v["gpus"]["gpu_kind"].as_str().unwrap_or("?"),
            );
            if let Some(secs) = v["gpu_seconds"].as_i64().filter(|s| *s > 0) {
                println!("  usage   {:.2} GPU-hours", secs as f64 / 3600.0);
            }
            if let Some(detail) = v["detail"].as_str().filter(|s| !s.is_empty()) {
                println!("  detail  {detail}");
            }
        }
        JobsCmd::Create {
            file,
            spec,
            name,
            image,
            registry,
            command,
            gpu_kind,
            gpus,
            inputs,
            env,
            secrets,
            allow_hosts,
            max_hours,
            max_gpu_hours,
            keep,
            watch,
        } => {
            let use_dashboard = client.has_oauth() && !client.has_api_key();
            let body = if let Some(path) = spec {
                let raw = std::fs::read_to_string(&path)
                    .with_context(|| format!("read {}", path.display()))?;
                serde_json::from_str::<Value>(&raw)?
            } else {
                let loaded = load_manifest(file.as_deref())?;
                let tm = loaded.as_ref().and_then(|(_, m)| m.train.as_ref());

                let name = name
                    .or_else(|| tm.map(|t| t.name.clone()))
                    .ok_or_else(|| CliFailure::validation("--name is required without --spec or marin.toml"))?;
                let image = image
                    .or_else(|| tm.map(|t| t.image.clone()))
                    .ok_or_else(|| CliFailure::validation("--image is required without --spec or marin.toml"))?;
                let command = command
                    .or_else(|| tm.map(|t| t.command.clone()))
                    .ok_or_else(|| CliFailure::validation("--command is required without --spec or marin.toml"))?;
                let gpu_kind = gpu_kind
                    .or_else(|| tm.map(|t| t.gpu.clone()))
                    .ok_or_else(|| CliFailure::validation("--gpu-kind is required without --spec or marin.toml"))?;
                let gpu_count = if gpus != 1 {
                    gpus
                } else {
                    tm.map(|t| t.gpus).unwrap_or(1)
                };

                let all_inputs = if inputs.is_empty() {
                    tm.map(|t| t.inputs.clone()).unwrap_or_default()
                } else {
                    inputs
                };
                let mut parsed_inputs = Vec::new();
                for item in &all_inputs {
                    let (iname, rest) = item
                        .split_once('=')
                        .ok_or_else(|| CliFailure::validation("--input expects name=source[:unpack]"))?;
                    let (src, unpack) = match rest.strip_suffix(":unpack") {
                        Some(s) => (s, true),
                        None => (rest, false),
                    };
                    parsed_inputs.push(json!({
                        "name": iname,
                        "source": src,
                        "unpack": unpack,
                    }));
                }

                let mut env_map = tm.map(|t| t.env.clone()).unwrap_or_default();
                env_map.extend(parse_kv(&env, "env")?);
                let secret_map = parse_kv(&secrets, "secret")?;
                let hosts = if allow_hosts.is_empty() {
                    tm.map(|t| t.allow_hosts.clone()).unwrap_or_default()
                } else {
                    allow_hosts
                };
                let max_h = max_hours.or_else(|| tm.and_then(|t| t.max_hours));
                let max_gh = max_gpu_hours.or_else(|| tm.and_then(|t| t.max_gpu_hours));
                let keep_val = if let Some(k) = keep {
                    if k == "all" {
                        Some(json!("all"))
                    } else {
                        Some(json!(k.parse::<u32>().context("--keep must be 'all' or 1-100")?))
                    }
                } else {
                    tm.and_then(|t| t.keep_checkpoints.as_ref()).map(|kv| match kv {
                        KeepValue::All(s) => json!(s),
                        KeepValue::Count(n) => json!(n),
                    })
                };

                if use_dashboard {
                    json!({
                        "name": name,
                        "image": image,
                        "registry": registry,
                        "command": command,
                        "gpu_kind": gpu_kind,
                        "gpus": gpu_count,
                        "inputs": parsed_inputs,
                        "env": env_map,
                        "secrets": secret_map,
                        "allow_hosts": hosts,
                        "max_hours": max_h,
                        "max_gpu_hours": max_gh,
                        "keep": keep_val,
                    })
                } else {
                    let network = if hosts.is_empty() {
                        json!({ "mode": "none" })
                    } else {
                        json!({ "mode": "allowlist", "hosts": hosts })
                    };
                    let mut limits = serde_json::Map::new();
                    if let Some(h) = max_h {
                        limits.insert("max_hours".into(), json!(h));
                    }
                    if let Some(gh) = max_gh {
                        limits.insert("max_gpu_hours".into(), json!(gh));
                    }
                    let mut img = json!({ "image": image });
                    if let Some(r) = registry {
                        img["registry"] = json!(r);
                    }
                    let mut obj = json!({
                        "name": name,
                        "image": img,
                        "command": command,
                        "gpus": { "gpu_kind": gpu_kind, "count": gpu_count },
                        "inputs": parsed_inputs,
                        "env": env_map,
                        "secrets": secret_map,
                        "network": network,
                        "limits": Value::Object(limits),
                    });
                    if let Some(kv) = keep_val {
                        obj["checkpoints"] = json!({ "keep": kv });
                    }
                    obj
                }
            };

            let created = client
                .compute(
                    Method::POST,
                    "/v1/training/jobs",
                    "/api/v1/training/jobs",
                    Some(body),
                )
                .await?;
            let id = created["id"].as_str().unwrap_or("").to_string();
            if !out.emit_json(&created)? && !out.emit_quiet(&id) {
                out.ok(&format!(
                    "Created job {} ({id}) — state: {}",
                    created["name"].as_str().unwrap_or("?"),
                    created["state"].as_str().unwrap_or("?")
                ));
            }
            if watch && !id.is_empty() {
                watch_job(client, &id, None, None).await?;
            }
        }
        JobsCmd::Logs {
            id,
            follow,
            tail,
            source,
        } => {
            if follow {
                watch_job(client, &id, source.as_deref(), tail).await?;
                return Ok(());
            }
            let mut qs = Vec::new();
            if let Some(t) = tail {
                qs.push(format!("tail={t}"));
                qs.push(format!("limit={t}"));
            }
            if let Some(s) = source {
                qs.push(format!("source={s}"));
            }
            let suffix = if qs.is_empty() {
                String::new()
            } else {
                format!("?{}", qs.join("&"))
            };
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/jobs/{id}/logs{suffix}"),
                    &format!("/api/v1/training/jobs/{id}/logs{suffix}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            for l in v["lines"].as_array().into_iter().flatten() {
                println!(
                    "{} [{}] {}",
                    l["ts"].as_str().unwrap_or(""),
                    l["source"].as_str().unwrap_or(""),
                    l["text"].as_str().unwrap_or("")
                );
            }
        }
        JobsCmd::Metrics {
            id,
            keys,
            after_step,
        } => {
            let mut qs = Vec::new();
            if let Some(k) = keys {
                qs.push(format!("keys={k}"));
            }
            if let Some(s) = after_step {
                qs.push(format!("after_step={s}"));
            }
            let suffix = if qs.is_empty() {
                String::new()
            } else {
                format!("?{}", qs.join("&"))
            };
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/jobs/{id}/metrics{suffix}"),
                    &format!("/api/v1/training/jobs/{id}/metrics{suffix}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        JobsCmd::Watch { id } => {
            watch_job(client, &id, None, Some(100)).await?;
        }
        JobsCmd::Stop { id } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/jobs/{id}/stop"),
                    &format!("/api/v1/training/jobs/{id}/stop"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Stopped job {id}. Saved checkpoints remain available."));
        }
        JobsCmd::Rerun {
            id,
            resume_from,
            name,
        } => {
            let mut body = serde_json::Map::new();
            if let Some(r) = resume_from {
                body.insert("resume_from".into(), json!(r));
            }
            if let Some(n) = name {
                body.insert("overrides".into(), json!({ "name": n }));
            }
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/jobs/{id}/rerun"),
                    &format!("/api/v1/training/jobs/{id}/rerun"),
                    Some(Value::Object(body)),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let new_id = v["id"].as_str().unwrap_or("");
            if out.emit_quiet(new_id) {
                return Ok(());
            }
            out.ok(&format!(
                "Started rerun {} ({new_id}).",
                v["name"].as_str().unwrap_or(&id)
            ));
        }
        JobsCmd::Eject { id } => {
            let v = client
                .dashboard(Method::POST, &format!("/api/v1/training/jobs/{id}/eject"), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        JobsCmd::Delete { id } => {
            let v = client
                .compute(
                    Method::DELETE,
                    &format!("/v1/training/jobs/{id}"),
                    &format!("/api/v1/training/jobs/{id}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Deleted training job {id}."));
        }
    }
    Ok(())
}

pub async fn run_checkpoints(
    cmd: CheckpointsCmd,
    client: &MarinClient,
    out: &Output,
) -> Result<()> {
    match cmd {
        CheckpointsCmd::List { job_id } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/jobs/{job_id}/checkpoints"),
                    &format!("/api/v1/training/jobs/{job_id}/checkpoints"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let best_name = v["best"]["checkpoint"].as_str();
            let rows: Vec<Vec<String>> = v["data"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|c| {
                    let name = c["name"].as_str().unwrap_or("?");
                    let label = if best_name == Some(name) {
                        format!("{name} {}", out.accent("(best)"))
                    } else {
                        name.to_string()
                    };
                    vec![
                        label,
                        c["kind"].as_str().unwrap_or("?").to_string(),
                        out.state_badge(c["state"].as_str().unwrap_or("?")),
                        human_bytes(c["size_bytes"].as_u64().unwrap_or(0)),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No checkpoints saved for job {job_id} yet.");
            } else {
                out.table(&["CHECKPOINT", "KIND", "STATE", "SIZE"], &rows);
            }
        }
        CheckpointsCmd::Download {
            job_id,
            checkpoint,
            out: dest_out,
            tar,
        } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/jobs/{job_id}/checkpoints/{checkpoint}/downloads"),
                    &format!("/api/v1/training/jobs/{job_id}/checkpoints/{checkpoint}/downloads"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if tar {
                let tar_url = v["tar_url"]
                    .as_str()
                    .context("server returned no tar_url")?;
                let dest = dest_out.unwrap_or_else(|| PathBuf::from(format!("{checkpoint}.tar")));
                download_verified(&client.http, tar_url, &dest, None, None).await?;
                return Ok(());
            }
            let dest_root = dest_out.unwrap_or_else(|| PathBuf::from(&checkpoint));
            tokio::fs::create_dir_all(&dest_root).await?;
            let files = v["files"].as_array().context("missing files list")?;
            eprintln!(
                "Downloading {} file(s) into {}...",
                files.len(),
                dest_root.display()
            );
            for f in files {
                let rel = f["path"].as_str().context("missing path")?;
                let url = f["url"].as_str().context("missing url")?;
                let size = f["size"].as_u64();
                let sha = f["sha256"].as_str();
                if !valid_store_path(rel) {
                    bail!("refusing unsafe path {rel:?} from server");
                }
                let dest = dest_root.join(rel);
                download_verified(&client.http, url, &dest, size, sha).await?;
            }
            out.ok(&format!("Downloaded checkpoint into {}", dest_root.display()));
        }
        CheckpointsCmd::Serve {
            job_id,
            checkpoint,
            name,
            on_marin,
            merge,
            recipe,
            gpu,
            gpus_per_replica,
            min,
            max,
            revision_of,
        } => {
            let capacity = if on_marin {
                None
            } else {
                let gpu_kind = gpu.ok_or_else(|| {
                    CliFailure::validation("Specify `--gpu <kind>` or pass `--on-marin` for a shared LoRA adapter.")
                })?;
                Some(json!({
                    "gpu_kind": gpu_kind,
                    "gpus_per_replica": gpus_per_replica,
                    "min_replicas": min,
                    "max_replicas": max,
                    "concurrency_target": 32,
                    "scale_down_delay_s": 600,
                }))
            };
            let body = json!({
                "name": name,
                "on_marin": on_marin,
                "merge": merge,
                "base_recipe": recipe,
                "capacity": capacity,
                "revision_of": revision_of,
            });
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/training/jobs/{job_id}/checkpoints/{checkpoint}/serve"),
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let served = v["served_name"].as_str().unwrap_or(&name);
            if out.emit_quiet(served) {
                return Ok(());
            }
            out.ok(&format!(
                "Launched checkpoint {checkpoint} as {served} (status: {}).",
                v["status"].as_str().unwrap_or("checking")
            ));
        }
        CheckpointsCmd::Delete { job_id, checkpoint } => {
            let v = client
                .compute(
                    Method::DELETE,
                    &format!("/v1/training/jobs/{job_id}/checkpoints/{checkpoint}"),
                    &format!("/api/v1/training/jobs/{job_id}/checkpoints/{checkpoint}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Deleted checkpoint {checkpoint} from job {job_id}."));
        }
    }
    Ok(())
}

async fn watch_job(
    client: &MarinClient,
    id: &str,
    source: Option<&str>,
    tail: Option<u32>,
) -> Result<()> {
    // Use SSE streaming when talking directly to `/v1/*`; poll cleanly via `/api/v1/*`.
    if client.has_api_key() && !client.has_oauth() {
        let (base, key) = client.api_auth_pair()?;
        let mut qs = vec!["follow=true".to_string()];
        if let Some(s) = source {
            qs.push(format!("source={s}"));
        }
        if let Some(t) = tail {
            qs.push(format!("tail={t}"));
        }
        let url = format!("{base}/v1/training/jobs/{id}/logs?{}", qs.join("&"));
        let res = client.http.get(&url).bearer_auth(key).send().await?;
        if !res.status().is_success() {
            return Err(CliFailure::from_http(
                res.status().as_u16(),
                res.text().await.unwrap_or_default(),
            )
            .into());
        }
        let mut stream = res.bytes_stream();
        let mut buf = String::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(idx) = buf.find('\n') {
                let line = buf[..idx].trim_end_matches('\r').to_string();
                buf.drain(..=idx);
                if let Some(data) = line.strip_prefix("data: ")
                    && let Ok(v) = serde_json::from_str::<Value>(data)
                {
                    if let (Some(ts), Some(src), Some(text)) = (
                        v.get("ts").and_then(Value::as_str),
                        v.get("source").and_then(Value::as_str),
                        v.get("text").and_then(Value::as_str),
                    ) {
                        println!("{ts} [{src}] {text}");
                    } else if let Some(state) = v.get("state").and_then(Value::as_str) {
                        eprintln!("--- job ended: {state} ---");
                    }
                }
            }
        }
        return Ok(());
    }

    let mut after: Option<u64> = None;
    loop {
        let mut qs = vec![format!("limit={}", tail.unwrap_or(500))];
        if let Some(a) = after {
            qs.push(format!("after={a}"));
        }
        if let Some(s) = source {
            qs.push(format!("source={s}"));
        }
        let v = client
            .dashboard(
                Method::GET,
                &format!("/api/v1/training/jobs/{id}/logs?{}", qs.join("&")),
                None,
            )
            .await?;
        for l in v["lines"].as_array().into_iter().flatten() {
            if let Some(seq) = l["seq"].as_u64() {
                after = Some(seq);
            }
            println!(
                "{} [{}] {}",
                l["ts"].as_str().unwrap_or(""),
                l["source"].as_str().unwrap_or(""),
                l["text"].as_str().unwrap_or("")
            );
        }
        if let Some(next) = v["next"].as_u64() {
            after = Some(next);
        }
        if v["ended"].as_bool().unwrap_or(false) {
            eprintln!("--- job ended ---");
            break;
        }
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }
    Ok(())
}

fn parse_kv(items: &[String], flag: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            return Err(CliFailure::validation(format!(
                "--{flag} expects KEY=VALUE, got {item:?}"
            ))
            .into());
        };
        map.insert(k.to_string(), v.to_string());
    }
    Ok(map)
}

async fn download_verified(
    http: &Client,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha: Option<&str>,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let part = dest.with_extension(format!(
        "{}part",
        dest.extension()
            .and_then(|e| e.to_str())
            .map(|e| format!("{e}."))
            .unwrap_or_default()
    ));
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if let Some(sz) = expected_size
        && have > sz
    {
        have = 0;
    }
    let mut req = http.get(url);
    if have > 0 {
        req = req.header("range", format!("bytes={have}-"));
    }
    let res = req.send().await?;
    let status = res.status();
    if !(status == StatusCode::OK || status == StatusCode::PARTIAL_CONTENT) {
        bail!("download failed (HTTP {})", status.as_u16());
    }
    let append = status == StatusCode::PARTIAL_CONTENT && have > 0;
    let mut out = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&part)
        .await?;
    let mut stream = res.bytes_stream();
    let mut written = if append { have } else { 0 };
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        out.write_all(&chunk).await?;
        written += chunk.len() as u64;
    }
    out.flush().await?;
    drop(out);
    if let Some(want_sha) = expected_sha {
        let (_, got) = sha256_file(&part).await?;
        if got != want_sha {
            let _ = tokio::fs::remove_file(&part).await;
            bail!(
                "SHA-256 mismatch for {}: expected {want_sha}, got {got}",
                dest.display()
            );
        }
    }
    tokio::fs::rename(&part, dest).await?;
    eprintln!("  saved {} ({})", dest.display(), human_bytes(written));
    Ok(())
}
