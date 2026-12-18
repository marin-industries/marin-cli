//! `marin model` (alias `models`) and top-level `marin deploy`:
//! Hosted catalog + private model serving, scaling, start/stop, and revisions.

use crate::client::MarinClient;
use crate::manifest::{load_manifest, parse_duration_secs};
use crate::output::{CliFailure, Output};
use anyhow::Result;
use clap::{Args, Subcommand};
use reqwest::Method;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Subcommand, Debug, Clone)]
pub enum ModelCmd {
    /// List Marin's hosted catalog and your private models
    #[command(alias = "list")]
    Ls {
        /// Show only hosted catalog models
        #[arg(long)]
        hosted: bool,
        /// Show only your organization's private models
        #[arg(long)]
        private: bool,
    },
    /// Show model specs, pricing, or private model replicas and revisions
    #[command(alias = "get")]
    Info {
        /// Model ID (e.g. `qwen4-35b-a3b` or `acme/support-v2`)
        id: String,
    },
    /// Show available private-model GPUs and Marin serving recipes
    Offers,
    /// Deploy weights, a LoRA adapter, a checkpoint, or a container as a private model
    Deploy(DeployArgs),
    /// Change GPUs, replica bounds (including scale-to-zero), and concurrency target
    Scale {
        /// Private model name or ID
        name: String,
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long)]
        gpus_per_replica: Option<u32>,
        #[arg(long)]
        min: Option<u32>,
        #[arg(long)]
        max: Option<u32>,
        #[arg(long)]
        concurrency: Option<u32>,
        /// Scale-down idle delay (e.g. `10m`, `300s`)
        #[arg(long)]
        idle: Option<String>,
    },
    /// Start serving a stopped private model
    Start { name: String },
    /// Stop all replicas and release GPUs (billing stops)
    Stop { name: String },
    /// Manage model revisions (list, push, promote, rollback)
    #[command(alias = "revisions")]
    Rev {
        #[command(subcommand)]
        cmd: RevCmd,
    },
    /// Permanently delete a private model and all its revisions
    #[command(alias = "delete")]
    Rm { name: String },
}

#[derive(Args, Debug, Clone)]
pub struct DeployArgs {
    /// Target: `hf:<org/repo>`, `ckpt:<job>/<name>`, `adapter:<job>/<name>`, container image, or path to `marin.toml`
    pub target: Option<String>,
    /// Declarative `marin.toml` manifest path
    #[arg(short = 'f', long)]
    pub file: Option<PathBuf>,
    /// Model name (e.g. `support-v2` or `acme/support-v2`)
    #[arg(long = "as", alias = "name")]
    pub name: Option<String>,
    /// Marin serving recipe (required for weights / full checkpoints)
    #[arg(long)]
    pub recipe: Option<String>,
    /// GPU kind (e.g. `mi350x`)
    #[arg(long)]
    pub gpu: Option<String>,
    /// Whole GPUs per replica
    #[arg(long)]
    pub gpus_per_replica: Option<u32>,
    /// Minimum replicas (`0` enables scale-to-zero)
    #[arg(long)]
    pub min: Option<u32>,
    /// Maximum replicas (1-16)
    #[arg(long)]
    pub max: Option<u32>,
    /// Concurrent requests per replica before scaling out
    #[arg(long)]
    pub concurrency: Option<u32>,
    /// Scale-down idle window (e.g. `10m`)
    #[arg(long)]
    pub idle: Option<String>,
    /// Merge a LoRA checkpoint into full weights before serving on dedicated GPUs
    #[arg(long)]
    pub merge: bool,
    /// Serve a LoRA checkpoint on Marin's shared replicas (billed per token)
    #[arg(long)]
    pub on_marin: bool,
    /// Container HTTP port (for container deployments)
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Container health path
    #[arg(long, default_value = "/health")]
    pub health_path: String,
    /// Environment variable `KEY=VALUE` (repeatable)
    #[arg(long = "env")]
    pub env: Vec<String>,
    /// Secret `KEY=VALUE` (repeatable)
    #[arg(long = "secret")]
    pub secrets: Vec<String>,
    /// Poll verification progress until the revision finishes checking
    #[arg(short, long)]
    pub watch: bool,
}

#[derive(Subcommand, Debug, Clone)]
pub enum RevCmd {
    /// List revisions with verification checks and benchmark tok/s
    #[command(alias = "list")]
    Ls { name: String },
    /// Push and verify a new revision for an existing private model
    Push {
        name: String,
        /// `hf:<org/repo>`, `ckpt:<job>/<name>`, `adapter:<job>/<name>`, or container image
        source: String,
        #[arg(long)]
        recipe: Option<String>,
        #[arg(long)]
        merge: bool,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "/health")]
        health_path: String,
        #[arg(long = "env")]
        env: Vec<String>,
        #[arg(long = "secret")]
        secrets: Vec<String>,
    },
    /// Promote a verified revision to serve live traffic
    Promote { name: String, revision: i64 },
    /// Roll back live traffic to the previous verified revision
    Rollback { name: String },
}

pub async fn run(cmd: ModelCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        ModelCmd::Ls { hosted, private } => {
            if !client.has_oauth() && client.has_api_key() && !private {
                let v = client.api(Method::GET, "/v1/models", None).await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let rows: Vec<Vec<String>> = v["data"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|m| {
                        vec![
                            m["id"].as_str().unwrap_or("?").to_string(),
                            "hosted".into(),
                            m["owned_by"].as_str().unwrap_or("marin").to_string(),
                        ]
                    })
                    .collect();
                out.table(&["MODEL", "KIND", "OWNER"], &rows);
                return Ok(());
            }

            let v = client.dashboard(Method::GET, "/api/v1/models", None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let show_hosted = hosted || !private;
            let show_private = private || !hosted;

            if show_hosted {
                let rows: Vec<Vec<String>> = v["hosted"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|m| {
                        let feats = m["features"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join(",")
                            })
                            .unwrap_or_default();
                        vec![
                            m["id"].as_str().unwrap_or("?").to_string(),
                            m["context_length"]
                                .as_u64()
                                .map(|c| format!("{}k", c / 1024))
                                .unwrap_or_else(|| "-".into()),
                            feats,
                            m["price"].as_str().unwrap_or("-").to_string(),
                        ]
                    })
                    .collect();
                if !rows.is_empty() {
                    out.heading("Hosted Catalog");
                    out.table(&["MODEL", "CTX", "FEATURES", "PRICE"], &rows);
                }
            }
            if show_private {
                let rows: Vec<Vec<String>> = v["private"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|m| {
                        let cap = &m["capacity"];
                        let gpus = if cap["gpus_per_replica"].as_u64().unwrap_or(0) > 0 {
                            format!(
                                "{}× {}",
                                cap["gpus_per_replica"].as_u64().unwrap_or(0),
                                cap["gpu_kind"].as_str().unwrap_or("?")
                            )
                        } else {
                            "shared".into()
                        };
                        let rep = &m["replicas"];
                        vec![
                            m["served_name"].as_str().unwrap_or("?").to_string(),
                            out.state_badge(m["status"].as_str().unwrap_or("?")),
                            gpus,
                            format!(
                                "{}/{}",
                                rep["ready"].as_i64().unwrap_or(0),
                                rep["target"].as_i64().unwrap_or(0)
                            ),
                            m["active_revision"]
                                .as_i64()
                                .map(|r| format!("rev-{r}"))
                                .unwrap_or_else(|| "-".into()),
                        ]
                    })
                    .collect();
                if show_hosted && !rows.is_empty() {
                    println!();
                }
                if rows.is_empty() && private {
                    println!("No private models yet. Run `marin deploy` to serve one.");
                } else if !rows.is_empty() {
                    out.heading("Private Models");
                    out.table(&["MODEL", "STATUS", "GPUS", "REPLICAS", "ACTIVE"], &rows);
                }
            }
        }
        ModelCmd::Info { id } => {
            if client.has_oauth() && id.contains('/') {
                let v = client
                    .dashboard(
                        Method::GET,
                        &format!("/api/v1/private-models/{}", urlencoding(&id)),
                        None,
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                print_private_model(&v, out);
                return Ok(());
            }
            if client.has_oauth() {
                if let Ok(v) = client
                    .dashboard(
                        Method::GET,
                        &format!("/api/v1/private-models/{}", urlencoding(&id)),
                        None,
                    )
                    .await
                {
                    if out.emit_json(&v)? {
                        return Ok(());
                    }
                    print_private_model(&v, out);
                    return Ok(());
                }
                let all = client.dashboard(Method::GET, "/api/v1/models", None).await?;
                if let Some(found) = all["hosted"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|m| m["id"].as_str() == Some(id.as_str())))
                {
                    if out.emit_json(found)? {
                        return Ok(());
                    }
                    out.heading(found["id"].as_str().unwrap_or(&id));
                    println!("  name      {}", found["name"].as_str().unwrap_or("-"));
                    println!(
                        "  context   {} tokens",
                        found["context_length"].as_u64().unwrap_or(0)
                    );
                    println!("  price     {}", found["price"].as_str().unwrap_or("-"));
                    return Ok(());
                }
                return Err(CliFailure::not_found(format!("Model '{id}' not found.")).into());
            }
            let v = client
                .api(Method::GET, &format!("/v1/models/{id}"), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        ModelCmd::Offers => {
            let v = client
                .dashboard(Method::GET, "/api/v1/models/offers", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["gpus"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|g| {
                    vec![
                        g["gpu_kind"].as_str().unwrap_or("?").to_string(),
                        format!("{:.0} GB", g["vram_gb"].as_f64().unwrap_or(0.0)),
                        g["free_gpus"].as_u64().unwrap_or(0).to_string(),
                    ]
                })
                .collect();
            out.table(&["GPU", "VRAM", "FREE"], &rows);
        }
        ModelCmd::Deploy(args) => run_deploy(args, client, out).await?,
        ModelCmd::Scale {
            name,
            gpu,
            gpus_per_replica,
            min,
            max,
            concurrency,
            idle,
        } => {
            let current = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/private-models/{}", urlencoding(&name)),
                    None,
                )
                .await?;
            let cap = &current["capacity"];
            let scale_down_delay_s = match idle.as_deref() {
                Some(raw) => parse_duration_secs(raw)?,
                None => cap["scale_down_delay_s"].as_u64().unwrap_or(600) as u32,
            };
            let body = json!({
                "gpu_kind": gpu.unwrap_or_else(|| cap["gpu_kind"].as_str().unwrap_or("").to_string()),
                "gpus_per_replica": gpus_per_replica.unwrap_or_else(|| cap["gpus_per_replica"].as_u64().unwrap_or(1) as u32),
                "min_replicas": min.unwrap_or_else(|| cap["min_replicas"].as_u64().unwrap_or(0) as u32),
                "max_replicas": max.unwrap_or_else(|| cap["max_replicas"].as_u64().unwrap_or(1) as u32),
                "concurrency_target": concurrency.unwrap_or_else(|| cap["concurrency_target"].as_u64().unwrap_or(32) as u32),
                "scale_down_delay_s": scale_down_delay_s,
            });
            let v = client
                .dashboard(
                    Method::PUT,
                    &format!("/api/v1/private-models/{}/capacity", urlencoding(&name)),
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Updated scaling for {} (min {}, max {}, {}× {})",
                v["served_name"].as_str().unwrap_or(&name),
                v["capacity"]["min_replicas"].as_u64().unwrap_or(0),
                v["capacity"]["max_replicas"].as_u64().unwrap_or(1),
                v["capacity"]["gpus_per_replica"].as_u64().unwrap_or(1),
                v["capacity"]["gpu_kind"].as_str().unwrap_or("?"),
            ));
        }
        ModelCmd::Start { name } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/private-models/{}/start", urlencoding(&name)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Starting {} (status: {}).",
                v["served_name"].as_str().unwrap_or(&name),
                v["status"].as_str().unwrap_or("starting"),
            ));
        }
        ModelCmd::Stop { name } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/private-models/{}/stop", urlencoding(&name)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Stopped {}. Not using any GPUs, and not being billed. Run `marin model start {}` to serve again.",
                v["served_name"].as_str().unwrap_or(&name),
                v["served_name"].as_str().unwrap_or(&name),
            ));
        }
        ModelCmd::Rev { cmd } => run_rev(cmd, client, out).await?,
        ModelCmd::Rm { name } => {
            let v = client
                .dashboard(
                    Method::DELETE,
                    &format!("/api/v1/private-models/{}", urlencoding(&name)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Deleted private model {}.",
                v["served_name"].as_str().unwrap_or(&name)
            ));
        }
    }
    Ok(())
}

pub async fn run_deploy(args: DeployArgs, client: &MarinClient, out: &Output) -> Result<()> {
    let manifest_path = args.file.as_deref().or_else(|| {
        args.target
            .as_deref()
            .filter(|t| t.ends_with(".toml"))
            .map(std::path::Path::new)
    });
    let loaded = load_manifest(manifest_path)?;
    let mm = loaded.as_ref().and_then(|(_, m)| m.model.as_ref());

    let raw_source = args
        .target
        .as_deref()
        .filter(|t| !t.ends_with(".toml"))
        .map(str::to_string)
        .or_else(|| mm.map(|m| m.source.clone()))
        .ok_or_else(|| {
            CliFailure::validation(
                "Provide a deployment target (`hf:<org/repo>`, `ckpt:<job>/<name>`, container image) or a `marin.toml` with `[model]`.",
            )
        })?;

    let full_name = args
        .name
        .or_else(|| mm.map(|m| m.name.clone()))
        .ok_or_else(|| CliFailure::validation("Specify a model name with `--as <name>` or in `marin.toml`."))?;
    let bare_name = full_name
        .rsplit_once('/')
        .map(|(_, n)| n)
        .unwrap_or(&full_name)
        .to_string();

    let recipe = args.recipe.or_else(|| mm.and_then(|m| m.recipe.clone()));
    let merge = args.merge || mm.is_some_and(|m| m.merge);
    let source = build_source_json(
        &raw_source,
        recipe.as_deref(),
        merge,
        args.on_marin,
        args.port,
        &args.health_path,
    )?;

    let is_adapter = source["kind"].as_str() == Some("adapter");
    let capacity = if is_adapter {
        None
    } else {
        let gpu = args
            .gpu
            .or_else(|| mm.and_then(|m| m.gpu.clone()))
            .ok_or_else(|| {
                CliFailure::validation("Specify `--gpu <kind>` (or `gpu` in `marin.toml`).")
            })?;
        let idle_str = args
            .idle
            .or_else(|| mm.and_then(|m| m.scale_down_after.clone()))
            .unwrap_or_else(|| "10m".into());
        Some(json!({
            "gpu_kind": gpu,
            "gpus_per_replica": args.gpus_per_replica.or_else(|| mm.and_then(|m| m.gpus_per_replica)).unwrap_or(1),
            "min_replicas": args.min.or_else(|| mm.and_then(|m| m.min_replicas)).unwrap_or(0),
            "max_replicas": args.max.or_else(|| mm.and_then(|m| m.max_replicas)).unwrap_or(1),
            "concurrency_target": args.concurrency.or_else(|| mm.and_then(|m| m.requests_per_replica)).unwrap_or(32),
            "scale_down_delay_s": parse_duration_secs(&idle_str)?,
        }))
    };

    let mut env = mm.map(|m| m.env.clone()).unwrap_or_default();
    for item in &args.env {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| CliFailure::validation(format!("--env expects KEY=VALUE, got {item:?}")))?;
        env.insert(k.to_string(), v.to_string());
    }
    let mut secrets = BTreeMap::new();
    for item in &args.secrets {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| CliFailure::validation(format!("--secret expects KEY=VALUE, got {item:?}")))?;
        secrets.insert(k.to_string(), v.to_string());
    }

    let body = json!({
        "name": bare_name,
        "display_name": mm.and_then(|m| m.display_name.clone()),
        "source": source,
        "capacity": capacity,
        "env": env,
        "secrets": secrets,
    });
    let mut created = client
        .dashboard(Method::POST, "/api/v1/private-models", Some(body))
        .await?;
    let id = created["id"].as_str().unwrap_or("").to_string();
    let served_name = created["served_name"]
        .as_str()
        .unwrap_or(&full_name)
        .to_string();

    if args.watch && !id.is_empty() {
        eprintln!("Verifying {served_name}...");
        for _ in 0..180 {
            let st = created["status"].as_str().unwrap_or("");
            if matches!(st, "serving" | "scaled_to_zero" | "failed" | "stopped") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            created = client
                .dashboard(Method::GET, &format!("/api/v1/private-models/{id}"), None)
                .await?;
        }
    }

    if out.emit_json(&created)? {
        return Ok(());
    }
    if out.emit_quiet(&served_name) {
        return Ok(());
    }
    out.ok(&format!(
        "Deployed {served_name} (status: {})",
        created["status"].as_str().unwrap_or("checking")
    ));
    Ok(())
}

async fn run_rev(cmd: RevCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        RevCmd::Ls { name } => {
            let v = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/private-models/{}", urlencoding(&name)),
                    None,
                )
                .await?;
            if out.emit_json(&v["revisions"])? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["revisions"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|r| {
                    let active = if r["active"].as_bool().unwrap_or(false) {
                        out.accent("active")
                    } else {
                        String::new()
                    };
                    let tok_s = r["bench"]["levels"]
                        .as_array()
                        .and_then(|lvls| lvls.first())
                        .and_then(|l| l["output_tokens_per_s"].as_f64())
                        .map(|t| format!("{t:.0} tok/s"))
                        .unwrap_or_else(|| "-".into());
                    vec![
                        format!("rev-{}", r["number"].as_i64().unwrap_or(0)),
                        out.state_badge(r["state"].as_str().unwrap_or("?")),
                        active,
                        tok_s,
                        r["created_at"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            out.table(&["REVISION", "STATE", "TRAFFIC", "BENCHMARK", "CREATED"], &rows);
        }
        RevCmd::Push {
            name,
            source,
            recipe,
            merge,
            port,
            health_path,
            env,
            secrets,
        } => {
            let src = build_source_json(&source, recipe.as_deref(), merge, false, port, &health_path)?;
            let mut env_map = BTreeMap::new();
            for item in &env {
                let (k, v) = item
                    .split_once('=')
                    .ok_or_else(|| CliFailure::validation(format!("--env expects KEY=VALUE, got {item:?}")))?;
                env_map.insert(k.to_string(), v.to_string());
            }
            let mut sec_map = BTreeMap::new();
            for item in &secrets {
                let (k, v) = item
                    .split_once('=')
                    .ok_or_else(|| CliFailure::validation(format!("--secret expects KEY=VALUE, got {item:?}")))?;
                sec_map.insert(k.to_string(), v.to_string());
            }
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/private-models/{}/revisions", urlencoding(&name)),
                    Some(json!({ "source": src, "env": env_map, "secrets": sec_map })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Added revision rev-{} for {} (verifying).",
                v["latest_revision"].as_i64().unwrap_or(0),
                v["served_name"].as_str().unwrap_or(&name),
            ));
        }
        RevCmd::Promote { name, revision } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/private-models/{}/promote", urlencoding(&name)),
                    Some(json!({ "revision": revision })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Promoted rev-{revision} on {}.",
                v["served_name"].as_str().unwrap_or(&name)
            ));
        }
        RevCmd::Rollback { name } => {
            let current = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/private-models/{}", urlencoding(&name)),
                    None,
                )
                .await?;
            let active_rev = current["active_revision"].as_i64();
            let prev = current["revisions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| {
                    r["state"].as_str() == Some("passed")
                        && r["number"].as_i64() != active_rev
                })
                .filter_map(|r| r["number"].as_i64())
                .max()
                .ok_or_else(|| {
                    CliFailure::validation("No earlier verified revision available to roll back to.")
                })?;
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/private-models/{}/promote", urlencoding(&name)),
                    Some(json!({ "revision": prev })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Rolled back {} to rev-{prev}.",
                v["served_name"].as_str().unwrap_or(&name)
            ));
        }
    }
    Ok(())
}

fn build_source_json(
    raw: &str,
    recipe: Option<&str>,
    merge: bool,
    on_marin: bool,
    port: u16,
    health_path: &str,
) -> Result<Value> {
    if let Some(rest) = raw
        .strip_prefix("ckpt:")
        .or_else(|| raw.strip_prefix("checkpoint://"))
    {
        let (job, ckpt) = rest.split_once('/').ok_or_else(|| {
            CliFailure::validation("Checkpoint target must look like `ckpt:<job-id>/<checkpoint>`.")
        })?;
        if on_marin {
            return Ok(json!({ "kind": "adapter", "job": job, "checkpoint": ckpt }));
        }
        let base_recipe = recipe.ok_or_else(|| {
            CliFailure::validation(
                "Pass `--recipe <recipe>` for dedicated GPUs, or `--on-marin` for a LoRA adapter.",
            )
        })?;
        return Ok(json!({
            "kind": "checkpoint",
            "job": job,
            "checkpoint": ckpt,
            "base_recipe": base_recipe,
            "merge": merge,
        }));
    }
    if let Some(rest) = raw.strip_prefix("adapter:") {
        let (job, ckpt) = rest.split_once('/').ok_or_else(|| {
            CliFailure::validation("Adapter target must look like `adapter:<job-id>/<checkpoint>`.")
        })?;
        return Ok(json!({ "kind": "adapter", "job": job, "checkpoint": ckpt }));
    }
    if let Some(repo) = raw.strip_prefix("hf:") {
        let base_recipe = recipe.ok_or_else(|| {
            CliFailure::validation("Pass `--recipe <recipe>` when deploying Hugging Face weights.")
        })?;
        return Ok(json!({
            "kind": "weights",
            "repo": repo,
            "base_recipe": base_recipe,
        }));
    }
    Ok(json!({
        "kind": "container",
        "image": raw,
        "port": port,
        "health_path": health_path,
    }))
}

fn print_private_model(v: &Value, out: &Output) {
    out.heading(&format!(
        "{}  ({})",
        v["served_name"].as_str().unwrap_or("?"),
        v["id"].as_str().unwrap_or("?")
    ));
    println!(
        "  status     {}",
        out.state_badge(v["status"].as_str().unwrap_or("?"))
    );
    let cap = &v["capacity"];
    println!(
        "  capacity   {}× {} · min {} / max {} replicas",
        cap["gpus_per_replica"].as_u64().unwrap_or(0),
        cap["gpu_kind"].as_str().unwrap_or("shared"),
        cap["min_replicas"].as_u64().unwrap_or(0),
        cap["max_replicas"].as_u64().unwrap_or(0),
    );
    println!(
        "  replicas   {} ready / {} target ({} starting)",
        v["replicas"]["ready"].as_i64().unwrap_or(0),
        v["replicas"]["target"].as_i64().unwrap_or(0),
        v["replicas"]["starting"].as_i64().unwrap_or(0),
    );
    if let Some(detail) = v["detail"].as_str().filter(|s| !s.is_empty()) {
        println!("  detail     {detail}");
    }
}

fn urlencoding(s: &str) -> String {
    url::form_urlencoded::byte_serialize(s.as_bytes()).collect()
}
