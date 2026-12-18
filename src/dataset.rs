//! `marin dataset` (alias `datasets`) — create, resumable 32 MB chunked uploads
//! (up to 50 GB/file), remote imports, sealing/validation, unsealing, and deletion.

use crate::client::MarinClient;
use crate::output::{CliFailure, Output, human_bytes};
use anyhow::{Context, Result, bail};
use clap::Subcommand;
use reqwest::{Client, Method, StatusCode};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncSeekExt};

#[derive(Subcommand, Debug, Clone)]
pub enum DatasetCmd {
    /// List training datasets
    #[command(alias = "list")]
    Ls,
    /// Inspect a dataset, its files, and format check results
    Get { id: String },
    /// Create a new open dataset
    Create {
        name: String,
        #[arg(long)]
        description: Option<String>,
    },
    /// Upload files or entire directory trees (resumable, chunked, up to 50 GB/file)
    Push {
        /// Dataset ID or name (pass `--create` to create when missing)
        dataset: String,
        /// Local files or directories to upload
        paths: Vec<PathBuf>,
        /// Create the dataset if missing
        #[arg(long)]
        create: bool,
        /// Seal the dataset once all files finish uploading
        #[arg(long)]
        seal: bool,
        /// Chunk size in MB for resumable Content-Range uploads
        #[arg(long, default_value_t = 32)]
        chunk_mb: u64,
    },
    /// Import a file from a public HTTPS or Hugging Face URL into an open dataset
    Import {
        dataset: String,
        url: String,
        /// Destination file path inside the dataset
        #[arg(long)]
        path: Option<String>,
        /// Seal after queuing import
        #[arg(long)]
        seal: bool,
    },
    /// Seal a dataset (read-only + triggers format validation)
    Seal { id: String },
    /// Re-open a sealed dataset to add or remove files
    Unseal { id: String },
    /// Delete a dataset or one file inside an open dataset
    #[command(alias = "delete")]
    Rm {
        id: String,
        /// Remove only a single file path inside the dataset
        #[arg(long)]
        file: Option<String>,
    },
}

pub async fn run(cmd: DatasetCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        DatasetCmd::Ls => {
            let v = client
                .compute(
                    Method::GET,
                    "/v1/training/datasets",
                    "/api/v1/training/datasets",
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.quiet {
                for d in v["data"].as_array().into_iter().flatten() {
                    if let Some(id) = d["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["data"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|d| {
                    let state = d["state"]
                        .as_str()
                        .unwrap_or_else(|| if d["sealed"].as_bool().unwrap_or(false) { "sealed" } else { "open" });
                    let files = d["files"].as_array().map_or(0, Vec::len);
                    vec![
                        d["id"].as_str().unwrap_or("?").to_string(),
                        d["name"].as_str().unwrap_or("?").to_string(),
                        out.state_badge(state),
                        files.to_string(),
                        human_bytes(d["size_bytes"].as_u64().unwrap_or(0)),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No datasets yet. Run `marin dataset push <name> ./data --create --seal`.");
            } else {
                out.table(&["ID", "NAME", "STATE", "FILES", "SIZE"], &rows);
            }
        }
        DatasetCmd::Get { id } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/training/datasets/{id}"),
                    &format!("/api/v1/training/datasets/{id}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading(&format!(
                "{}  ({})",
                v["name"].as_str().unwrap_or(&id),
                v["id"].as_str().unwrap_or(&id)
            ));
            let state = v["state"]
                .as_str()
                .unwrap_or_else(|| if v["sealed"].as_bool().unwrap_or(false) { "sealed" } else { "open" });
            println!("  state   {}", out.state_badge(state));
            println!(
                "  size    {}",
                human_bytes(v["size_bytes"].as_u64().unwrap_or(0))
            );
            if let Some(chk) = v.get("check").filter(|c| !c.is_null()) {
                println!(
                    "  check   {} · format: {} · rows: {}",
                    chk["state"].as_str().unwrap_or("-"),
                    chk["format"].as_str().unwrap_or("-"),
                    chk["rows"].as_u64().map(|r| r.to_string()).unwrap_or_else(|| "-".into()),
                );
            }
            let files: Vec<Vec<String>> = v["files"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|f| {
                    vec![
                        f["path"].as_str().unwrap_or("?").to_string(),
                        human_bytes(f["size"].as_u64().unwrap_or(0)),
                    ]
                })
                .collect();
            if !files.is_empty() {
                println!();
                out.table(&["FILE", "SIZE"], &files);
            }
        }
        DatasetCmd::Create { name, description } => {
            let body = json!({ "name": name, "description": description });
            let v = client
                .compute(
                    Method::POST,
                    "/v1/training/datasets",
                    "/api/v1/training/datasets",
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let id = v["id"].as_str().unwrap_or("");
            if out.emit_quiet(id) {
                return Ok(());
            }
            out.ok(&format!(
                "Created dataset {} ({id}).",
                v["name"].as_str().unwrap_or(&name)
            ));
        }
        DatasetCmd::Push {
            dataset,
            paths,
            create,
            seal,
            chunk_mb,
        } => {
            if paths.is_empty() {
                return Err(CliFailure::validation(
                    "Provide at least one local file or directory to push.",
                )
                .into());
            }
            let files = collect_local_files(&paths)?;
            if files.is_empty() {
                return Err(CliFailure::validation("No files found under the given paths.").into());
            }
            let list = client
                .compute(
                    Method::GET,
                    "/v1/training/datasets",
                    "/api/v1/training/datasets",
                    None,
                )
                .await?;
            let ds_id = if let Some(found) = list["data"].as_array().and_then(|arr| {
                arr.iter().find(|d| {
                    d["id"].as_str() == Some(dataset.as_str())
                        || d["name"].as_str() == Some(dataset.as_str())
                })
            }) {
                found["id"].as_str().unwrap_or(&dataset).to_string()
            } else if create {
                let made = client
                    .compute(
                        Method::POST,
                        "/v1/training/datasets",
                        "/api/v1/training/datasets",
                        Some(json!({ "name": dataset })),
                    )
                    .await?;
                made["id"]
                    .as_str()
                    .context("missing dataset id")?
                    .to_string()
            } else {
                return Err(CliFailure::not_found(format!(
                    "Dataset {dataset:?} not found (pass --create to create first)."
                ))
                .into());
            };

            let chunk_bytes = chunk_mb.max(1) * 1024 * 1024;
            let total = files.len();
            let mut uploaded = 0usize;
            for (i, (local, rel)) in files.iter().enumerate() {
                eprintln!("[{}/{}] hashing {rel}...", i + 1, total);
                let (size, sha) = sha256_file(local).await?;
                if size == 0 {
                    eprintln!("  skipping empty file {rel}");
                    continue;
                }
                let u = client
                    .compute(
                        Method::POST,
                        &format!("/v1/training/datasets/{ds_id}/uploads"),
                        &format!("/api/v1/training/datasets/{ds_id}/uploads"),
                        Some(json!({ "path": rel, "size": size, "sha256": sha })),
                    )
                    .await?;
                let url = u["url"].as_str().context("missing upload url")?;
                upload_chunked(&client.http, url, local, size, chunk_bytes).await?;
                uploaded += 1;
            }
            let final_val = if seal {
                client
                    .compute(
                        Method::POST,
                        &format!("/v1/training/datasets/{ds_id}/seal"),
                        &format!("/api/v1/training/datasets/{ds_id}/seal"),
                        None,
                    )
                    .await?
            } else {
                json!({ "id": ds_id, "uploaded": uploaded, "sealed": false })
            };
            if out.emit_json(&final_val)? {
                return Ok(());
            }
            if out.emit_quiet(&ds_id) {
                return Ok(());
            }
            if seal {
                out.ok(&format!("Uploaded {uploaded} file(s) and sealed dataset {ds_id}."));
            } else {
                out.ok(&format!(
                    "Uploaded {uploaded} file(s) to {ds_id}. Run `marin dataset seal {ds_id}` when ready."
                ));
            }
        }
        DatasetCmd::Import {
            dataset,
            url,
            path,
            seal,
        } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/datasets/{dataset}/imports"),
                    &format!("/api/v1/training/datasets/{dataset}/imports"),
                    Some(json!({ "url": url, "path": path })),
                )
                .await?;
            if seal {
                let _ = client
                    .compute(
                        Method::POST,
                        &format!("/v1/training/datasets/{dataset}/seal"),
                        &format!("/api/v1/training/datasets/{dataset}/seal"),
                        None,
                    )
                    .await;
            }
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Queued import into {dataset} (state: {}).",
                v["state"].as_str().unwrap_or("fetching")
            ));
        }
        DatasetCmd::Seal { id } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/datasets/{id}/seal"),
                    &format!("/api/v1/training/datasets/{id}/seal"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Sealed dataset {id}."));
        }
        DatasetCmd::Unseal { id } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/training/datasets/{id}/unseal"),
                    &format!("/api/v1/training/datasets/{id}/unseal"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Unsealed dataset {id}."));
        }
        DatasetCmd::Rm { id, file } => {
            let v = if let Some(path) = file {
                client
                    .compute(
                        Method::DELETE,
                        &format!("/v1/training/datasets/{id}/files/{path}"),
                        &format!("/api/v1/training/datasets/{id}/files/{path}"),
                        None,
                    )
                    .await?
            } else {
                client
                    .compute(
                        Method::DELETE,
                        &format!("/v1/training/datasets/{id}"),
                        &format!("/api/v1/training/datasets/{id}"),
                        None,
                    )
                    .await?
            };
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Deleted dataset target {id}."));
        }
    }
    Ok(())
}

pub async fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let mut f = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("open {}", path.display()))?;
    let size = f.metadata().await?.len();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok((size, hex_lower(&hasher.finalize())))
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 0x0f)]));
    }
    out
}

pub fn valid_store_path(p: &str) -> bool {
    !p.is_empty()
        && !p.ends_with(".part")
        && p.len() <= 512
        && p.split('/').count() <= 16
        && p.split('/').all(|c| {
            !c.is_empty()
                && c.len() <= 255
                && c != "."
                && c != ".."
                && c.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-+=".contains(&b))
        })
}

fn collect_local_files(paths: &[PathBuf]) -> Result<Vec<(PathBuf, String)>> {
    let mut out = Vec::new();
    for root in paths {
        if !root.exists() {
            bail!("path does not exist: {}", root.display());
        }
        if root.is_file() {
            let name = root
                .file_name()
                .and_then(|n| n.to_str())
                .context("non-UTF-8 file name")?;
            out.push((root.clone(), sanitize_rel(name)?));
        } else if root.is_dir() {
            let mut stack = vec![root.clone()];
            while let Some(dir) = stack.pop() {
                for entry in std::fs::read_dir(&dir)? {
                    let entry = entry?;
                    let p = entry.path();
                    let name = entry.file_name();
                    if name.to_string_lossy().starts_with('.') {
                        continue;
                    }
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.is_file() {
                        let rel = p.strip_prefix(root).unwrap_or(&p);
                        let rel_str = rel
                            .components()
                            .filter_map(|c| match c {
                                std::path::Component::Normal(s) => s.to_str(),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("/");
                        out.push((p, sanitize_rel(&rel_str)?));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(out)
}

fn sanitize_rel(rel: &str) -> Result<String> {
    let cleaned = rel
        .split('/')
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .map(|seg| {
            seg.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+' | '=') {
                        c
                    } else {
                        '-'
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/");
    if !valid_store_path(&cleaned) {
        bail!("path {rel:?} cannot be mapped to a valid Marin store path");
    }
    Ok(cleaned)
}

async fn upload_chunked(
    http: &Client,
    url: &str,
    local: &Path,
    size: u64,
    chunk_bytes: u64,
) -> Result<()> {
    let mut f = tokio::fs::File::open(local).await?;
    let mut offset = 0u64;
    let chunk_size = chunk_bytes.max(1024 * 1024);
    let mut retries = 0u32;
    while offset < size {
        let len = (size - offset).min(chunk_size);
        let mut buf = vec![0u8; len as usize];
        f.seek(std::io::SeekFrom::Start(offset)).await?;
        f.read_exact(&mut buf).await?;
        let end = offset + len - 1;
        let mut req = http.put(url).body(buf);
        if size > chunk_size || offset > 0 {
            req = req.header("content-range", format!("bytes {offset}-{end}/{size}"));
        }
        let res = req.send().await?;
        match res.status() {
            StatusCode::CREATED => break,
            StatusCode::ACCEPTED => {
                offset = res
                    .headers()
                    .get("upload-offset")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(offset + len);
                retries = 0;
                eprint!(
                    "\r  {} / {} ({:.0}%)   ",
                    human_bytes(offset),
                    human_bytes(size),
                    offset as f64 * 100.0 / size as f64
                );
                let _ = std::io::stderr().flush();
            }
            StatusCode::CONFLICT if retries < 5 => {
                if let Some(have) = res
                    .headers()
                    .get("upload-offset")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    offset = have;
                    retries += 1;
                    continue;
                }
                bail!("upload conflict: {}", res.text().await.unwrap_or_default());
            }
            other => {
                bail!(
                    "upload failed (HTTP {}): {}",
                    other.as_u16(),
                    res.text().await.unwrap_or_default()
                );
            }
        }
    }
    eprintln!(
        "\r  {} / {} (100%)   ",
        human_bytes(size),
        human_bytes(size)
    );
    Ok(())
}
