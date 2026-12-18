//! `marin gpu` (alias `gpus`) — dedicated whole-GPU weekly rentals, pricing quotes,
//! direct root SSH (`marin gpu ssh`), and `~/.ssh/config` generation (`marin gpu ssh-config`).

use crate::auth::open_url_in_browser;
use crate::client::MarinClient;
use crate::output::{CliFailure, Output};
use anyhow::{Context, Result};
use clap::Subcommand;
use reqwest::Method;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Subcommand, Debug, Clone)]
pub enum GpuCmd {
    /// Show available GPU kinds, free capacity, and weekly rate bands
    Offers,
    /// Quote an upfront weekly GPU rental without holding capacity
    Quote {
        #[arg(long)]
        kind: String,
        #[arg(long)]
        count: u32,
        #[arg(long, default_value_t = 4)]
        weeks: u32,
    },
    /// Reserve whole GPUs for a multi-week term with root SSH access
    Rent {
        /// Rental label
        #[arg(long)]
        name: String,
        /// GPU kind (e.g. mi350x)
        #[arg(long)]
        kind: String,
        /// Number of GPUs
        #[arg(long)]
        count: u32,
        /// Rental term in weeks (1-26)
        #[arg(long, default_value_t = 4)]
        weeks: u32,
        /// OS image (defaults to Marin's recommended image)
        #[arg(long)]
        image: Option<String>,
        /// Path to an SSH public key file (repeatable; defaults to ~/.ssh/id_ed25519.pub)
        #[arg(long = "ssh-key")]
        ssh_keys: Vec<PathBuf>,
        /// Require all GPUs on a single server
        #[arg(long)]
        single_node: bool,
        /// Open payment checkout page automatically if a card balance is due
        #[arg(long)]
        open: bool,
    },
    /// List active and recent GPU rentals
    #[command(alias = "list")]
    Ls,
    /// Inspect one GPU rental and its machines / SSH endpoints
    Get { rental: String },
    /// Connect directly over SSH as root into a rented machine
    Ssh {
        /// Rental name or ID
        rental: String,
        /// Zero-based node index when a rental spans multiple servers
        #[arg(long, default_value_t = 0)]
        node: usize,
        /// Optional command to run over SSH
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Generate SSH config blocks (`Host marin-<name>`) for active rentals
    SshConfig {
        /// Write/update a managed Marin block in ~/.ssh/config
        #[arg(long)]
        write: bool,
    },
    /// Cancel an unpaid GPU rental order
    Cancel { rental: String },
}

pub async fn run(cmd: GpuCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        GpuCmd::Offers => {
            let v = client
                .dashboard(Method::GET, "/api/v1/gpus/offers", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["offers"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|o| {
                    let bands: Vec<String> = o["bands"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|b| {
                            format!(
                                "{}: {}",
                                b["label"].as_str().unwrap_or(""),
                                b["rate"].as_str().unwrap_or("")
                            )
                        })
                        .collect();
                    vec![
                        o["gpu_kind"].as_str().unwrap_or("?").to_string(),
                        format!("{:.0} GB", o["vram_gb"].as_f64().unwrap_or(0.0)),
                        o["free_gpus"].as_u64().unwrap_or(0).to_string(),
                        o["largest_block"].as_u64().unwrap_or(0).to_string(),
                        if bands.is_empty() {
                            "on request".into()
                        } else {
                            bands.join(" · ")
                        },
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No GPU rental offers available right now.");
            } else {
                out.table(&["GPU", "VRAM", "FREE", "MAX SINGLE", "RATES"], &rows);
            }
        }
        GpuCmd::Quote { kind, count, weeks } => {
            let v = client
                .dashboard(
                    Method::POST,
                    "/api/v1/gpus/quote",
                    Some(json!({
                        "gpu_kind": kind,
                        "gpu_count": count,
                        "weeks": weeks,
                    })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading(&format!(
                "Quote: {count}× {} for {weeks} week(s)",
                v["gpu_kind"].as_str().unwrap_or(&kind)
            ));
            println!("  rate        {}", v["rate"].as_str().unwrap_or("-"));
            println!("  gpu-hours   {}", v["gpu_hours"].as_i64().unwrap_or(0));
            println!("  total       {}", out.accent(v["total"].as_str().unwrap_or("-")));
            if let Some(c) = v["credit"].as_str() {
                println!("  credit      -{c}");
            }
            if let Some(card) = v["card"].as_str() {
                println!("  card due    {card}");
            }
        }
        GpuCmd::Rent {
            name,
            kind,
            count,
            weeks,
            image,
            ssh_keys,
            single_node,
            open,
        } => {
            let keys = load_ssh_pub_keys(&ssh_keys)?;
            let quote = client
                .dashboard(
                    Method::POST,
                    "/api/v1/gpus/quote",
                    Some(json!({
                        "gpu_kind": kind,
                        "gpu_count": count,
                        "weeks": weeks,
                    })),
                )
                .await?;
            let total_cents = quote["total_cents"].as_i64();
            let v = client
                .dashboard(
                    Method::POST,
                    "/api/v1/gpus/rent",
                    Some(json!({
                        "name": name,
                        "gpu_kind": kind,
                        "gpu_count": count,
                        "weeks": weeks,
                        "image": image,
                        "ssh_keys": keys,
                        "single_node": single_node,
                        "confirmed_total_cents": total_cents,
                    })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let r = &v["rental"];
            let rkey = r["key"].as_str().unwrap_or("");
            if out.emit_quiet(rkey) {
                return Ok(());
            }
            if let Some(pay_url) = v["payment_url"].as_str() {
                out.ok(&format!(
                    "Held {count}× {kind} for {weeks} week(s). Complete payment to start provisioning:"
                ));
                println!("  {pay_url}");
                if open {
                    let _ = open_url_in_browser(pay_url);
                }
            } else {
                out.ok(&format!(
                    "Reserved {count}× {kind} ({}) · status: {}",
                    r["name"].as_str().unwrap_or(&name),
                    v["status"].as_str().unwrap_or("active"),
                ));
                println!("Run `marin gpu ssh {}` once machines finish provisioning.", name);
            }
        }
        GpuCmd::Ls => {
            let v = client
                .dashboard(Method::GET, "/api/v1/gpus/rentals", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["rentals"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|r| {
                    vec![
                        r["key"].as_str().unwrap_or("?").to_string(),
                        r["name"].as_str().unwrap_or("?").to_string(),
                        format!(
                            "{}× {}",
                            r["gpu_count"].as_u64().unwrap_or(0),
                            r["gpu_kind"].as_str().unwrap_or("?")
                        ),
                        out.state_badge(r["state"].as_str().unwrap_or("?")),
                        format!("{}w", r["weeks"].as_u64().unwrap_or(0)),
                        r["ends_at"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No GPU rentals. Run `marin gpu offers` to see available hardware.");
            } else {
                out.table(&["KEY", "NAME", "GPUS", "STATE", "TERM", "ENDS"], &rows);
            }
        }
        GpuCmd::Get { rental } => {
            let v = client
                .dashboard(Method::GET, &format!("/api/v1/gpus/rentals/{rental}"), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading(&format!(
                "{}  ({}× {} · {})",
                v["name"].as_str().unwrap_or(&rental),
                v["gpu_count"].as_u64().unwrap_or(0),
                v["gpu_kind"].as_str().unwrap_or("?"),
                v["total"].as_str().unwrap_or("-")
            ));
            println!(
                "  state   {}",
                out.state_badge(v["state"].as_str().unwrap_or("?"))
            );
            println!("  image   {}", v["image"].as_str().unwrap_or("-"));
            println!("  ends    {}", v["ends_at"].as_str().unwrap_or("-"));
            let instances = v["instances"].as_array().cloned().unwrap_or_default();
            if !instances.is_empty() {
                println!();
                let rows: Vec<Vec<String>> = instances
                    .iter()
                    .enumerate()
                    .map(|(i, inst)| {
                        let ssh = inst.get("ssh").filter(|s| !s.is_null()).map(|s| {
                            format!(
                                "{}@{}:{}",
                                s["user"].as_str().unwrap_or("root"),
                                s["host"].as_str().unwrap_or("?"),
                                s["port"].as_u64().unwrap_or(22),
                            )
                        });
                        vec![
                            i.to_string(),
                            inst["hostname"].as_str().unwrap_or("-").to_string(),
                            out.state_badge(inst["state"].as_str().unwrap_or("?")),
                            format!("{} GPU", inst["gpus"].as_u64().unwrap_or(0)),
                            ssh.unwrap_or_else(|| "pending".into()),
                        ]
                    })
                    .collect();
                out.table(&["NODE", "HOST", "STATE", "GPUS", "SSH"], &rows);
            }
        }
        GpuCmd::Ssh {
            rental,
            node,
            command,
        } => {
            let v = client
                .dashboard(Method::GET, &format!("/api/v1/gpus/rentals/{rental}"), None)
                .await?;
            let instances = v["instances"].as_array().cloned().unwrap_or_default();
            let inst = instances.get(node).ok_or_else(|| {
                CliFailure::not_found(format!(
                    "Node #{node} not ready on rental '{rental}' (found {} instance(s)).",
                    instances.len()
                ))
            })?;
            let ssh = inst
                .get("ssh")
                .filter(|s| !s.is_null())
                .ok_or_else(|| {
                    CliFailure::validation(format!(
                        "Machine {} is still {} and has no SSH endpoint yet.",
                        inst["hostname"].as_str().unwrap_or("?"),
                        inst["state"].as_str().unwrap_or("provisioning"),
                    ))
                })?;
            let host = ssh["host"].as_str().unwrap_or("");
            let port = ssh["port"].as_u64().unwrap_or(22);
            let user = ssh["user"].as_str().unwrap_or("root");
            let mut ssh_cmd = std::process::Command::new("ssh");
            ssh_cmd.args(["-p", &port.to_string(), &format!("{user}@{host}")]);
            if !command.is_empty() {
                ssh_cmd.args(&command);
            }
            let status = ssh_cmd
                .status()
                .context("launch ssh (is OpenSSH installed?)")?;
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
        }
        GpuCmd::SshConfig { write } => {
            let v = client
                .dashboard(Method::GET, "/api/v1/gpus/rentals", None)
                .await?;
            let block = render_ssh_config(&v);
            if out.emit_json(&json!({ "ssh_config": block }))? {
                return Ok(());
            }
            if !write {
                if block.trim().is_empty() {
                    println!("# No active GPU rentals with SSH endpoints.");
                } else {
                    print!("{block}");
                }
                return Ok(());
            }
            let home = std::env::var_os("HOME").context("HOME is not set")?;
            let ssh_dir = PathBuf::from(home).join(".ssh");
            std::fs::create_dir_all(&ssh_dir)?;
            let config_path = ssh_dir.join("config");
            let existing = std::fs::read_to_string(&config_path).unwrap_or_default();
            let updated = upsert_managed_block(&existing, &block);
            std::fs::write(&config_path, updated)?;
            out.ok(&format!("Updated {}", config_path.display()));
        }
        GpuCmd::Cancel { rental } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/gpus/rentals/{rental}/cancel"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Cancelled rental {} (state: {}).",
                v["name"].as_str().unwrap_or(&rental),
                v["state"].as_str().unwrap_or("cancelled"),
            ));
        }
    }
    Ok(())
}

fn load_ssh_pub_keys(paths: &[PathBuf]) -> Result<Vec<String>> {
    let resolved: Vec<PathBuf> = if paths.is_empty() {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        let candidates = [
            PathBuf::from(&home).join(".ssh/id_ed25519.pub"),
            PathBuf::from(&home).join(".ssh/id_rsa.pub"),
        ];
        match candidates.into_iter().find(|p| p.is_file()) {
            Some(p) => vec![p],
            None => {
                return Err(CliFailure::validation(
                    "No SSH public key found. Pass --ssh-key ~/.ssh/id_ed25519.pub.",
                )
                .into());
            }
        }
    } else {
        paths.to_vec()
    };
    let mut keys = Vec::new();
    for p in resolved {
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("read SSH public key {}", p.display()))?;
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            keys.push(line.to_string());
        }
    }
    if keys.is_empty() {
        return Err(CliFailure::validation("SSH public key file was empty.").into());
    }
    Ok(keys)
}

fn sanitize_host_alias(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

pub fn render_ssh_config(rentals_val: &Value) -> String {
    let mut out = String::new();
    for r in rentals_val["rentals"].as_array().into_iter().flatten() {
        let name = sanitize_host_alias(r["name"].as_str().unwrap_or("gpu"));
        let instances = r["instances"].as_array().cloned().unwrap_or_default();
        for (i, inst) in instances.iter().enumerate() {
            let Some(ssh) = inst.get("ssh").filter(|s| !s.is_null()) else {
                continue;
            };
            let host = ssh["host"].as_str().unwrap_or("");
            let port = ssh["port"].as_u64().unwrap_or(22);
            let user = ssh["user"].as_str().unwrap_or("root");
            if host.is_empty() {
                continue;
            }
            let alias = if instances.len() == 1 {
                format!("marin-{name}")
            } else {
                format!("marin-{name}-{i}")
            };
            out.push_str(&format!(
                "Host {alias}\n  HostName {host}\n  Port {port}\n  User {user}\n\n"
            ));
        }
    }
    out
}

pub fn upsert_managed_block(existing: &str, block: &str) -> String {
    const START: &str = "# >>> marin gpu rentals >>>";
    const END: &str = "# <<< marin gpu rentals <<<";
    let wrapped = format!("{START}\n{block}{END}\n");
    if let (Some(s), Some(e)) = (existing.find(START), existing.find(END)) {
        let after_end = e + END.len();
        let tail = existing[after_end..].trim_start_matches('\n');
        let mut out = existing[..s].to_string();
        out.push_str(&wrapped);
        if !tail.is_empty() {
            out.push_str(tail);
        }
        out
    } else {
        let mut out = existing.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&wrapped);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_and_upserts_ssh_config() {
        let data = json!({
            "rentals": [{
                "name": "mi350x-01",
                "instances": [{
                    "ssh": {"host": "10.0.0.5", "port": 2222, "user": "root"}
                }]
            }]
        });
        let block = render_ssh_config(&data);
        assert!(block.contains("Host marin-mi350x-01"));
        assert!(block.contains("Port 2222"));

        let first = upsert_managed_block("Host foo\n  HostName bar\n", &block);
        let second = upsert_managed_block(&first, "Host marin-new\n  HostName 1.2.3.4\n\n");
        assert!(second.contains("Host foo"));
        assert!(second.contains("Host marin-new"));
        assert!(!second.contains("Host marin-mi350x-01"));
    }
}
