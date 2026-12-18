//! `marin sandbox` (alias `sbx`) — isolated KVM sandboxes, exec, live noVNC view,
//! interactive shell, snapshot reset, and ephemeral LUKS key burn on delete.

use crate::auth::open_url_in_browser;
use crate::client::MarinClient;
use crate::manifest::parse_ttl_hours;
use crate::output::{CliFailure, Output};
use anyhow::{Context, Result};
use clap::Subcommand;
use reqwest::Method;
use serde_json::json;
use std::path::PathBuf;

#[derive(Subcommand, Debug, Clone)]
pub enum SandboxCmd {
    /// List active and recent KVM sandboxes
    #[command(alias = "list")]
    Ls {
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
    /// Inspect one sandbox's specs, network policy, and bridge status
    #[command(alias = "inspect")]
    Get { id: String },
    /// Create a new isolated KVM sandbox
    Create {
        /// Sandbox name (auto-generated if omitted)
        name: Option<String>,
        /// Template: `linux_desktop`, `security_room`, or `custom`
        #[arg(long, default_value = "security_room")]
        template: String,
        /// vCPU tier: `2`, `4`, `8`, or `16`
        #[arg(long, default_value_t = 2)]
        vcpus: u32,
        /// Air-gapped network mode (zero outbound internet; inference bridge still works)
        #[arg(long)]
        air_gapped: bool,
        /// Allowed egress HTTPS hostname (repeatable; enables `allowlist` mode)
        #[arg(long = "allow-host")]
        allow_hosts: Vec<String>,
        /// Auto-wipe TTL (e.g. `2h`, `4h`, `24h`)
        #[arg(long, default_value = "4h")]
        ttl: String,
        /// Path to SSH public key file (repeatable)
        #[arg(long = "ssh-key")]
        ssh_keys: Vec<PathBuf>,
        /// Wait until the KVM guest reaches `running` / `ready`
        #[arg(short, long)]
        watch: bool,
    },
    /// Run a command inside a running sandbox (propagates guest exit code)
    Exec {
        /// Sandbox ID or name
        id: String,
        /// Command timeout in seconds
        #[arg(long, default_value_t = 60)]
        timeout: u32,
        /// Command argv (pass after `--`)
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Open an interactive shell inside a sandbox over SSH
    Shell {
        /// Sandbox ID or name
        id: String,
    },
    /// Mint a 1-hour scoped live-view connect token (default port 6080 for noVNC)
    #[command(alias = "open")]
    View {
        /// Sandbox ID or name
        id: String,
        /// Guest internal port (6080 for noVNC desktop)
        #[arg(long, default_value_t = 6080)]
        port: u16,
        /// Open the live-view URL directly in your browser
        #[arg(long)]
        open: bool,
    },
    /// Reset the sandbox guest disk back to its clean initial snapshot
    Reset { id: String },
    /// Destroy the sandbox, revoke tokens, and burn the ephemeral LUKS disk key
    #[command(alias = "delete", alias = "kill")]
    Rm { id: String },
}

pub async fn run(cmd: SandboxCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        SandboxCmd::Ls { limit } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/sandboxes?limit={limit}"),
                    &format!("/api/v1/sandboxes?limit={limit}"),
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
                .map(|s| {
                    let id = s["id"].as_str().unwrap_or("?").to_string();
                    vec![
                        id,
                        s["name"].as_str().unwrap_or("?").to_string(),
                        s["template"].as_str().unwrap_or("-").to_string(),
                        out.state_badge(s["state"].as_str().unwrap_or("?")),
                        format!("{} vCPU", s["vcpus"].as_u64().unwrap_or(0)),
                        s["network_mode"].as_str().unwrap_or("-").to_string(),
                        s["expires_at"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            if out.quiet {
                for s in v["data"].as_array().into_iter().flatten() {
                    if let Some(id) = s["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            if rows.is_empty() {
                println!("No active sandboxes. Run `marin sandbox create` to launch one.");
            } else {
                out.table(
                    &["ID", "NAME", "TEMPLATE", "STATE", "SIZE", "NETWORK", "EXPIRES"],
                    &rows,
                );
            }
        }
        SandboxCmd::Get { id } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/sandboxes/{id}"),
                    &format!("/api/v1/sandboxes/{id}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet(v["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.heading(&format!(
                "{}  ({})",
                v["name"].as_str().unwrap_or("?"),
                v["id"].as_str().unwrap_or(&id)
            ));
            println!(
                "  state      {}",
                out.state_badge(v["state"].as_str().unwrap_or("?"))
            );
            println!("  template   {}", v["template"].as_str().unwrap_or("-"));
            println!(
                "  specs      {} vCPU · {} GB RAM · {} GB disk",
                v["vcpus"].as_u64().unwrap_or(0),
                v["memory_gb"].as_u64().unwrap_or(0),
                v["disk_gb"].as_u64().unwrap_or(0),
            );
            println!("  network    {}", v["network_mode"].as_str().unwrap_or("-"));
            println!("  bridge     http://169.254.169.250/v1 (no guest API keys)");
            println!("  expires    {}", v["expires_at"].as_str().unwrap_or("-"));
        }
        SandboxCmd::Create {
            name,
            template,
            vcpus,
            air_gapped,
            allow_hosts,
            ttl,
            ssh_keys,
            watch,
        } => {
            if ![2, 4, 8, 16].contains(&vcpus) {
                return Err(CliFailure::validation("vcpus must be 2, 4, 8, or 16.").into());
            }
            let ttl_hours = parse_ttl_hours(&ttl)?;
            let network_mode = if !allow_hosts.is_empty() && !air_gapped {
                "allowlist"
            } else {
                "air_gapped"
            };
            let mut key_lines = Vec::new();
            for path in ssh_keys {
                let raw = std::fs::read_to_string(&path)
                    .with_context(|| format!("read SSH key {}", path.display()))?;
                for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    key_lines.push(line.to_string());
                }
            }
            let sbx_name = name.unwrap_or_else(|| {
                let ts = chrono::Utc::now().timestamp() % 100_000;
                format!("sbx-{ts}")
            });
            let body = json!({
                "name": sbx_name,
                "template": template,
                "vcpus": vcpus,
                "network_mode": network_mode,
                "allowlist_hosts": allow_hosts,
                "ttl_hours": ttl_hours,
                "ssh_keys": key_lines,
            });
            let mut created = client
                .compute(Method::POST, "/v1/sandboxes", "/api/v1/sandboxes", Some(body))
                .await?;
            let id = created["id"].as_str().unwrap_or("").to_string();
            if watch && !id.is_empty() {
                for _ in 0..120 {
                    let st = created["state"].as_str().unwrap_or("");
                    if matches!(st, "running" | "ready" | "failed" | "destroyed") {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    created = client
                        .compute(
                            Method::GET,
                            &format!("/v1/sandboxes/{id}"),
                            &format!("/api/v1/sandboxes/{id}"),
                            None,
                        )
                        .await?;
                }
            }
            if out.emit_json(&created)? {
                return Ok(());
            }
            if out.emit_quiet(&id) {
                return Ok(());
            }
            out.ok(&format!(
                "Sandbox {} ({}) — {} · {} · bridge 169.254.169.250 active",
                created["name"].as_str().unwrap_or(&sbx_name),
                id,
                created["state"].as_str().unwrap_or("provisioning"),
                network_mode,
            ));
        }
        SandboxCmd::Exec {
            id,
            timeout,
            command,
        } => {
            let body = json!({
                "command": command,
                "timeout_secs": timeout,
            });
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/sandboxes/{id}/exec"),
                    &format!("/api/v1/sandboxes/{id}/exec"),
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if let Some(stdout) = v["stdout"].as_str()
                && !stdout.is_empty()
            {
                print!("{stdout}");
            }
            if let Some(stderr) = v["stderr"].as_str()
                && !stderr.is_empty()
            {
                eprint!("{stderr}");
            }
            let code = v["exit_code"].as_i64().unwrap_or(0) as i32;
            if code != 0 {
                std::process::exit(code);
            }
        }
        SandboxCmd::Shell { id } => {
            let v = client
                .compute(
                    Method::GET,
                    &format!("/v1/sandboxes/{id}"),
                    &format!("/api/v1/sandboxes/{id}"),
                    None,
                )
                .await?;
            let host = v["ssh_host"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    CliFailure::validation(
                        "This sandbox does not expose an SSH endpoint yet; use `marin sandbox exec <id> -- <cmd>`.",
                    )
                })?;
            let port = v["ssh_port"].as_u64().unwrap_or(22);
            let login = v["ssh_login"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("root");
            let target = if login.contains('@') {
                login.to_string()
            } else {
                format!("{login}@{host}")
            };
            let status = std::process::Command::new("ssh")
                .args(["-p", &port.to_string(), &target])
                .status()
                .context("launch ssh (is OpenSSH installed?)")?;
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
        }
        SandboxCmd::View { id, port, open } => {
            let body = json!({ "port": port });
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/sandboxes/{id}/connect-token"),
                    &format!("/api/v1/sandboxes/{id}/connect-token"),
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let url = v["url"].as_str().unwrap_or("");
            if out.emit_quiet(url) {
                return Ok(());
            }
            if open && !url.is_empty() {
                open_url_in_browser(url)?;
                out.ok(&format!(
                    "Opened live view (port {port}, expires {})",
                    v["expires_at"].as_str().unwrap_or("in 1h")
                ));
            } else {
                out.ok(&format!(
                    "Minted 1h connect token for port {port} (expires {})",
                    v["expires_at"].as_str().unwrap_or("")
                ));
                println!("  {url}");
            }
        }
        SandboxCmd::Reset { id } => {
            let v = client
                .compute(
                    Method::POST,
                    &format!("/v1/sandboxes/{id}/reset"),
                    &format!("/api/v1/sandboxes/{id}/reset"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Reset sandbox {} to clean initial snapshot.",
                v["name"].as_str().unwrap_or(&id)
            ));
        }
        SandboxCmd::Rm { id } => {
            let v = client
                .compute(
                    Method::DELETE,
                    &format!("/v1/sandboxes/{id}"),
                    &format!("/api/v1/sandboxes/{id}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!(
                "Destroyed sandbox {} · ephemeral LUKS disk key burned.",
                v["name"].as_str().unwrap_or(&id)
            ));
        }
    }
    Ok(())
}
