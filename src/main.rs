//! `marin` — unified command-line interface for Marin's AI compute platform:
//! Zero Data Retention inference, private model serving, fine-tuning & custom
//! training jobs, resumable datasets, isolated KVM sandboxes, weekly dedicated
//! GPU rentals, and offline AMD ROCm migration tooling.

mod account;
mod agent;
mod auth;
mod chat;
mod client;
mod connect;
mod dataset;
mod gpu;
mod manifest;
mod model;
mod output;
mod rocm;
mod sandbox;
mod train;

use clap::{Parser, Subcommand};
use client::MarinClient;
use output::{CliFailure, EXIT_GENERAL, Output};

#[derive(Parser)]
#[command(
    name = "marin",
    version,
    about = "Marin CLI — ZDR inference, private models, training, KVM sandboxes & dedicated GPUs",
    after_help = "GLOBAL EXAMPLES:\n  marin login\n  marin status\n  marin dataset push support-v2 ./jsonl --create --seal\n  marin train finetune --base qwen4-35b-a3b --data support-v2 --lora --watch\n  marin sandbox create cu-01 --template linux_desktop --air-gapped --ttl 2h\n  marin gpu ssh mi350x-01\n  marin rocm check ."
)]
struct Cli {
    /// Public inference/compute API base URL (env: MARIN_API_URL)
    #[arg(long, global = true)]
    api_url: Option<String>,
    /// Dashboard control-plane URL (env: MARIN_DASHBOARD_URL)
    #[arg(long, global = true)]
    dashboard_url: Option<String>,
    /// Marin API key for headless CI or inference (env: MARIN_API_KEY)
    #[arg(long, global = true)]
    api_key: Option<String>,
    /// Override active organization for this command
    #[arg(long, global = true)]
    org: Option<String>,
    /// Output machine-readable JSON
    #[arg(long, global = true)]
    json: bool,
    /// Filter JSON output with a jq-style expression (e.g. `.models[].id`)
    #[arg(long, global = true)]
    jq: Option<String>,
    /// Emit bare resource IDs only for shell pipelines
    #[arg(short, long, global = true)]
    quiet: bool,
    /// Disable ANSI colors
    #[arg(long, global = true)]
    no_color: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    // --- Hero shortcuts ---
    /// Sign in to Marin via browser OAuth (PKCE) or store an API key
    Login {
        /// Store an API key directly instead of opening browser OAuth
        #[arg(long)]
        key: Option<String>,
        /// Print the sign-in URL instead of opening a browser automatically
        #[arg(long)]
        no_browser: bool,
    },
    /// Sign out and revoke local Marin CLI credentials
    Logout {
        /// Clear all saved organization sessions
        #[arg(long)]
        all: bool,
    },
    /// Show the currently signed-in account and organization
    Whoami,
    /// Single-screen snapshot of org, credits, active models, training, sandboxes & GPUs
    Status,
    /// Interactive or stdin-piped Zero Data Retention inference against any model
    Chat(chat::ChatArgs),
    /// Deploy weights, a LoRA checkpoint, or a container as a private model
    Deploy(model::DeployArgs),
    /// Configure coding agents and tools (`claude-code`, `opencode`, `aider`, `mcp`, `env`)
    Connect(connect::ConnectArgs),

    // --- Compute & AI pillars ---
    /// Catalog models and private model serving, scaling, and revisions
    #[command(alias = "models")]
    Model {
        #[command(subcommand)]
        cmd: model::ModelCmd,
    },
    /// Managed SFT/DPO fine-tuning, custom training jobs, checkpoints, and capacity
    Train {
        #[command(subcommand)]
        cmd: train::TrainCmd,
    },
    /// Create, push (resumable 50 GB/file), import, seal, and manage training datasets
    #[command(alias = "datasets")]
    Dataset {
        #[command(subcommand)]
        cmd: dataset::DatasetCmd,
    },
    /// Isolated KVM sandboxes, exec, live noVNC view, reset, and LUKS wipe
    #[command(alias = "sandboxes", alias = "sbx")]
    Sandbox {
        #[command(subcommand)]
        cmd: sandbox::SandboxCmd,
    },
    /// Dedicated whole-GPU weekly rentals, quotes, root SSH, and SSH config
    #[command(alias = "gpus")]
    Gpu {
        #[command(subcommand)]
        cmd: gpu::GpuCmd,
    },

    // --- Platform & tooling ---
    /// Scan repositories for CUDA-to-ROCm compatibility and scaffold MI350X configs (offline)
    Rocm {
        #[command(subcommand)]
        cmd: rocm::RocmCmd,
    },
    /// Manage API keys, rotation, per-key limits, and organization model policy
    #[command(alias = "keys")]
    Key {
        #[command(subcommand)]
        cmd: account::KeyCmd,
    },
    /// List/switch organizations, set namespace, inspect members and audit activity
    #[command(alias = "orgs")]
    Org {
        #[command(subcommand)]
        cmd: account::OrgCmd,
    },
    /// Inspect prepaid credits, daily token & GPU usage, invoices, and live pricing
    Billing {
        #[command(subcommand)]
        cmd: account::BillingCmd,
    },

    // --- Backwards-compatible aliases from marin-cli v1 ---
    #[command(hide = true, alias = "job")]
    Jobs {
        #[command(subcommand)]
        cmd: train::JobsCmd,
    },
    #[command(hide = true, alias = "checkpoint")]
    Checkpoints {
        #[command(subcommand)]
        cmd: train::CheckpointsCmd,
    },
    #[command(hide = true)]
    Offers,
    #[command(hide = true)]
    Storage,

    // --- Internal Marin Agents v1 (hidden from public --help) ---
    #[command(hide = true, alias = "agents")]
    Agent {
        #[command(subcommand)]
        cmd: agent::AgentCmd,
    },
    #[command(hide = true, alias = "swarms")]
    Swarm {
        #[command(subcommand)]
        cmd: agent::SwarmCmd,
    },
    #[command(hide = true, alias = "connectors")]
    Connector {
        #[command(subcommand)]
        cmd: agent::ConnectorCmd,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let out = Output::new(cli.json, cli.jq.clone(), cli.quiet, cli.no_color);
    if let Err(err) = dispatch(cli, &out).await {
        if let Some(f) = err.downcast_ref::<CliFailure>() {
            eprintln!("error: {}", f.message);
            std::process::exit(f.code);
        }
        eprintln!("error: {err:#}");
        std::process::exit(EXIT_GENERAL);
    }
}

async fn dispatch(cli: Cli, out: &Output) -> anyhow::Result<()> {
    // 100% offline commands (no network or credentials required).
    if let Command::Rocm { cmd } = cli.command {
        let code = rocm::run(cmd, out.json)?;
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    match cli.command {
        Command::Rocm { .. } => unreachable!(),
        Command::Login { key, no_browser } => {
            auth::run_login(
                cli.dashboard_url,
                cli.api_url,
                key.or(cli.api_key),
                no_browser,
                out,
            )
            .await
        }
        Command::Logout { all } => auth::run_logout(all, out).await,
        other => {
            let client =
                MarinClient::from_env(cli.api_url, cli.dashboard_url, cli.api_key, cli.org)?;
            match other {
                Command::Whoami => account::run_whoami(&client, out).await,
                Command::Status => account::run_status(&client, out).await,
                Command::Chat(args) => chat::run(args, &client, out).await,
                Command::Deploy(args) => model::run_deploy(args, &client, out).await,
                Command::Connect(args) => connect::run(args, &client, out).await,
                Command::Model { cmd } => model::run(cmd, &client, out).await,
                Command::Train { cmd } => train::run_train(cmd, &client, out).await,
                Command::Dataset { cmd } => dataset::run(cmd, &client, out).await,
                Command::Sandbox { cmd } => sandbox::run(cmd, &client, out).await,
                Command::Gpu { cmd } => gpu::run(cmd, &client, out).await,
                Command::Key { cmd } => account::run_key(cmd, &client, out).await,
                Command::Org { cmd } => account::run_org(cmd, &client, out).await,
                Command::Billing { cmd } => account::run_billing(cmd, &client, out).await,
                Command::Jobs { cmd } => train::run_jobs(cmd, &client, out).await,
                Command::Checkpoints { cmd } => train::run_checkpoints(cmd, &client, out).await,
                Command::Offers => train::run_offers(&client, out).await,
                Command::Storage => train::run_storage(&client, out).await,
                Command::Agent { cmd } => agent::run_agent(cmd, &client, out).await,
                Command::Swarm { cmd } => agent::run_swarm(cmd, &client, out).await,
                Command::Connector { cmd } => agent::run_connector(cmd, &client, out).await,
                Command::Login { .. } | Command::Logout { .. } | Command::Rocm { .. } => {
                    unreachable!()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn rocm_subcommands_parse_with_global_json_flag() {
        let cli =
            Cli::try_parse_from(["marin", "--json", "rocm", "check", "--strict", "/tmp"]).unwrap();
        assert!(cli.json);
        match cli.command {
            Command::Rocm {
                cmd: rocm::RocmCmd::Check { path, strict },
            } => {
                assert_eq!(path, PathBuf::from("/tmp"));
                assert!(strict);
            }
            _ => panic!("expected rocm check command"),
        }
    }

    #[test]
    fn registry_command_is_removed() {
        assert!(Cli::try_parse_from(["marin", "registry", "login"]).is_err());
    }

    #[test]
    fn hero_and_pillar_commands_parse() {
        assert!(Cli::try_parse_from(["marin", "status", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "connect", "claude-code", "--print-only"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "marin",
                "sandbox",
                "create",
                "cu-01",
                "--template",
                "linux_desktop",
                "--air-gapped",
                "--ttl",
                "2h",
                "-q"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["marin", "sbx", "exec", "cu-01", "--", "pytest", "-q"]).is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "marin",
                "train",
                "ft",
                "--base",
                "qwen4-35b-a3b",
                "--data",
                "support-v2",
                "--lora",
                "--estimate"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "marin",
                "deploy",
                "ckpt:job_8f2a/best",
                "--as",
                "acme/support-v2",
                "--gpu",
                "mi350x",
                "--min",
                "0",
                "--max",
                "4"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "gpu", "ssh", "mi350x-01"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "gpu", "ssh-config", "--write"]).is_ok());
    }

    #[test]
    fn legacy_v1_aliases_still_parse() {
        assert!(
            Cli::try_parse_from([
                "marin",
                "jobs",
                "create",
                "--spec",
                "marin-job-mi350x.json",
                "--watch"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "marin", "datasets", "push", "my-data", "./jsonl", "--create", "--seal"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["marin", "checkpoints", "download", "job_1", "ckpt-100"]).is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "offers"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "storage"]).is_ok());
    }

    #[test]
    fn internal_agent_swarm_and_connector_commands_parse() {
        assert!(Cli::try_parse_from(["marin", "agent", "templates", "--view", "simple"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "marin",
                "agent",
                "create",
                "pip",
                "--template",
                "sdr",
                "--connect",
                "ando",
                "--cap",
                "15/day"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "agent", "ls", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "agent", "show", "ag_1"]).is_ok());
        assert!(
            Cli::try_parse_from(["marin", "agent", "tell", "pip", "check", "today's", "leads"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "agent", "step", "pip", "--prompt", "sync"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "agent", "pause", "pip"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "agent", "resume", "pip"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "agent", "rm", "pip"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "agent", "inbox"]).is_ok());
        assert!(
            Cli::try_parse_from(["marin", "agent", "approve", "apr_05", "--choice", "1"]).is_ok()
        );
        assert!(
            Cli::try_parse_from(["marin", "agent", "reject", "apr_05", "--reason", "hold"]).is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "agent", "dash", "--once", "--table"]).is_ok());

        assert!(
            Cli::try_parse_from([
                "marin",
                "swarm",
                "launch",
                "checkout-refactor",
                "--template",
                "eng-crew",
                "--sandboxes",
                "5"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "swarm", "ls"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "swarm", "status", "swm_1"]).is_ok());
        assert!(
            Cli::try_parse_from(["marin", "swarm", "tell", "swm_1", "@bolt", "status?"]).is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "swarm", "pause", "swm_1"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "swarm", "resume", "swm_1"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "swarm", "rm", "swm_1"]).is_ok());

        assert!(Cli::try_parse_from(["marin", "connector", "ls"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "marin",
                "connector",
                "add",
                "ando",
                "--webhook",
                "https://ando.so/hooks/test",
                "--workspace",
                "Marin",
                "--ask-before",
                "post,dm"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["marin", "connector", "test", "ando"]).is_ok());
        assert!(Cli::try_parse_from(["marin", "connector", "rm", "ando"]).is_ok());
    }

    #[test]
    fn internal_agent_commands_are_hidden_from_public_help() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let short_help = cmd.render_help().to_string();
        let long_help = cmd.render_long_help().to_string();
        for hidden in ["\n  agent", "\n  swarm", "\n  connector"] {
            assert!(
                !short_help.contains(hidden),
                "public short help unexpectedly showed {hidden:?}"
            );
            assert!(
                !long_help.contains(hidden),
                "public long help unexpectedly showed {hidden:?}"
            );
        }
    }
}
