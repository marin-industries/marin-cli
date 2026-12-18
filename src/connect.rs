//! `marin connect <tool>` — zero-friction configuration for coding agents and SDKs
//! (`claude-code`, `opencode`, `aider`, `mcp`, `env`).

use crate::auth::{DEFAULT_API_URL, DEFAULT_DASHBOARD_URL};
use crate::chat::{fetch_live_models, pick_default_chat_model};
use crate::client::MarinClient;
use crate::output::Output;
use anyhow::Result;
use clap::{Args, ValueEnum};
use reqwest::Method;
use serde_json::json;

const FALLBACK_MODEL: &str = "deepseek-v4.1-flash-1214";

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectTool {
    #[value(alias = "claude")]
    ClaudeCode,
    Opencode,
    Aider,
    Mcp,
    Env,
}

#[derive(Args, Debug, Clone)]
pub struct ConnectArgs {
    /// Target tool or environment format
    #[arg(value_enum)]
    pub tool: ConnectTool,
    /// Model ID to wire as default (auto-detected from live catalog if omitted)
    #[arg(short, long)]
    pub model: Option<String>,
    /// Print commands/config without launching or modifying files
    #[arg(long)]
    pub print_only: bool,
}

async fn resolve_connect_model(explicit: Option<String>, client: &MarinClient) -> String {
    if let Some(m) = explicit.filter(|s| !s.trim().is_empty()) {
        return m;
    }
    if let Ok(m) = std::env::var("MARIN_MODEL")
        && !m.trim().is_empty()
    {
        return m;
    }
    if client.has_api_key()
        && let Ok(models) = fetch_live_models(client).await
        && let Some(picked) = pick_default_chat_model(&models)
    {
        return picked;
    }
    if client.has_oauth()
        && let Ok(v) = client.dashboard(Method::GET, "/api/v1/models", None).await
    {
        let ids: Vec<String> = v["hosted"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["id"].as_str().map(str::to_string))
            .collect();
        if let Some(picked) = pick_default_chat_model(&ids) {
            return picked;
        }
    }
    FALLBACK_MODEL.to_string()
}

pub async fn run(args: ConnectArgs, client: &MarinClient, out: &Output) -> Result<()> {
    let api_base = if client.api_url.is_empty() {
        DEFAULT_API_URL
    } else {
        client.api_url.as_str()
    };
    let dashboard_base = if client.dashboard_url.is_empty() {
        DEFAULT_DASHBOARD_URL
    } else {
        client.dashboard_url.as_str()
    };
    let key_expr = if client.has_api_key() {
        client.api_key().unwrap_or("$MARIN_API_KEY")
    } else {
        "$MARIN_API_KEY"
    };
    let model = resolve_connect_model(args.model, client).await;

    match args.tool {
        ConnectTool::ClaudeCode => {
            let env_map = json!({
                "tool": "claude-code",
                "env": {
                    "ANTHROPIC_BASE_URL": api_base,
                    "ANTHROPIC_AUTH_TOKEN": "$MARIN_API_KEY",
                    "ANTHROPIC_MODEL": model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
                }
            });
            if out.emit_json(&env_map)? {
                return Ok(());
            }
            if !args.print_only && client.has_api_key() {
                let status = std::process::Command::new("claude")
                    .env("ANTHROPIC_BASE_URL", api_base)
                    .env("ANTHROPIC_AUTH_TOKEN", key_expr)
                    .env("ANTHROPIC_MODEL", &model)
                    .env("ANTHROPIC_DEFAULT_OPUS_MODEL", &model)
                    .env("ANTHROPIC_DEFAULT_SONNET_MODEL", &model)
                    .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", &model)
                    .env("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1")
                    .status();
                if let Ok(st) = status {
                    if !st.success() {
                        std::process::exit(st.code().unwrap_or(1));
                    }
                    return Ok(());
                }
            }
            out.ok(&format!(
                "Claude Code configuration for {api_base} (Zero Data Retention)"
            ));
            println!(
                r#"export ANTHROPIC_BASE_URL="{api_base}"
export ANTHROPIC_AUTH_TOKEN="${{MARIN_API_KEY}}"
export ANTHROPIC_MODEL="{model}"
export ANTHROPIC_DEFAULT_OPUS_MODEL="{model}"
export ANTHROPIC_DEFAULT_SONNET_MODEL="{model}"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="{model}"
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1"#
            );
        }
        ConnectTool::Opencode => {
            let cfg = json!({
                "provider": {
                    "marin": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Marin",
                        "options": {
                            "baseURL": format!("{api_base}/v1"),
                            "apiKey": "{env:MARIN_API_KEY}",
                        },
                        "models": {
                            model.clone(): { "name": model }
                        }
                    }
                }
            });
            if out.emit_json(&cfg)? {
                return Ok(());
            }
            out.ok("Add this provider block to ~/.config/opencode/opencode.json:");
            println!("{}", serde_json::to_string_pretty(&cfg)?);
        }
        ConnectTool::Aider => {
            let payload = json!({
                "tool": "aider",
                "env": {
                    "OPENAI_API_BASE": format!("{api_base}/v1"),
                    "OPENAI_API_KEY": "$MARIN_API_KEY",
                },
                "command": format!("aider --model openai/{model}"),
            });
            if out.emit_json(&payload)? {
                return Ok(());
            }
            out.ok(&format!("Aider configuration for {api_base}/v1"));
            println!(
                r#"export OPENAI_API_BASE="{api_base}/v1"
export OPENAI_API_KEY="${{MARIN_API_KEY}}"
aider --model "openai/{model}""#
            );
        }
        ConnectTool::Mcp => {
            let mcp_url = format!("{dashboard_base}/mcp");
            let payload = json!({
                "tool": "mcp",
                "url": mcp_url,
                "transport": "streamable-http",
                "auth": "oauth2-pkce",
            });
            if out.emit_json(&payload)? {
                return Ok(());
            }
            out.ok(&format!("Marin MCP server: {mcp_url}"));
            println!("Connect any OAuth-capable MCP client (Claude Code, Cursor, Antigravity):");
            println!("  claude mcp add --transport http marin {mcp_url}");
        }
        ConnectTool::Env => {
            let payload = json!({
                "OPENAI_BASE_URL": format!("{api_base}/v1"),
                "OPENAI_API_KEY": "$MARIN_API_KEY",
                "ANTHROPIC_BASE_URL": api_base,
                "ANTHROPIC_AUTH_TOKEN": "$MARIN_API_KEY",
                "MARIN_MODEL": model,
            });
            if out.emit_json(&payload)? {
                return Ok(());
            }
            println!(
                r#"export OPENAI_BASE_URL="{api_base}/v1"
export OPENAI_API_KEY="${{MARIN_API_KEY}}"
export ANTHROPIC_BASE_URL="{api_base}"
export ANTHROPIC_AUTH_TOKEN="${{MARIN_API_KEY}}"
export MARIN_MODEL="{model}""#
            );
        }
    }
    Ok(())
}
