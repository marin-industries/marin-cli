//! Internal Marin Agents v1 CLI & interactive `marin agent dash` TUI.
//!
//! Hidden from public `--help` during internal `@marin.io` dogfooding.
//! Supports agents, multi-agent swarms, pending approval decisions, and the
//! Ando (`ando.so`) workspace connector.

use crate::client::MarinClient;
use crate::output::{CliFailure, Output};
use anyhow::{Context, Result};
use clap::Subcommand;
use reqwest::Method;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Read, Write};
use std::process::Command as StdCommand;

// --- CLI Subcommands ---------------------------------------------------------

#[derive(Subcommand, Debug, Clone)]
pub enum AgentCmd {
    /// Browse ready-to-run agent and swarm templates
    #[command(alias = "tpl")]
    Templates {
        /// Filter by view mode (`simple` or `advanced`)
        #[arg(long)]
        view: Option<String>,
        /// Filter by category (e.g. `sales`, `marketing`, `engineering`, `support`)
        #[arg(long)]
        category: Option<String>,
    },
    /// Create a new agent from a template or custom instructions
    Create {
        /// Agent name (defaults to template's suggested name)
        name: Option<String>,
        /// Template key (e.g. `sdr`, `social`, `support`, `chief-of-staff`)
        #[arg(long)]
        template: Option<String>,
        /// Custom role label (e.g. "Sales Development Rep")
        #[arg(long)]
        role: Option<String>,
        /// Run cadence (`continuous`, `hourly`, `daily`, `manual`)
        #[arg(long)]
        schedule: Option<String>,
        /// Operating instructions for this agent
        #[arg(long)]
        instructions: Option<String>,
        /// Inference model ID override
        #[arg(long)]
        model: Option<String>,
        /// Connectors to attach (only `ando` is supported in v1)
        #[arg(long = "connect")]
        connect: Vec<String>,
        /// Daily spend cap (e.g. `15/day`, `$25/day`, `20`)
        #[arg(long)]
        cap: Option<String>,
        /// Optional sandbox label for engineering tasks
        #[arg(long)]
        sandbox: Option<String>,
    },
    /// List active agents in this organization
    #[command(alias = "list")]
    Ls {
        /// Filter by swarm ID or name
        #[arg(long)]
        swarm: Option<String>,
        /// Filter by status (`running`, `waiting`, `coordinating`, `done`, `paused`)
        #[arg(long)]
        status: Option<String>,
    },
    /// Inspect an agent's current state, pending approvals, and recent activity
    #[command(alias = "get", alias = "inspect")]
    Show {
        /// Agent ID or name
        id: String,
    },
    /// Send a direct message or instruction to an agent
    #[command(alias = "message", alias = "msg")]
    Tell {
        /// Agent ID or name
        id: String,
        /// Message text
        #[arg(required = true, trailing_var_arg = true)]
        message: Vec<String>,
    },
    /// Run one work step for an agent right now
    Step {
        /// Agent ID or name
        id: String,
        /// Optional prompt or focus for this step
        #[arg(long)]
        prompt: Option<String>,
    },
    /// Pause an agent so no scheduled steps run until resumed
    Pause {
        /// Agent ID or name
        id: String,
    },
    /// Resume a paused agent
    Resume {
        /// Agent ID or name
        id: String,
    },
    /// Remove an agent permanently
    #[command(alias = "delete")]
    Rm {
        /// Agent ID or name
        id: String,
    },
    /// Show pending approvals and decisions waiting on you
    Inbox,
    /// Approve a pending agent decision or outbound Ando post
    Approve {
        /// Approval ID (e.g. `apr_05` or `#apr_05`)
        id: String,
        /// Choice number (`1`, `2`, `3`) or matching option text
        #[arg(long)]
        choice: Option<String>,
        /// Edited message body to deliver instead of the original draft
        #[arg(long)]
        edit: Option<String>,
    },
    /// Reject a pending approval and keep the draft unsent
    Reject {
        /// Approval ID (e.g. `apr_05` or `#apr_05`)
        id: String,
        /// Optional feedback note recorded for the agent
        #[arg(long)]
        reason: Option<String>,
    },
    /// List, add, or toggle durable tasks for an agent
    #[command(alias = "task")]
    Tasks {
        /// Agent ID or name
        agent: String,
        /// Add a new durable task with this title
        #[arg(long)]
        add: Option<String>,
        /// Toggle completion status for a task ID
        #[arg(long)]
        done: Option<String>,
    },
    /// Inspect, save, or remove long-term memories for an agent
    #[command(alias = "memories", alias = "mem")]
    Memory {
        /// Agent ID or name
        agent: String,
        /// Save a new memory note for this agent
        #[arg(long)]
        remember: Option<String>,
        /// Remove a memory by ID
        #[arg(long)]
        forget: Option<String>,
    },
    /// Show recent multi-turn runs for an agent
    #[command(alias = "run")]
    Runs {
        /// Agent ID or name
        agent: String,
    },
    /// Provision or inspect the linked Marin Sandbox for an agent
    Sandbox {
        /// Agent ID or name
        agent: String,
    },
    /// Open the interactive Marin Agent Dashboard TUI
    Dash {
        /// Render a single snapshot frame and exit (useful for scripts or snapshots)
        #[arg(long)]
        once: bool,
        /// Start in Table view instead of Org Tree view
        #[arg(long)]
        table: bool,
        /// Override render width in columns
        #[arg(long)]
        width: Option<usize>,
        /// Override render height in rows
        #[arg(long)]
        height: Option<usize>,
        /// Auto-refresh interval in seconds (default 5)
        #[arg(long, default_value_t = 5)]
        refresh: u64,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub enum SwarmCmd {
    /// Launch a coordinated multi-agent swarm from a template
    #[command(alias = "create")]
    Launch {
        /// Swarm name (e.g. `checkout-refactor`)
        name: Option<String>,
        /// Swarm template key (e.g. `gtm-squad`, `eng-crew`)
        #[arg(long, default_value = "eng-crew")]
        template: String,
        /// Shared mission for the swarm
        #[arg(long)]
        mission: Option<String>,
        /// Connectors to attach (only `ando` is supported in v1)
        #[arg(long = "connect")]
        connect: Vec<String>,
        /// Daily spend cap for the swarm (e.g. `50/day`)
        #[arg(long)]
        cap: Option<String>,
        /// Inference model ID override
        #[arg(long)]
        model: Option<String>,
        /// Number of air-gapped Marin Sandboxes to label for engineering members
        #[arg(long)]
        sandboxes: Option<u32>,
    },
    /// List swarms in this organization
    #[command(alias = "list")]
    Ls,
    /// Show a swarm's members, deliverables progress, and recent handoffs
    #[command(alias = "show", alias = "get")]
    Status {
        /// Swarm ID or name
        id: String,
    },
    /// Broadcast a message or @mention a specific swarm member
    #[command(alias = "message", alias = "msg")]
    Tell {
        /// Swarm ID or name
        id: String,
        /// Message text (supports `@name` routing)
        #[arg(required = true, trailing_var_arg = true)]
        message: Vec<String>,
    },
    /// Pause every member of a swarm
    Pause {
        /// Swarm ID or name
        id: String,
    },
    /// Resume a paused swarm
    Resume {
        /// Swarm ID or name
        id: String,
    },
    /// Remove a swarm and its members permanently
    #[command(alias = "delete")]
    Rm {
        /// Swarm ID or name
        id: String,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub enum ConnectorCmd {
    /// List configured workspace connectors
    #[command(alias = "list")]
    Ls,
    /// Connect Ando (`ando.so`) via webhook URL and/or API key
    Add {
        /// Connector provider (only `ando` is supported in v1)
        provider: String,
        /// Ando incoming webhook URL
        #[arg(long)]
        webhook: Option<String>,
        /// Ando API key for posting and reading conversations
        #[arg(long = "api-key")]
        api_key: Option<String>,
        /// Default Ando conversation ID or channel label
        #[arg(long)]
        conversation: Option<String>,
        /// Human-friendly Ando workspace name
        #[arg(long)]
        workspace: Option<String>,
        /// Comma-separated approval guardrails: `post`, `dm`, `post,dm`, or `none`
        #[arg(long = "ask-before")]
        ask_before: Option<String>,
    },
    /// Send a live test check through the Ando connector
    Test {
        /// Connector provider (only `ando` is supported in v1)
        provider: String,
        /// Optional custom test message to send
        #[arg(long)]
        message: Option<String>,
    },
    /// Disconnect the Ando connector and clear stored credentials
    #[command(alias = "delete", alias = "disconnect")]
    Rm {
        /// Connector provider (only `ando` is supported in v1)
        provider: String,
    },
    /// Show or rotate the organization's inbound Ando webhook URL
    Inbound {
        /// Generate a new inbound webhook URL, invalidating the previous token
        #[arg(long)]
        rotate: bool,
    },
}

// --- Dispatchers -------------------------------------------------------------

pub async fn run_agent(cmd: AgentCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        AgentCmd::Templates { view, category } => {
            let mut qs = Vec::new();
            if let Some(v) = view.as_deref().filter(|s| !s.trim().is_empty()) {
                qs.push(format!(
                    "view={}",
                    url::form_urlencoded::byte_serialize(v.as_bytes()).collect::<String>()
                ));
            }
            if let Some(c) = category.as_deref().filter(|s| !s.trim().is_empty()) {
                qs.push(format!(
                    "category={}",
                    url::form_urlencoded::byte_serialize(c.as_bytes()).collect::<String>()
                ));
            }
            let path = if qs.is_empty() {
                "/api/v1/agents/templates".to_string()
            } else {
                format!("/api/v1/agents/templates?{}", qs.join("&"))
            };
            let v = client.dashboard(Method::GET, &path, None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for item in &items {
                    if let Some(key) = item["key"].as_str() {
                        println!("{key}");
                    }
                }
                return Ok(());
            }
            if items.is_empty() {
                println!("No agent templates matched those filters.");
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|t| {
                    let cap = format_cap(t["daily_cap_cents"].as_i64().unwrap_or(0));
                    vec![
                        color_cyan(t["key"].as_str().unwrap_or("?"), out.color),
                        t["kind"].as_str().unwrap_or("agent").to_string(),
                        t["name"].as_str().unwrap_or("?").to_string(),
                        t["category"].as_str().unwrap_or("-").to_string(),
                        cap,
                        t["tagline"].as_str().unwrap_or("").to_string(),
                    ]
                })
                .collect();
            out.table(
                &["KEY", "KIND", "NAME", "CATEGORY", "CAP", "SUMMARY"],
                &rows,
            );
        }
        AgentCmd::Create {
            name,
            template,
            role,
            schedule,
            instructions,
            model,
            connect,
            cap,
            sandbox,
        } => {
            let connect_ando = parse_connect_providers(&connect)?;
            let daily_cap_cents = match cap.as_deref() {
                Some(raw) => Some(parse_daily_cap_cents(raw)?),
                None => None,
            };
            let body = json!({
                "name": name,
                "template": template,
                "role": role,
                "schedule": schedule,
                "instructions": instructions,
                "model": model,
                "connect_ando": connect_ando,
                "daily_cap_cents": daily_cap_cents,
                "sandbox_label": sandbox,
            });
            let v = client
                .dashboard(Method::POST, "/api/v1/agents", Some(body))
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let id = v["id"].as_str().unwrap_or("");
            if out.emit_quiet(id) {
                return Ok(());
            }
            let agent_name = v["name"].as_str().unwrap_or("agent");
            let agent_role = v["role"].as_str().unwrap_or("Agent");
            let sched = v["schedule"].as_str().unwrap_or("continuous");
            let guardrail = v["guardrail"]
                .as_str()
                .unwrap_or("ask before external post");
            let cap_str = format_cap(v["daily_cap_cents"].as_i64().unwrap_or(1500));
            out.ok(&format!(
                "Created agent {} ({agent_role})",
                color_cyan(agent_name, out.color)
            ));
            println!(
                "  {} {sched}   {} {guardrail}   {} {cap_str}",
                out.dim("Schedule:"),
                out.dim("Guardrail:"),
                out.dim("Cap:")
            );
        }
        AgentCmd::Ls { swarm, status } => {
            let mut qs = Vec::new();
            if let Some(s) = swarm.as_deref().filter(|s| !s.trim().is_empty()) {
                qs.push(format!(
                    "swarm={}",
                    url::form_urlencoded::byte_serialize(s.as_bytes()).collect::<String>()
                ));
            }
            if let Some(st) = status.as_deref().filter(|s| !s.trim().is_empty()) {
                qs.push(format!(
                    "status={}",
                    url::form_urlencoded::byte_serialize(st.as_bytes()).collect::<String>()
                ));
            }
            let path = if qs.is_empty() {
                "/api/v1/agents".to_string()
            } else {
                format!("/api/v1/agents?{}", qs.join("&"))
            };
            let v = client.dashboard(Method::GET, &path, None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for a in &items {
                    if let Some(id) = a["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            if items.is_empty() {
                println!(
                    "No agents configured yet. Run `marin agent create --template sdr` to add one."
                );
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|a| {
                    vec![
                        a["id"].as_str().unwrap_or("?").to_string(),
                        color_cyan(a["name"].as_str().unwrap_or("?"), out.color),
                        a["role"].as_str().unwrap_or("-").to_string(),
                        agent_status_badge(a["status"].as_str().unwrap_or("?"), out.color),
                        a["swarm_name"].as_str().unwrap_or("—").to_string(),
                        format_cap(a["daily_cap_cents"].as_i64().unwrap_or(0)),
                        a["status_line"].as_str().unwrap_or("").to_string(),
                    ]
                })
                .collect();
            out.table(
                &["ID", "NAME", "ROLE", "STATUS", "SWARM", "CAP", "ACTIVITY"],
                &rows,
            );
        }
        AgentCmd::Show { id } => {
            let v = client
                .dashboard(Method::GET, &format!("/api/v1/agents/{}", enc(&id)), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let a = if v.get("agent").is_some() {
                &v["agent"]
            } else {
                &v
            };
            if out.emit_quiet(a["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.heading(&format!(
                "{}  ({})",
                a["name"].as_str().unwrap_or("?"),
                a["id"].as_str().unwrap_or(&id)
            ));
            println!("  role       {}", a["role"].as_str().unwrap_or("-"));
            println!(
                "  status     {}",
                agent_status_badge(a["status"].as_str().unwrap_or("?"), out.color)
            );
            println!("  schedule   {}", a["schedule"].as_str().unwrap_or("-"));
            println!("  model      {}", a["model"].as_str().unwrap_or("-"));
            println!(
                "  budget     {} / {}",
                format_dollars(a["spent_today_cents"].as_i64().unwrap_or(0)),
                format_cap(a["daily_cap_cents"].as_i64().unwrap_or(0))
            );
            if let Some(swarm) = a["swarm_name"].as_str().filter(|s| !s.is_empty()) {
                println!("  swarm      {swarm}");
            }
            if let Some(sbx) = a["sandbox_label"].as_str().filter(|s| !s.is_empty()) {
                println!("  sandbox    {sbx}");
            }
            if let Some(sbx_id) = a["kite_sandbox_id"].as_str().filter(|s| !s.is_empty()) {
                println!("  sandbox id {sbx_id}");
            }
            if let Some(branch) = a["branch"].as_str().filter(|s| !s.is_empty()) {
                println!("  branch     {branch}");
            }
            if let Some(line) = a["status_line"].as_str().filter(|s| !s.is_empty()) {
                println!("  activity   {line}");
            }
            if let Some(approvals) = v["approvals"].as_array()
                && !approvals.is_empty()
            {
                println!();
                out.heading(&format!("PENDING APPROVALS ({})", approvals.len()));
                for ap in approvals {
                    let ap_id = ap["id"].as_str().unwrap_or("?");
                    let title = ap["title"]
                        .as_str()
                        .or_else(|| ap["summary"].as_str())
                        .unwrap_or("-");
                    let target = ap["target_label"].as_str().unwrap_or("ando");
                    println!(
                        "  {}  {}  {}",
                        out.accent(&format!("#{ap_id}")),
                        title,
                        out.dim(&format!("[{target}]"))
                    );
                }
            }
            if let Some(events) = v["events"].as_array()
                && !events.is_empty()
            {
                println!();
                println!("{}", out.dim("RECENT ACTIVITY"));
                for ev in events.iter().take(6) {
                    let ts = short_time(ev["created_at"].as_str().unwrap_or(""));
                    let author = ev["author_name"].as_str().unwrap_or("system");
                    let body = ev["body"].as_str().unwrap_or("");
                    println!(
                        "  {}  {}  {}",
                        out.dim(&ts),
                        color_cyan(author, out.color),
                        truncate_str(body, 96)
                    );
                }
            }
        }
        AgentCmd::Tell { id, message } => {
            let text = message.join(" ");
            if text.trim().is_empty() {
                return Err(CliFailure::validation("Provide a non-empty message.").into());
            }
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/{}/message", enc(&id)),
                    Some(json!({ "message": text })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["agent"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["agent"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Sent message to {}", color_cyan(name, out.color)));
            if let Some(summary) = v["summary"].as_str().filter(|s| !s.is_empty()) {
                println!("  {summary}");
            }
            if let Some(ap_id) = v["approval"]["id"].as_str() {
                println!(
                    "  {} Queued approval {} — run `marin agent approve {ap_id}` to send",
                    out.accent("!"),
                    out.accent(&format!("#{ap_id}"))
                );
            }
        }
        AgentCmd::Step { id, prompt } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/{}/step", enc(&id)),
                    Some(json!({ "prompt": prompt })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["agent"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["agent"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!(
                "Completed work step for {}",
                color_cyan(name, out.color)
            ));
            if let Some(summary) = v["summary"].as_str().filter(|s| !s.is_empty()) {
                println!("  {summary}");
            }
            if let Some(ap_id) = v["approval"]["id"].as_str() {
                println!(
                    "  {} Waiting for approval {} — run `marin agent approve {ap_id}`",
                    out.accent("!"),
                    out.accent(&format!("#{ap_id}"))
                );
            }
        }
        AgentCmd::Pause { id } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/{}/pause", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["agent"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["agent"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Paused agent {}", color_cyan(name, out.color)));
        }
        AgentCmd::Resume { id } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/{}/resume", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["agent"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["agent"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Resumed agent {}", color_cyan(name, out.color)));
        }
        AgentCmd::Rm { id } => {
            let v = client
                .dashboard(
                    Method::DELETE,
                    &format!("/api/v1/agents/{}", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet(v["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!(
                "Removed agent {}",
                color_cyan(v["name"].as_str().unwrap_or(&id), out.color)
            ));
        }
        AgentCmd::Inbox => {
            let v = client
                .dashboard(Method::GET, "/api/v1/agents/inbox", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for ap in &items {
                    if let Some(id) = ap["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            if items.is_empty() {
                println!("Nothing waiting on your approval right now.");
                return Ok(());
            }
            out.heading(&format!("NEEDS YOUR APPROVAL ({})", items.len()));
            render_inbox_rows(&items, out);
        }
        AgentCmd::Approve { id, choice, edit } => {
            let clean_id = id.trim().trim_start_matches('#');
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/approvals/{}/approve", enc(clean_id)),
                    Some(json!({
                        "choice": choice,
                        "edited_text": edit,
                    })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet(clean_id) {
                return Ok(());
            }
            let agent_name = v["agent_name"].as_str().unwrap_or("agent");
            let chosen = v["chosen_option"].as_str();
            if let Some(msg) = v["message"].as_str().filter(|s| !s.is_empty()) {
                out.ok(msg);
            } else if let Some(opt) = chosen {
                out.ok(&format!(
                    "Sent decision \"{opt}\" to {}",
                    color_cyan(agent_name, out.color)
                ));
            } else {
                out.ok(&format!(
                    "Approved #{clean_id} for {}",
                    color_cyan(agent_name, out.color)
                ));
            }
            let swarm_name = v["swarm_name"].as_str().filter(|s| !s.is_empty());
            let delivery = v["delivery_status"].as_str().filter(|s| !s.is_empty());
            match (swarm_name, delivery) {
                (Some(sw), Some(del)) => println!(
                    "{} {sw} resuming — Ando delivery: {del}",
                    color_green("●", out.color)
                ),
                (Some(sw), None) => println!(
                    "{} {sw} resuming — {agent_name} continuing",
                    color_green("●", out.color)
                ),
                (None, Some(del)) => println!(
                    "{} {agent_name} resumed — Ando delivery: {del}",
                    color_green("●", out.color)
                ),
                (None, None) => println!(
                    "{} {agent_name} resumed and continuing",
                    color_green("●", out.color)
                ),
            }
        }
        AgentCmd::Reject { id, reason } => {
            let clean_id = clean_resource_id(&id);
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/approvals/{}/reject", enc(clean_id)),
                    Some(json!({ "reason": reason })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet(clean_id) {
                return Ok(());
            }
            let msg = v["message"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| format!("Rejected #{clean_id} — draft kept unsent"));
            out.ok(&msg);
        }
        AgentCmd::Tasks { agent, add, done } => {
            if add.is_some() && done.is_some() {
                return Err(CliFailure::validation(
                    "Pass either `--add <title>` or `--done <task_id>`, not both.",
                )
                .into());
            }
            if let Some(title) = add {
                let title = title.trim();
                if title.is_empty() {
                    return Err(CliFailure::validation("Provide a non-empty task title.").into());
                }
                let v = client
                    .dashboard(
                        Method::POST,
                        &format!("/api/v1/agents/{}/tasks", enc(&agent)),
                        Some(json!({ "title": title })),
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let task = &v["task"];
                let tid = task["id"].as_str().unwrap_or("");
                if out.emit_quiet(tid) {
                    return Ok(());
                }
                let saved_title = task["title"].as_str().unwrap_or(title);
                out.ok(&format!(
                    "Added task {} ({})",
                    color_cyan(saved_title, out.color),
                    out.dim(tid)
                ));
            } else if let Some(task_id) = done {
                let clean_tid = clean_resource_id(&task_id);
                if clean_tid.is_empty() {
                    return Err(CliFailure::validation("Provide a non-empty task ID.").into());
                }
                let v = client
                    .dashboard(
                        Method::POST,
                        &format!(
                            "/api/v1/agents/{}/tasks/{}/toggle",
                            enc(&agent),
                            enc(clean_tid)
                        ),
                        None,
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let task = &v["task"];
                let tid = task["id"].as_str().unwrap_or(clean_tid);
                if out.emit_quiet(tid) {
                    return Ok(());
                }
                let status = task["status"].as_str().unwrap_or("done");
                let title = task["title"].as_str().unwrap_or(tid);
                if status == "done" {
                    out.ok(&format!(
                        "Marked task #{tid} done ({})",
                        color_cyan(title, out.color)
                    ));
                } else {
                    out.ok(&format!(
                        "Updated task #{tid} to {} ({})",
                        agent_status_badge(status, out.color),
                        color_cyan(title, out.color)
                    ));
                }
            } else {
                let v = client
                    .dashboard(
                        Method::GET,
                        &format!("/api/v1/agents/{}/tasks", enc(&agent)),
                        None,
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let items = v["data"].as_array().cloned().unwrap_or_default();
                if out.quiet {
                    for t in &items {
                        if let Some(id) = t["id"].as_str() {
                            println!("{id}");
                        }
                    }
                    return Ok(());
                }
                let agent_name = v["agent_name"].as_str().unwrap_or(&agent);
                if items.is_empty() {
                    println!(
                        "No tasks queued for {agent_name} yet. Run `marin agent tasks {agent} --add \"...\"` to add one."
                    );
                    return Ok(());
                }
                let rows: Vec<Vec<String>> = items
                    .iter()
                    .map(|t| {
                        vec![
                            t["id"].as_str().unwrap_or("?").to_string(),
                            agent_status_badge(t["status"].as_str().unwrap_or("todo"), out.color),
                            t["priority"].as_str().unwrap_or("normal").to_string(),
                            truncate_str(t["title"].as_str().unwrap_or("-"), 64),
                            t["assigned_by"].as_str().unwrap_or("—").to_string(),
                        ]
                    })
                    .collect();
                out.table(&["ID", "STATUS", "PRIORITY", "TITLE", "ASSIGNED BY"], &rows);
            }
        }
        AgentCmd::Memory {
            agent,
            remember,
            forget,
        } => {
            if remember.is_some() && forget.is_some() {
                return Err(CliFailure::validation(
                    "Pass either `--remember <note>` or `--forget <mem_id>`, not both.",
                )
                .into());
            }
            if let Some(note) = remember {
                let note = note.trim();
                if note.is_empty() {
                    return Err(CliFailure::validation("Provide a non-empty memory note.").into());
                }
                let v = client
                    .dashboard(
                        Method::POST,
                        &format!("/api/v1/agents/{}/memories", enc(&agent)),
                        Some(json!({ "content": note })),
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let mem = &v["memory"];
                let mid = mem["id"].as_str().unwrap_or("");
                if out.emit_quiet(mid) {
                    return Ok(());
                }
                let content = mem["content"].as_str().unwrap_or(note);
                out.ok(&format!(
                    "Saved memory {} for {}",
                    out.dim(mid),
                    color_cyan(&agent, out.color)
                ));
                println!("  {}", truncate_str(content, 96));
            } else if let Some(mem_id) = forget {
                let clean_mid = clean_resource_id(&mem_id);
                if clean_mid.is_empty() {
                    return Err(CliFailure::validation("Provide a non-empty memory ID.").into());
                }
                let v = client
                    .dashboard(
                        Method::DELETE,
                        &format!("/api/v1/agents/{}/memories/{}", enc(&agent), enc(clean_mid)),
                        None,
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let deleted_id = v["id"].as_str().unwrap_or(clean_mid);
                if out.emit_quiet(deleted_id) {
                    return Ok(());
                }
                out.ok(&format!("Removed memory #{deleted_id}"));
            } else {
                let v = client
                    .dashboard(
                        Method::GET,
                        &format!("/api/v1/agents/{}/memories", enc(&agent)),
                        None,
                    )
                    .await?;
                if out.emit_json(&v)? {
                    return Ok(());
                }
                let items = v["data"].as_array().cloned().unwrap_or_default();
                if out.quiet {
                    for m in &items {
                        if let Some(id) = m["id"].as_str() {
                            println!("{id}");
                        }
                    }
                    return Ok(());
                }
                let agent_name = v["agent_name"].as_str().unwrap_or(&agent);
                if items.is_empty() {
                    println!(
                        "No memories stored for {agent_name} yet. Run `marin agent memory {agent} --remember \"...\"` to save one."
                    );
                    return Ok(());
                }
                let rows: Vec<Vec<String>> = items
                    .iter()
                    .map(|m| {
                        vec![
                            m["id"].as_str().unwrap_or("?").to_string(),
                            m["kind"].as_str().unwrap_or("fact").to_string(),
                            m["source"].as_str().unwrap_or("agent").to_string(),
                            truncate_str(m["subject"].as_str().unwrap_or("—"), 24),
                            truncate_str(m["content"].as_str().unwrap_or(""), 64),
                        ]
                    })
                    .collect();
                out.table(&["ID", "KIND", "SOURCE", "SUBJECT", "CONTENT"], &rows);
            }
        }
        AgentCmd::Runs { agent } => {
            let v = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/agents/{}/runs", enc(&agent)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for r in &items {
                    if let Some(id) = r["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            let agent_name = v["agent_name"].as_str().unwrap_or(&agent);
            if items.is_empty() {
                println!(
                    "No runs recorded for {agent_name} yet. Run `marin agent step {agent}` to start one."
                );
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|r| {
                    let raw_status = r["status"].as_str().unwrap_or("?");
                    let status_label = format_run_status(raw_status);
                    let turns = format_run_turns(
                        r["turn_count"].as_i64().unwrap_or(0),
                        r["max_turns"].as_i64().unwrap_or(0),
                    );
                    let summary = format_run_summary(r);
                    vec![
                        r["id"].as_str().unwrap_or("?").to_string(),
                        short_time(r["started_at"].as_str().unwrap_or("")),
                        r["trigger"].as_str().unwrap_or("manual").to_string(),
                        agent_status_badge(status_label, out.color),
                        turns,
                        truncate_str(&summary, 64),
                    ]
                })
                .collect();
            out.table(
                &["ID", "STARTED", "TRIGGER", "STATUS", "TURNS", "SUMMARY"],
                &rows,
            );
        }
        AgentCmd::Sandbox { agent } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/agents/{}/sandbox", enc(&agent)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let sbx_id = v["sandbox_id"].as_str().filter(|s| !s.is_empty());
            let sbx_label = v["sandbox_label"].as_str().filter(|s| !s.is_empty());
            let agent_id = v["agent_id"].as_str().unwrap_or(&agent);
            if out.emit_quiet(sbx_id.or(sbx_label).unwrap_or(agent_id)) {
                return Ok(());
            }
            let agent_name = v["agent_name"].as_str().unwrap_or(&agent);
            let provisioned = v["provisioned"].as_bool().unwrap_or(false);
            let message = v["message"].as_str().filter(|s| !s.is_empty());
            if provisioned {
                out.ok(&format!(
                    "Provisioned Marin Sandbox for {}",
                    color_cyan(agent_name, out.color)
                ));
            } else if sbx_id.is_some() {
                out.ok(&format!(
                    "Marin Sandbox ready for {}",
                    color_cyan(agent_name, out.color)
                ));
            } else if let Some(msg) = message {
                out.ok(msg);
            } else {
                out.ok(&format!(
                    "Checked Marin Sandbox for {}",
                    color_cyan(agent_name, out.color)
                ));
            }
            if let Some(id) = sbx_id {
                println!("  sandbox id  {id}");
            }
            if let Some(label) = sbx_label {
                println!("  label       {label}");
            }
            if let Some(url) = v["sandbox_url"].as_str().filter(|s| !s.is_empty()) {
                println!("  url         {}", color_cyan(url, out.color));
            }
            if (provisioned || sbx_id.is_some())
                && let Some(msg) = message
            {
                println!("  note        {msg}");
            }
        }
        AgentCmd::Dash {
            once,
            table,
            width,
            height,
            refresh,
        } => run_dash(client, out, once, table, width, height, refresh).await?,
    }
    Ok(())
}

pub async fn run_swarm(cmd: SwarmCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        SwarmCmd::Launch {
            name,
            template,
            mission,
            connect,
            cap,
            model,
            sandboxes,
        } => {
            let connect_ando = parse_connect_providers(&connect)?;
            let daily_cap_cents = match cap.as_deref() {
                Some(raw) => Some(parse_daily_cap_cents(raw)?),
                None => None,
            };
            let body = json!({
                "name": name,
                "template": template,
                "mission": mission,
                "connect_ando": connect_ando,
                "daily_cap_cents": daily_cap_cents,
                "model": model,
                "sandboxes": sandboxes,
            });
            let v = client
                .dashboard(Method::POST, "/api/v1/swarms", Some(body))
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let id = v["id"].as_str().unwrap_or("");
            if out.emit_quiet(id) {
                return Ok(());
            }
            let swarm_name = v["name"].as_str().unwrap_or("swarm");
            let members = v["members"].as_array().cloned().unwrap_or_default();
            let has_sbx = members
                .iter()
                .any(|m| m["sandbox_label"].as_str().is_some_and(|s| !s.is_empty()));
            let suffix = if has_sbx {
                format!("{} agents · air-gapped Marin Sandboxes", members.len())
            } else {
                format!("{} agents", members.len())
            };
            out.ok(&format!("Launched swarm {swarm_name} ({suffix})"));
            render_swarm_tree(&members, out);
        }
        SwarmCmd::Ls => {
            let v = client
                .dashboard(Method::GET, "/api/v1/swarms", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for s in &items {
                    if let Some(id) = s["id"].as_str() {
                        println!("{id}");
                    }
                }
                return Ok(());
            }
            if items.is_empty() {
                println!(
                    "No active swarms. Run `marin swarm launch --template eng-crew` to start one."
                );
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|s| {
                    let done = s["deliverables_done"].as_i64().unwrap_or(0);
                    let total = s["deliverables_total"].as_i64().unwrap_or(0);
                    let count = s["members"].as_array().map(|a| a.len()).unwrap_or(0);
                    vec![
                        s["id"].as_str().unwrap_or("?").to_string(),
                        color_cyan(s["name"].as_str().unwrap_or("?"), out.color),
                        s["kind"].as_str().unwrap_or("-").to_string(),
                        agent_status_badge(s["status"].as_str().unwrap_or("?"), out.color),
                        format!("{count}"),
                        format!("{done}/{total}"),
                        format_cap(s["daily_cap_cents"].as_i64().unwrap_or(0)),
                    ]
                })
                .collect();
            out.table(
                &[
                    "ID",
                    "NAME",
                    "KIND",
                    "STATUS",
                    "AGENTS",
                    "DELIVERABLES",
                    "CAP",
                ],
                &rows,
            );
        }
        SwarmCmd::Status { id } => {
            let v = client
                .dashboard(Method::GET, &format!("/api/v1/swarms/{}", enc(&id)), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let s = if v.get("swarm").is_some() {
                &v["swarm"]
            } else {
                &v
            };
            if out.emit_quiet(s["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            let name = s["name"].as_str().unwrap_or(&id);
            let status = s["status"].as_str().unwrap_or("?");
            let done = s["deliverables_done"].as_i64().unwrap_or(0);
            let total = s["deliverables_total"].as_i64().unwrap_or(0);
            out.heading(&format!("{name}  ({})", s["id"].as_str().unwrap_or(&id)));
            println!(
                "  status        {}   deliverables {done}/{total}   budget {} / {}",
                agent_status_badge(status, out.color),
                format_dollars(s["spent_today_cents"].as_i64().unwrap_or(0)),
                format_cap(s["daily_cap_cents"].as_i64().unwrap_or(0))
            );
            if let Some(mission) = s["mission"].as_str().filter(|m| !m.is_empty()) {
                println!("  mission       {mission}");
            }
            let members = v["members"]
                .as_array()
                .or_else(|| s["members"].as_array())
                .cloned()
                .unwrap_or_default();
            if !members.is_empty() {
                println!();
                render_swarm_tree(&members, out);
            }
            if let Some(events) = v["events"].as_array()
                && !events.is_empty()
            {
                println!();
                println!("{}", out.dim("RECENT HANDOFFS & ACTIVITY"));
                for ev in events.iter().take(6) {
                    let ts = short_time(ev["created_at"].as_str().unwrap_or(""));
                    let author = ev["author_name"].as_str().unwrap_or("system");
                    let body = ev["body"].as_str().unwrap_or("");
                    println!(
                        "  {}  {}  {}",
                        out.dim(&ts),
                        color_cyan(author, out.color),
                        truncate_str(body, 96)
                    );
                }
            }
        }
        SwarmCmd::Tell { id, message } => {
            let text = message.join(" ");
            if text.trim().is_empty() {
                return Err(CliFailure::validation("Provide a non-empty message.").into());
            }
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/swarms/{}/message", enc(&id)),
                    Some(json!({ "message": text })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["swarm"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["swarm"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Posted message to swarm {name}"));
            if let Some(summary) = v["summary"].as_str().filter(|s| !s.is_empty()) {
                println!("  {summary}");
            }
            if let Some(ap_id) = v["approval"]["id"].as_str() {
                println!(
                    "  {} Queued approval {} — run `marin agent approve {ap_id}`",
                    out.accent("!"),
                    out.accent(&format!("#{ap_id}"))
                );
            }
        }
        SwarmCmd::Pause { id } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/swarms/{}/pause", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["swarm"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["swarm"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Paused swarm {name}"));
        }
        SwarmCmd::Resume { id } => {
            let v = client
                .dashboard(
                    Method::POST,
                    &format!("/api/v1/swarms/{}/resume", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let name = v["swarm"]["name"].as_str().unwrap_or(&id);
            if out.emit_quiet(v["swarm"]["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!("Resumed swarm {name}"));
        }
        SwarmCmd::Rm { id } => {
            let v = client
                .dashboard(
                    Method::DELETE,
                    &format!("/api/v1/swarms/{}", enc(&id)),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet(v["id"].as_str().unwrap_or(&id)) {
                return Ok(());
            }
            out.ok(&format!(
                "Removed swarm {}",
                v["name"].as_str().unwrap_or(&id)
            ));
        }
    }
    Ok(())
}

pub async fn run_connector(cmd: ConnectorCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        ConnectorCmd::Ls => {
            let v = client
                .dashboard(Method::GET, "/api/v1/connectors", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let items = v["data"].as_array().cloned().unwrap_or_default();
            if out.quiet {
                for c in &items {
                    if let Some(p) = c["provider"].as_str() {
                        println!("{p}");
                    }
                }
                return Ok(());
            }
            if items.is_empty() {
                println!(
                    "No connectors linked yet. Run `marin connector add ando --webhook <url>` to connect Ando."
                );
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|c| {
                    let guard = format_ask_before(
                        c["ask_before_post"].as_bool().unwrap_or(true),
                        c["ask_before_dm"].as_bool().unwrap_or(true),
                    );
                    vec![
                        color_cyan(c["provider"].as_str().unwrap_or("ando"), out.color),
                        c["workspace_label"].as_str().unwrap_or("Ando").to_string(),
                        agent_status_badge(c["status"].as_str().unwrap_or("?"), out.color),
                        c["auth_mode"].as_str().unwrap_or("-").to_string(),
                        c["default_conversation"]
                            .as_str()
                            .unwrap_or("—")
                            .to_string(),
                        guard,
                    ]
                })
                .collect();
            out.table(
                &[
                    "PROVIDER",
                    "WORKSPACE",
                    "STATUS",
                    "AUTH",
                    "CONVERSATION",
                    "ASK BEFORE",
                ],
                &rows,
            );
        }
        ConnectorCmd::Add {
            provider,
            webhook,
            api_key,
            conversation,
            workspace,
            ask_before,
        } => {
            ensure_ando_only(&provider)?;
            if webhook.is_none() && api_key.is_none() {
                return Err(CliFailure::validation(
                    "Pass `--webhook <url>`, `--api-key <key>`, or both to connect Ando.",
                )
                .into());
            }
            let (ask_before_post, ask_before_dm) = parse_ask_before(ask_before.as_deref())?;
            let body = json!({
                "webhook_url": webhook,
                "api_key": api_key,
                "default_conversation": conversation,
                "workspace_label": workspace,
                "ask_before_post": ask_before_post,
                "ask_before_dm": ask_before_dm,
            });
            let v = client
                .dashboard(Method::PUT, "/api/v1/connectors/ando", Some(body))
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet("ando") {
                return Ok(());
            }
            let ws = v["workspace_label"].as_str().unwrap_or("Ando Workspace");
            let guard = format_ask_before(
                v["ask_before_post"].as_bool().unwrap_or(ask_before_post),
                v["ask_before_dm"].as_bool().unwrap_or(ask_before_dm),
            );
            out.ok(&format!(
                "Connected {}   {ws}   {}",
                color_cyan("ando", out.color),
                out.dim(&format!("(ask before: {guard})"))
            ));
        }
        ConnectorCmd::Test { provider, message } => {
            ensure_ando_only(&provider)?;
            let v = client
                .dashboard(
                    Method::POST,
                    "/api/v1/connectors/ando/test",
                    Some(json!({ "message": message })),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let ok = v["ok"].as_bool().unwrap_or(true);
            if out.emit_quiet(if ok { "ok" } else { "error" }) {
                return Ok(());
            }
            let detail = v["detail"]
                .as_str()
                .unwrap_or("Ando test delivery succeeded");
            if ok {
                out.ok(&format!("Ando test passed — {detail}"));
            } else {
                return Err(CliFailure::new(1, format!("Ando test failed: {detail}")).into());
            }
        }
        ConnectorCmd::Rm { provider } => {
            ensure_ando_only(&provider)?;
            let v = client
                .dashboard(Method::DELETE, "/api/v1/connectors/ando", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            if out.emit_quiet("ando") {
                return Ok(());
            }
            out.ok("Disconnected ando and cleared saved credentials.");
        }
        ConnectorCmd::Inbound { rotate } => {
            let (method, path) = if rotate {
                (Method::POST, "/api/v1/connectors/ando/inbound/rotate")
            } else {
                (Method::GET, "/api/v1/connectors/ando/inbound")
            };
            let v = client.dashboard(method, path, None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let inbound_url = v["inbound_url"].as_str().unwrap_or("");
            if out.emit_quiet(inbound_url) {
                return Ok(());
            }
            if rotate || v["rotated"].as_bool().unwrap_or(false) {
                out.ok("Rotated Ando inbound webhook URL");
            } else {
                out.heading("ANDO INBOUND WEBHOOK");
            }
            println!("  url        {}", color_cyan(inbound_url, out.color));
            if let Some(ws) = v["workspace_label"].as_str().filter(|s| !s.is_empty()) {
                println!("  workspace  {ws}");
            }
            let enabled = v["inbound_enabled"].as_bool().unwrap_or(true);
            let has_secret = v["has_signing_secret"].as_bool().unwrap_or(false);
            let connected = v["connected"].as_bool().unwrap_or(false);
            println!(
                "  enabled    {}",
                if enabled {
                    color_green("yes", out.color)
                } else {
                    color_dim("no", out.color)
                }
            );
            println!(
                "  signing    {}",
                if has_secret {
                    "HMAC-SHA256 secret configured"
                } else {
                    "not set (optional)"
                }
            );
            println!(
                "  connected  {}",
                if connected {
                    color_green("yes", out.color)
                } else {
                    color_dim("no", out.color)
                }
            );
        }
    }
    Ok(())
}

// --- Formatting & Validation Helpers -----------------------------------------

fn ensure_ando_only(provider: &str) -> Result<()> {
    if !provider.trim().eq_ignore_ascii_case("ando") {
        return Err(CliFailure::validation(format!(
            "Unsupported connector '{provider}'. Only `ando` is supported in v1."
        ))
        .into());
    }
    Ok(())
}

pub fn parse_connect_providers(items: &[String]) -> Result<bool> {
    let mut connect_ando = false;
    for raw in items {
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            ensure_ando_only(part)?;
            connect_ando = true;
        }
    }
    Ok(connect_ando)
}

pub fn parse_daily_cap_cents(raw: &str) -> Result<i64> {
    let cleaned = raw
        .trim()
        .trim_start_matches('$')
        .trim_end_matches("/day")
        .trim_end_matches("/d")
        .trim();
    let dollars: f64 = cleaned.parse().map_err(|_| {
        CliFailure::validation(format!(
            "Invalid --cap '{raw}'. Use a daily dollar amount like `15/day` or `25`."
        ))
    })?;
    if !dollars.is_finite() || dollars < 0.0 || dollars > 100_000.0 {
        return Err(CliFailure::validation("Daily cap must be between $0 and $100,000.").into());
    }
    Ok((dollars * 100.0).round() as i64)
}

pub fn parse_ask_before(raw: Option<&str>) -> Result<(bool, bool)> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((true, true));
    };
    if val.eq_ignore_ascii_case("none") || val.eq_ignore_ascii_case("off") {
        return Ok((false, false));
    }
    if val.eq_ignore_ascii_case("all") {
        return Ok((true, true));
    }
    let mut post = false;
    let mut dm = false;
    for tok in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok.to_ascii_lowercase().as_str() {
            "post" | "posts" | "channel" | "external" => post = true,
            "dm" | "dms" | "direct" => dm = true,
            other => {
                return Err(CliFailure::validation(format!(
                    "Unknown --ask-before rule '{other}'. Valid values: `post`, `dm`, `all`, `none`."
                ))
                .into());
            }
        }
    }
    Ok((post, dm))
}

fn format_ask_before(post: bool, dm: bool) -> String {
    match (post, dm) {
        (true, true) => "post, dm".into(),
        (true, false) => "post".into(),
        (false, true) => "dm".into(),
        (false, false) => "none".into(),
    }
}

fn format_dollars(cents: i64) -> String {
    if cents % 100 == 0 {
        format!("${}", cents / 100)
    } else {
        format!("${:.2}", cents as f64 / 100.0)
    }
}

fn format_cap(cents: i64) -> String {
    format!("{}/day", format_dollars(cents))
}

fn enc(s: &str) -> String {
    url::form_urlencoded::byte_serialize(s.as_bytes()).collect()
}

fn clean_resource_id(raw: &str) -> &str {
    raw.trim().trim_start_matches('#')
}

fn format_run_status(status: &str) -> &str {
    match status {
        "suspended_for_approval" => "suspended",
        other => other,
    }
}

fn format_run_turns(turn_count: i64, max_turns: i64) -> String {
    if max_turns > 0 {
        format!("{turn_count}/{max_turns}")
    } else {
        turn_count.to_string()
    }
}

fn format_run_summary(run: &Value) -> String {
    if let Some(summary) = run["summary"].as_str().filter(|s| !s.trim().is_empty()) {
        return summary.to_string();
    }
    if let Some(err) = run["error"].as_str().filter(|s| !s.trim().is_empty()) {
        return format!("error: {err}");
    }
    if let Some(tool) = run["pending_tool_name"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        if let Some(ap_id) = run["pending_approval_id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
        {
            return format!("waiting for approval #{ap_id} ({tool})");
        }
        return format!("waiting for approval ({tool})");
    }
    "—".to_string()
}

fn short_time(ts: &str) -> String {
    if let Some(t_idx) = ts.find('T') {
        let rest = &ts[t_idx + 1..];
        if rest.len() >= 5 {
            return rest[..5].to_string();
        }
    }
    if ts.len() >= 5 {
        ts[..5].to_string()
    } else {
        "--:--".to_string()
    }
}

fn color_cyan(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[38;2;115;174;255m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn color_green(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[38;2;104;211;145m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn color_amber(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[38;2;246;173;85m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn color_yellow(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[1;38;2;251;231;8m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn color_red(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[38;2;252;129;129m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn color_dim(text: &str, color: bool) -> String {
    if color {
        format!("\x1b[2m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn agent_status_badge(status: &str, color: bool) -> String {
    if !color {
        return status.to_string();
    }
    match status {
        "running" | "connected" | "done" | "completed" => color_green(status, true),
        "coordinating" | "coord" | "in_progress" => color_cyan(status, true),
        "waiting" | "blocked" | "pending" | "suspended" | "suspended_for_approval" => {
            color_amber(status, true)
        }
        "paused" | "disconnected" | "todo" | "cancelled" => color_dim(status, true),
        "error" | "failed" | "rejected" => color_red(status, true),
        _ => status.to_string(),
    }
}

fn render_swarm_tree(members: &[Value], out: &Output) {
    let name_w = members
        .iter()
        .map(|m| m["name"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(6)
        .max(6);
    let role_w = members
        .iter()
        .map(|m| m["role"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(8)
        .max(8);
    let status_w = members
        .iter()
        .map(|m| m["status"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(7)
        .max(7);

    let last = members.len().saturating_sub(1);
    for (idx, m) in members.iter().enumerate() {
        let branch_char = if idx == last { "└─" } else { "├─" };
        let name = m["name"].as_str().unwrap_or("?");
        let role = m["role"].as_str().unwrap_or("-");
        let status = m["status"].as_str().unwrap_or("running");
        let detail = m["branch"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| m["status_line"].as_str().filter(|s| !s.is_empty()))
            .unwrap_or("");
        let name_pad = " ".repeat(name_w.saturating_sub(name.chars().count()));
        let role_pad = " ".repeat(role_w.saturating_sub(role.chars().count()));
        let status_pad = " ".repeat(status_w.saturating_sub(status.chars().count()));
        println!(
            "  {} {}{name_pad}   {}{role_pad}   {}{status_pad}   {}",
            out.dim(branch_char),
            color_cyan(name, out.color),
            out.dim(role),
            agent_status_badge(status, out.color),
            color_cyan(detail, out.color),
        );
    }
}

fn render_inbox_rows(items: &[Value], out: &Output) {
    let id_w = items
        .iter()
        .map(|a| a["id"].as_str().unwrap_or("").chars().count() + 1)
        .max()
        .unwrap_or(7);
    let agent_w = items
        .iter()
        .map(|a| a["agent_name"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(6);
    let role_w = items
        .iter()
        .map(|a| a["agent_role"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(8);
    let title_w = items
        .iter()
        .map(|a| {
            a["title"]
                .as_str()
                .or_else(|| a["summary"].as_str())
                .unwrap_or("")
                .chars()
                .count()
        })
        .max()
        .unwrap_or(20)
        .min(48);

    for ap in items {
        let raw_id = format!("#{}", ap["id"].as_str().unwrap_or("?"));
        let agent = ap["agent_name"].as_str().unwrap_or("?");
        let role = ap["agent_role"].as_str().unwrap_or("");
        let title = truncate_str(
            ap["title"]
                .as_str()
                .or_else(|| ap["summary"].as_str())
                .unwrap_or(""),
            title_w,
        );
        let target = ap["target_label"].as_str().unwrap_or("ando");
        let id_pad = " ".repeat(id_w.saturating_sub(raw_id.chars().count()));
        let ag_pad = " ".repeat(agent_w.saturating_sub(agent.chars().count()));
        let rl_pad = " ".repeat(role_w.saturating_sub(role.chars().count()));
        let tt_pad = " ".repeat(title_w.saturating_sub(title.chars().count()));
        println!(
            "{}{id_pad}  {}{ag_pad}  {}{rl_pad}  {title}{tt_pad}  {}",
            out.accent(&raw_id),
            color_cyan(agent, out.color),
            out.dim(role),
            out.dim(&format!("[{target}]")),
        );
    }
}

// --- Interactive `marin agent dash` TUI --------------------------------------

#[derive(Debug, Clone, Default)]
pub struct DashData {
    pub org_name: String,
    pub user_name: String,
    pub spent_today_cents: i64,
    pub daily_cap_cents: i64,
    pub agents: Vec<DashAgent>,
    pub swarms: Vec<DashSwarm>,
    pub approvals: Vec<DashApproval>,
    pub connector: Option<DashConnector>,
    pub recent_events: Vec<DashEvent>,
}

#[derive(Debug, Clone)]
pub struct DashAgent {
    pub id: String,
    pub name: String,
    pub role: String,
    pub swarm_id: Option<String>,
    pub swarm_name: Option<String>,
    pub status: String,
    pub status_line: String,
    pub schedule: String,
    pub model: String,
    pub branch: Option<String>,
    pub sandbox_label: Option<String>,
    pub spent_today_cents: i64,
    pub daily_cap_cents: i64,
    pub connectors: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DashSwarm {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub deliverables_done: i64,
    pub deliverables_total: i64,
}

#[derive(Debug, Clone)]
pub struct DashApproval {
    pub id: String,
    pub agent_id: String,
    pub agent_name: String,
    pub title: String,
    pub summary: String,
    pub preview_text: String,
    pub diff_snippet: Option<String>,
    pub target_label: String,
    pub choices: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DashConnector {
    pub workspace_label: String,
    pub status: String,
    pub default_conversation: Option<String>,
    pub ask_before_post: bool,
    pub ask_before_dm: bool,
}

#[derive(Debug, Clone)]
pub struct DashEvent {
    pub time: String,
    pub author: String,
    pub body: String,
    pub agent_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DashViewMode {
    Tree,
    Table,
}

#[derive(Debug, Clone)]
pub struct DashState {
    pub data: DashData,
    pub selected: usize,
    pub selected_choice: usize,
    pub view: DashViewMode,
    pub compose_mode: bool,
    pub compose_buf: String,
    pub toast: Option<String>,
}

impl DashState {
    pub fn new(data: DashData, table: bool) -> Self {
        let mut st = Self {
            data,
            selected: 0,
            selected_choice: 0,
            view: if table {
                DashViewMode::Table
            } else {
                DashViewMode::Tree
            },
            compose_mode: false,
            compose_buf: String::new(),
            toast: None,
        };
        // Default selection to the first agent with a pending approval, if any.
        let ordered = st.ordered_agents();
        if let Some(pos) = ordered.iter().position(|a| st.approval_for(a).is_some()) {
            st.selected = pos;
        }
        st
    }

    pub fn ordered_agents(&self) -> Vec<&DashAgent> {
        let mut out = Vec::with_capacity(self.data.agents.len());
        // Individual agents first
        for a in &self.data.agents {
            if a.swarm_id.is_none() {
                out.push(a);
            }
        }
        // Then grouped by swarm in swarm order
        let mut seen_swarms = Vec::new();
        for sw in &self.data.swarms {
            seen_swarms.push(sw.id.as_str());
            for a in &self.data.agents {
                if a.swarm_id.as_deref() == Some(sw.id.as_str()) {
                    out.push(a);
                }
            }
        }
        // Any remaining swarm members whose swarm wasn't in `swarms`
        for a in &self.data.agents {
            if let Some(sid) = a.swarm_id.as_deref()
                && !seen_swarms.contains(&sid)
            {
                out.push(a);
            }
        }
        out
    }

    pub fn selected_agent(&self) -> Option<&DashAgent> {
        let ordered = self.ordered_agents();
        if ordered.is_empty() {
            return None;
        }
        let idx = self.selected.min(ordered.len() - 1);
        Some(ordered[idx])
    }

    pub fn approval_for(&self, agent: &DashAgent) -> Option<&DashApproval> {
        self.data
            .approvals
            .iter()
            .find(|ap| ap.agent_id == agent.id || ap.agent_name.eq_ignore_ascii_case(&agent.name))
    }

    pub fn active_approval(&self) -> Option<&DashApproval> {
        if let Some(ag) = self.selected_agent()
            && let Some(ap) = self.approval_for(ag)
        {
            return Some(ap);
        }
        None
    }

    pub fn move_selection(&mut self, delta: isize) {
        let len = self.ordered_agents().len();
        if len == 0 {
            self.selected = 0;
            return;
        }
        let cur = self.selected.min(len - 1) as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        self.selected = next;
        self.selected_choice = 0;
    }

    pub fn clamp(&mut self) {
        let len = self.ordered_agents().len();
        if len == 0 {
            self.selected = 0;
        } else if self.selected >= len {
            self.selected = len - 1;
        }
    }
}

async fn fetch_dash_data(client: &MarinClient) -> Result<DashData> {
    let (agents_v, swarms_v, inbox_v, conn_v) = tokio::try_join!(
        client.dashboard(Method::GET, "/api/v1/agents", None),
        client.dashboard(Method::GET, "/api/v1/swarms", None),
        client.dashboard(Method::GET, "/api/v1/agents/inbox", None),
        client.dashboard(Method::GET, "/api/v1/connectors", None),
    )?;
    Ok(dash_data_from_json(&agents_v, &swarms_v, &inbox_v, &conn_v))
}

pub fn dash_data_from_json(
    agents_v: &Value,
    swarms_v: &Value,
    inbox_v: &Value,
    conn_v: &Value,
) -> DashData {
    let summary = &agents_v["summary"];
    let org_name = summary["org_name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("Marin Organization")
        .to_string();
    let user_name = summary["user_name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("You")
        .to_string();

    let agents: Vec<DashAgent> = agents_v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|a| DashAgent {
            id: a["id"].as_str().unwrap_or("").to_string(),
            name: a["name"].as_str().unwrap_or("?").to_string(),
            role: a["role"].as_str().unwrap_or("").to_string(),
            swarm_id: a["swarm_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            swarm_name: a["swarm_name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            status: a["status"].as_str().unwrap_or("running").to_string(),
            status_line: a["status_line"].as_str().unwrap_or("").to_string(),
            schedule: a["schedule"].as_str().unwrap_or("continuous").to_string(),
            model: a["model"].as_str().unwrap_or("").to_string(),
            branch: a["branch"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            sandbox_label: a["sandbox_label"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            spent_today_cents: a["spent_today_cents"].as_i64().unwrap_or(0),
            daily_cap_cents: a["daily_cap_cents"].as_i64().unwrap_or(0),
            connectors: a["connectors"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect(),
        })
        .collect();

    let swarms: Vec<DashSwarm> = swarms_v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|s| DashSwarm {
            id: s["id"].as_str().unwrap_or("").to_string(),
            name: s["name"].as_str().unwrap_or("?").to_string(),
            kind: s["kind"].as_str().unwrap_or("custom").to_string(),
            deliverables_done: s["deliverables_done"].as_i64().unwrap_or(0),
            deliverables_total: s["deliverables_total"].as_i64().unwrap_or(0),
        })
        .collect();

    let approvals: Vec<DashApproval> = inbox_v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|ap| {
            let mut choices: Vec<String> = ap["choices"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            if choices.is_empty() {
                choices = vec!["Approve & deliver".to_string(), "Reject draft".to_string()];
            }
            DashApproval {
                id: ap["id"].as_str().unwrap_or("").to_string(),
                agent_id: ap["agent_id"].as_str().unwrap_or("").to_string(),
                agent_name: ap["agent_name"].as_str().unwrap_or("?").to_string(),
                title: ap["title"].as_str().unwrap_or("").to_string(),
                summary: ap["summary"].as_str().unwrap_or("").to_string(),
                preview_text: ap["preview_text"].as_str().unwrap_or("").to_string(),
                diff_snippet: ap["diff_snippet"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                target_label: ap["target_label"].as_str().unwrap_or("ando").to_string(),
                choices,
            }
        })
        .collect();

    let connector = conn_v["data"]
        .as_array()
        .and_then(|arr| arr.iter().find(|c| c["provider"].as_str() == Some("ando")))
        .map(|c| DashConnector {
            workspace_label: c["workspace_label"]
                .as_str()
                .unwrap_or("Ando Workspace")
                .to_string(),
            status: c["status"].as_str().unwrap_or("disconnected").to_string(),
            default_conversation: c["default_conversation"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            ask_before_post: c["ask_before_post"].as_bool().unwrap_or(true),
            ask_before_dm: c["ask_before_dm"].as_bool().unwrap_or(true),
        });

    let recent_events: Vec<DashEvent> = agents_v["recent_events"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|ev| DashEvent {
            time: short_time(ev["created_at"].as_str().unwrap_or("")),
            author: ev["author_name"].as_str().unwrap_or("system").to_string(),
            body: ev["body"].as_str().unwrap_or("").to_string(),
            agent_id: ev["agent_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        })
        .collect();

    let spent_today_cents = summary["spent_today_cents"]
        .as_i64()
        .unwrap_or_else(|| agents.iter().map(|a| a.spent_today_cents).sum());
    let daily_cap_cents = summary["daily_cap_cents"]
        .as_i64()
        .unwrap_or_else(|| agents.iter().map(|a| a.daily_cap_cents).sum());

    DashData {
        org_name,
        user_name,
        spent_today_cents,
        daily_cap_cents,
        agents,
        swarms,
        approvals,
        connector,
        recent_events,
    }
}

async fn run_dash(
    client: &MarinClient,
    out: &Output,
    once: bool,
    table: bool,
    width_opt: Option<usize>,
    height_opt: Option<usize>,
    refresh_secs: u64,
) -> Result<()> {
    let data = fetch_dash_data(client).await?;

    if out.json || out.jq.is_some() {
        let payload = json!({
            "org_name": data.org_name,
            "agent_count": data.agents.len(),
            "swarm_count": data.swarms.len(),
            "waiting_count": data.approvals.len(),
            "spent_today_cents": data.spent_today_cents,
            "daily_cap_cents": data.daily_cap_cents,
        });
        out.emit_json(&payload)?;
        return Ok(());
    }

    let (term_w, term_h) = terminal_size();
    let width = width_opt.unwrap_or(term_w).max(88);
    let height = height_opt.unwrap_or(term_h).max(26);

    let mut state = DashState::new(data, table);

    if once || !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        let frame = render_dash_frame(&state, width, height, out.color);
        print!("{frame}");
        io::stdout().flush()?;
        return Ok(());
    }

    let _raw = RawTerminalGuard::enter()?;
    let refresh_every = std::time::Duration::from_secs(refresh_secs.max(2));
    let mut last_refresh = std::time::Instant::now();

    loop {
        let (tw, th) = terminal_size();
        let w = width_opt.unwrap_or(tw).max(88);
        let h = height_opt.unwrap_or(th).max(26);
        let frame = render_dash_frame(&state, w, h, out.color);
        print!("\x1b[H\x1b[2J{frame}");
        io::stdout().flush()?;

        let key = tokio::task::spawn_blocking(read_key_timeout).await??;
        match key {
            DashKey::None => {
                if !state.compose_mode && last_refresh.elapsed() >= refresh_every {
                    if let Ok(fresh) = fetch_dash_data(client).await {
                        state.data = fresh;
                        state.clamp();
                    }
                    last_refresh = std::time::Instant::now();
                }
            }
            DashKey::CtrlC => break,
            other if state.compose_mode => match other {
                DashKey::Esc => {
                    state.compose_mode = false;
                    state.compose_buf.clear();
                    state.toast = Some("Cancelled message".into());
                }
                DashKey::Enter => {
                    let msg = state.compose_buf.trim().to_string();
                    state.compose_mode = false;
                    state.compose_buf.clear();
                    if !msg.is_empty()
                        && let Some(ag) = state.selected_agent().cloned()
                    {
                        match client
                            .dashboard(
                                Method::POST,
                                &format!("/api/v1/agents/{}/message", enc(&ag.id)),
                                Some(json!({ "message": msg })),
                            )
                            .await
                        {
                            Ok(_) => {
                                state.toast = Some(format!("✓ Sent message to @{}", ag.name));
                                if let Ok(fresh) = fetch_dash_data(client).await {
                                    state.data = fresh;
                                    state.clamp();
                                }
                            }
                            Err(e) => {
                                state.toast = Some(format!("! Failed to send: {e}"));
                            }
                        }
                    }
                }
                DashKey::Backspace => {
                    state.compose_buf.pop();
                }
                DashKey::Char(c) if state.compose_buf.chars().count() < 160 => {
                    state.compose_buf.push(c);
                }
                _ => {}
            },
            DashKey::Char('q') => break,
            DashKey::Up | DashKey::Char('k') => {
                state.move_selection(-1);
                state.toast = None;
            }
            DashKey::Down | DashKey::Char('j') => {
                state.move_selection(1);
                state.toast = None;
            }
            DashKey::Tab => {
                state.view = match state.view {
                    DashViewMode::Tree => DashViewMode::Table,
                    DashViewMode::Table => DashViewMode::Tree,
                };
            }
            DashKey::Char('1') => {
                if let Some(ap) = state.active_approval().cloned()
                    && !ap.choices.is_empty()
                {
                    state.selected_choice = 0;
                    state.toast = Some(format!("Selected [1] {}", ap.choices[0]));
                }
            }
            DashKey::Char('2') => {
                if let Some(ap) = state.active_approval().cloned()
                    && ap.choices.len() > 1
                {
                    state.selected_choice = 1;
                    state.toast = Some(format!("Selected [2] {}", ap.choices[1]));
                }
            }
            DashKey::Char('3') => {
                if let Some(ap) = state.active_approval().cloned()
                    && ap.choices.len() > 2
                {
                    state.selected_choice = 2;
                    state.toast = Some(format!("Selected [3] {}", ap.choices[2]));
                }
            }
            DashKey::Char('a') | DashKey::Enter => {
                if let Some(ap) = state.active_approval().cloned() {
                    let choice = ap.choices.get(state.selected_choice).cloned();
                    match client
                        .dashboard(
                            Method::POST,
                            &format!("/api/v1/agents/approvals/{}/approve", enc(&ap.id)),
                            Some(json!({ "choice": choice })),
                        )
                        .await
                    {
                        Ok(_) => {
                            state.toast =
                                Some(format!("✓ Approved #{} for {}", ap.id, ap.agent_name));
                            if let Ok(fresh) = fetch_dash_data(client).await {
                                state.data = fresh;
                                state.clamp();
                            }
                            last_refresh = std::time::Instant::now();
                        }
                        Err(e) => {
                            state.toast = Some(format!("! Approve failed: {e}"));
                        }
                    }
                } else {
                    state.toast = Some("No pending approval on the selected agent".into());
                }
            }
            DashKey::Char('x') => {
                if let Some(ap) = state.active_approval().cloned() {
                    match client
                        .dashboard(
                            Method::POST,
                            &format!("/api/v1/agents/approvals/{}/reject", enc(&ap.id)),
                            Some(json!({})),
                        )
                        .await
                    {
                        Ok(_) => {
                            state.toast = Some(format!("✓ Rejected #{}", ap.id));
                            if let Ok(fresh) = fetch_dash_data(client).await {
                                state.data = fresh;
                                state.clamp();
                            }
                            last_refresh = std::time::Instant::now();
                        }
                        Err(e) => {
                            state.toast = Some(format!("! Reject failed: {e}"));
                        }
                    }
                }
            }
            DashKey::Char('m') => {
                if state.selected_agent().is_some() {
                    state.compose_mode = true;
                    state.compose_buf.clear();
                    state.toast = Some("Type message and press Enter (Esc to cancel)".into());
                }
            }
            DashKey::Char('r') => {
                match fetch_dash_data(client).await {
                    Ok(fresh) => {
                        state.data = fresh;
                        state.clamp();
                        state.toast = Some("✓ Refreshed".into());
                    }
                    Err(e) => {
                        state.toast = Some(format!("! Refresh failed: {e}"));
                    }
                }
                last_refresh = std::time::Instant::now();
            }
            _ => {}
        }
    }
    Ok(())
}

/// Render one complete TUI frame as a string (pure function — directly unit-tested!).
pub fn render_dash_frame(state: &DashState, width: usize, height: usize, color: bool) -> String {
    let width = width.max(88);
    let height = height.max(24);
    let mut lines = Vec::with_capacity(height);

    // 1. Top header bar
    let waiting = state.data.approvals.len();
    let left_hdr = format!(
        "{} agent dash  {}  {}",
        color_yellow("//. marin", color),
        color_dim("|", color),
        state.data.org_name
    );
    let waiting_part = if waiting > 0 {
        color_amber(&format!("{waiting} waiting"), color)
    } else {
        color_dim("0 waiting", color)
    };
    let right_hdr = format!(
        "{} agents · {} swarms · {} · {} / {} today",
        state.data.agents.len(),
        state.data.swarms.len(),
        waiting_part,
        format_dollars(state.data.spent_today_cents),
        format_dollars(state.data.daily_cap_cents),
    );
    let hdr_gap = width.saturating_sub(vis_len(&left_hdr) + vis_len(&right_hdr));
    lines.push(format!(
        "{left_hdr}{}{right_hdr}",
        " ".repeat(hdr_gap.max(1))
    ));
    lines.push(color_dim(&"─".repeat(width), color));

    // 2. Two-column body
    let body_h = height.saturating_sub(4).max(18);
    let left_w = ((width as f64) * 0.52).round() as usize;
    let right_w = width.saturating_sub(left_w + 2).max(38);

    let left_box = build_left_pane(state, left_w, body_h, color);
    let right_box = build_right_pane(state, right_w, body_h, color);

    for i in 0..body_h {
        let l = left_box.get(i).map(String::as_str).unwrap_or("");
        let r = right_box.get(i).map(String::as_str).unwrap_or("");
        lines.push(format!(
            "{}  {}",
            pad_visible(l, left_w),
            pad_visible(r, right_w)
        ));
    }

    // 3. Bottom hotkey bar
    let mode_label = match state.view {
        DashViewMode::Tree => "Table",
        DashViewMode::Table => "Org Tree",
    };
    let bar = if state.compose_mode {
        format!(
            "{} Send   {} Cancel",
            color_dim("[Enter]", color),
            color_dim("[Esc]", color)
        )
    } else {
        format!(
            "{} Select  {} Decide  {} Approve  {} Reject  {} Message  {} Refresh  {} {mode_label}  {} Quit",
            color_dim("[↑↓]", color),
            color_dim("[1-3]", color),
            color_dim("[a]", color),
            color_dim("[x]", color),
            color_dim("[m]", color),
            color_dim("[r]", color),
            color_dim("[Tab]", color),
            color_dim("[q]", color),
        )
    };
    lines.push(color_dim(&"─".repeat(width), color));
    if let Some(toast) = state.toast.as_deref() {
        let gap = width.saturating_sub(vis_len(&bar) + vis_len(toast));
        lines.push(format!(
            "{bar}{}{}",
            " ".repeat(gap.max(1)),
            color_yellow(toast, color)
        ));
    } else {
        lines.push(bar);
    }

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn build_left_pane(state: &DashState, width: usize, height: usize, color: bool) -> Vec<String> {
    let inner_w = width.saturating_sub(4);
    let (title, hint) = match state.view {
        DashViewMode::Tree => ("Org Tree [Simple]", "[Tab] Table"),
        DashViewMode::Table => ("Agents Table", "[Tab] Org Tree"),
    };
    let mut rows: Vec<String> = Vec::new();
    let ordered = state.ordered_agents();
    let sel_id = state.selected_agent().map(|a| a.id.as_str());

    if ordered.is_empty() {
        rows.push(String::new());
        rows.push(color_dim("  No agents running yet.", color));
        rows.push(color_dim(
            "  Run `marin agent create --template sdr` or `marin swarm launch`.",
            color,
        ));
    } else if state.view == DashViewMode::Tree {
        rows.push(format!("{} (You)", state.data.user_name));

        // Build groups: Individual agents + each swarm
        let mut groups: Vec<(String, Vec<&DashAgent>)> = Vec::new();
        let solo: Vec<&DashAgent> = ordered
            .iter()
            .copied()
            .filter(|a| a.swarm_id.is_none())
            .collect();
        if !solo.is_empty() {
            groups.push(("Individual agents".to_string(), solo));
        }

        let mut by_swarm: BTreeMap<String, Vec<&DashAgent>> = BTreeMap::new();
        for a in ordered.iter().copied() {
            if let Some(sid) = a.swarm_id.as_deref() {
                by_swarm.entry(sid.to_string()).or_default().push(a);
            }
        }
        for sw in &state.data.swarms {
            if let Some(members) = by_swarm.remove(&sw.id) {
                let has_sbx = members.iter().any(|m| m.sandbox_label.is_some());
                let label = if has_sbx || sw.kind == "engineering" {
                    format!("{} ({} · Sandboxes)", sw.name, members.len())
                } else if sw.deliverables_total > 0 {
                    let pct =
                        ((sw.deliverables_done * 100) / sw.deliverables_total.max(1)).clamp(0, 100);
                    format!("{} ({} · {pct}%)", sw.name, members.len())
                } else {
                    format!("{} ({})", sw.name, members.len())
                };
                groups.push((label, members));
            }
        }
        for (sid, members) in by_swarm {
            let label = members
                .first()
                .and_then(|m| m.swarm_name.clone())
                .unwrap_or(sid);
            groups.push((format!("{label} ({})", members.len()), members));
        }

        let group_last = groups.len().saturating_sub(1);
        for (g_idx, (group_title, members)) in groups.into_iter().enumerate() {
            let g_branch = if g_idx == group_last {
                "└─"
            } else {
                "├─"
            };
            let g_cont = if g_idx == group_last { "   " } else { "│  " };
            rows.push(format!("{} {}", color_dim(g_branch, color), group_title));

            let m_last = members.len().saturating_sub(1);
            for (m_idx, ag) in members.into_iter().enumerate() {
                let m_branch = if m_idx == m_last { "└─" } else { "├─" };
                let is_sel = sel_id == Some(ag.id.as_str());
                let has_ap = state.approval_for(ag).is_some();
                let icon = status_glyph(&ag.status, has_ap, color);
                let name_role =
                    truncate_str(&format!("{} · {}", ag.name, short_role(&ag.role)), 21);
                let st_raw = short_status(&ag.status, has_ap);
                let st = agent_status_badge(st_raw, color);
                let note_src = ag
                    .branch
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(ag.status_line.as_str());
                let note_budget = inner_w.saturating_sub(39).max(8);
                let note = truncate_str(note_src, note_budget);

                let nr_pad = " ".repeat(21usize.saturating_sub(name_role.chars().count()));
                let st_pad = " ".repeat(8usize.saturating_sub(st_raw.chars().count()));
                let raw_line = format!(
                    "{}{} {} {name_role}{nr_pad} {st}{st_pad} {note}",
                    color_dim(g_cont, color),
                    color_dim(m_branch, color),
                    icon
                );
                if is_sel {
                    rows.push(highlight_selected_row(&raw_line, inner_w, color));
                } else {
                    rows.push(raw_line);
                }
            }
        }
    } else {
        // Table view
        let hdr = format!(
            "{:<11} {:<12} {:<10} {}",
            "AGENT", "ROLE", "STATE", "ACTIVITY"
        );
        rows.push(color_dim(&hdr, color));
        for ag in ordered {
            let is_sel = sel_id == Some(ag.id.as_str());
            let has_ap = state.approval_for(ag).is_some();
            let name = truncate_str(&ag.name, 10);
            let role = truncate_str(&short_role(&ag.role), 11);
            let st_raw = short_status(&ag.status, has_ap);
            let st = agent_status_badge(st_raw, color);
            let note_budget = inner_w.saturating_sub(36).max(8);
            let note = truncate_str(
                ag.branch
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(ag.status_line.as_str()),
                note_budget,
            );
            let line = format!(
                "{:<11} {:<12} {}{} {note}",
                name,
                role,
                st,
                " ".repeat(10usize.saturating_sub(st_raw.chars().count()))
            );
            if is_sel {
                rows.push(highlight_selected_row(&line, inner_w, color));
            } else {
                rows.push(line);
            }
        }
    }

    draw_box(title, Some(hint), &rows, width, height, color, false)
}

fn build_right_pane(state: &DashState, width: usize, height: usize, color: bool) -> Vec<String> {
    let inner_w = width.saturating_sub(4);
    let steer_h = 6usize;
    let sbx_h = 6usize;
    let top_h = height.saturating_sub(steer_h + sbx_h).max(10);

    // Top box: Decision needed (if selected agent has pending approval) OR Agent overview
    let top_box = if let Some(ap) = state.active_approval() {
        let mut content = Vec::new();
        let prompt = if !ap.summary.is_empty() {
            &ap.summary
        } else {
            &ap.title
        };
        for line in wrap_text(prompt, inner_w) {
            content.push(line);
        }
        if let Some(diff) = ap.diff_snippet.as_deref() {
            content.push(String::new());
            for dl in diff.lines().take(4) {
                let clipped = truncate_str(dl, inner_w.saturating_sub(2));
                if dl.trim_start().starts_with('+') {
                    content.push(format!("  {}", color_green(&clipped, color)));
                } else if dl.trim_start().starts_with('-') {
                    content.push(format!("  {}", color_red(&clipped, color)));
                } else {
                    content.push(format!("  {}", color_dim(&clipped, color)));
                }
            }
        } else if !ap.preview_text.is_empty() {
            content.push(String::new());
            for pl in wrap_text(&ap.preview_text, inner_w.saturating_sub(2))
                .into_iter()
                .take(3)
            {
                content.push(format!("  {}", color_dim(&pl, color)));
            }
        }
        content.push(String::new());
        for (idx, choice) in ap.choices.iter().take(3).enumerate() {
            let label = format!(
                "[{}] {}",
                idx + 1,
                truncate_str(choice, inner_w.saturating_sub(6))
            );
            if idx == state.selected_choice {
                if color {
                    let padded = format!(
                        " {label}{}",
                        " ".repeat(inner_w.saturating_sub(label.chars().count() + 1))
                    );
                    content.push(format!(
                        "\x1b[1;48;2;251;231;8;38;2;20;18;16m{padded}\x1b[0m"
                    ));
                } else {
                    content.push(format!("> {label}"));
                }
            } else {
                content.push(format!(" {label}"));
            }
        }
        let target_hint = (!ap.target_label.is_empty()).then_some(ap.target_label.as_str());
        draw_box(
            &format!("Decision needed · #{}", ap.id),
            target_hint,
            &content,
            width,
            top_h,
            color,
            true,
        )
    } else if let Some(ag) = state.selected_agent() {
        let mut content = Vec::new();
        content.push(format!(
            "{}  {}",
            color_cyan(&ag.name, color),
            color_dim(&ag.role, color)
        ));
        content.push(format!(
            "Status    {}   Schedule: {}",
            agent_status_badge(&ag.status, color),
            ag.schedule
        ));
        if !ag.model.is_empty() {
            content.push(format!("Model     {}", ag.model));
        }
        content.push(format!(
            "Budget    {} / {} today",
            format_dollars(ag.spent_today_cents),
            format_dollars(ag.daily_cap_cents)
        ));
        if !ag.status_line.is_empty() {
            content.push(String::new());
            for l in wrap_text(&ag.status_line, inner_w).into_iter().take(3) {
                content.push(l);
            }
        }
        if !state.data.approvals.is_empty() {
            content.push(String::new());
            content.push(color_amber(
                &format!(
                    "{} pending approval(s) on other agents — use ↑↓ to inspect",
                    state.data.approvals.len()
                ),
                color,
            ));
        }
        draw_box(
            &format!("Agent overview · {}", ag.name),
            None,
            &content,
            width,
            top_h,
            color,
            false,
        )
    } else {
        let content = vec![
            "No agents selected.".into(),
            color_dim("Create an agent or launch a swarm to begin.", color),
        ];
        draw_box("Agent overview", None, &content, width, top_h, color, false)
    };

    // Middle box: Sandbox & Connectors
    let mut sbx_rows = Vec::new();
    let sbx_text = state
        .selected_agent()
        .and_then(|a| a.sandbox_label.as_deref())
        .unwrap_or("Hosted runner (no KVM sandbox attached)");
    let branch_text = state
        .selected_agent()
        .and_then(|a| a.branch.as_deref())
        .unwrap_or("—");
    let agent_uses_ando = state
        .selected_agent()
        .is_some_and(|a| a.connectors.iter().any(|c| c.eq_ignore_ascii_case("ando")));
    let tools_text = match &state.data.connector {
        Some(c) if c.status == "connected" => {
            let conv = c
                .default_conversation
                .as_deref()
                .map(|v| format!(" ({v})"))
                .unwrap_or_default();
            let guard = format_ask_before(c.ask_before_post, c.ask_before_dm);
            let scope = if agent_uses_ando {
                "enabled"
            } else {
                "org-level"
            };
            format!(
                "Ando · {}{conv} · {scope} · ask: {guard}",
                c.workspace_label
            )
        }
        _ => "Ando not connected (`marin connector add ando`)".to_string(),
    };
    sbx_rows.push(format!(
        "{} {}",
        color_dim("Sandbox  ", color),
        truncate_str(sbx_text, inner_w.saturating_sub(10))
    ));
    sbx_rows.push(format!(
        "{} {}",
        color_dim("Branch   ", color),
        truncate_str(branch_text, inner_w.saturating_sub(10))
    ));
    sbx_rows.push(format!(
        "{} {}",
        color_dim("Tools    ", color),
        truncate_str(&tools_text, inner_w.saturating_sub(10))
    ));
    let sbx_box = draw_box(
        "Sandbox & Connectors",
        None,
        &sbx_rows,
        width,
        sbx_h,
        color,
        false,
    );

    // Bottom box: Steer agent
    let mut steer_rows = Vec::new();
    let sel_ag = state.selected_agent();
    let matching_ev = sel_ag
        .and_then(|ag| {
            state.data.recent_events.iter().find(|ev| {
                ev.agent_id.as_deref() == Some(ag.id.as_str())
                    || ev.author.eq_ignore_ascii_case(&ag.name)
            })
        })
        .or_else(|| state.data.recent_events.first());

    if let Some(ev) = matching_ev {
        let prefix = format!(
            "{} {} ",
            color_dim(&ev.time, color),
            color_amber(&ev.author, color)
        );
        let budget =
            inner_w.saturating_sub(ev.time.chars().count() + ev.author.chars().count() + 2);
        steer_rows.push(format!("{prefix}{}", truncate_str(&ev.body, budget)));
    } else {
        steer_rows.push(color_dim("No recent updates yet.", color));
    }
    let handle = sel_ag.map(|a| a.name.as_str()).unwrap_or("agent");
    if state.compose_mode {
        let cursor = if color {
            "\x1b[48;2;251;231;8m \x1b[0m"
        } else {
            "_"
        };
        let typed = truncate_str(
            &state.compose_buf,
            inner_w.saturating_sub(handle.chars().count() + 6),
        );
        steer_rows.push(format!("> @{handle} {typed}{cursor}"));
    } else {
        let cursor = if color {
            "\x1b[48;2;251;231;8m \x1b[0m"
        } else {
            "_"
        };
        steer_rows.push(format!("{} @{handle} {cursor}", color_dim(">", color)));
    }
    let steer_box = draw_box(
        "Steer agent",
        None,
        &steer_rows,
        width,
        steer_h,
        color,
        false,
    );

    let mut combined = Vec::with_capacity(height);
    combined.extend(top_box);
    combined.extend(sbx_box);
    combined.extend(steer_box);
    combined.truncate(height);
    combined
}

fn draw_box(
    title: &str,
    right_hint: Option<&str>,
    content: &[String],
    width: usize,
    height: usize,
    color: bool,
    accent_border: bool,
) -> Vec<String> {
    let inner_w = width.saturating_sub(4);
    let inner_h = height.saturating_sub(2);
    let border = |s: &str| {
        if accent_border {
            color_amber(s, color)
        } else {
            color_dim(s, color)
        }
    };
    let title_styled = if accent_border {
        color_amber(title, color)
    } else {
        title.to_string()
    };

    // Top line: ╭─ Title ────────── hint ─╮
    let top_inner_space = width.saturating_sub(2);
    let top_line = if let Some(hint) = right_hint {
        let used = 2 + title.chars().count() + 2 + hint.chars().count() + 2;
        let fill = top_inner_space.saturating_sub(used);
        format!(
            "{} {title_styled} {} {} {}",
            border("╭─"),
            border(&"─".repeat(fill)),
            color_dim(hint, color),
            border("─╮")
        )
    } else {
        let used = 2 + title.chars().count() + 1;
        let fill = top_inner_space.saturating_sub(used);
        format!(
            "{} {title_styled} {}",
            border("╭─"),
            border(&format!("{}╮", "─".repeat(fill)))
        )
    };

    let mut out = Vec::with_capacity(height);
    out.push(top_line);
    for i in 0..inner_h {
        let raw = content.get(i).map(String::as_str).unwrap_or("");
        let fitted = fit_visible(raw, inner_w);
        out.push(format!("{} {fitted} {}", border("│"), border("│")));
    }
    out.push(border(&format!(
        "╰{}╯",
        "─".repeat(width.saturating_sub(2))
    )));
    out
}

fn highlight_selected_row(line: &str, width: usize, color: bool) -> String {
    let fitted = fit_visible(line, width.saturating_sub(2));
    if color {
        // Strip resets inside the row isn't needed if we keep it crisp with amber pointer
        format!(
            "\x1b[48;2;45;38;18m{fitted} {}\x1b[0m",
            color_yellow("◀", true)
        )
    } else {
        format!("{fitted} <")
    }
}

fn status_glyph(status: &str, has_approval: bool, color: bool) -> String {
    if has_approval || matches!(status, "waiting" | "blocked") {
        color_amber("!", color)
    } else if matches!(status, "done" | "completed") {
        color_green("✓", color)
    } else if status == "coordinating" {
        color_cyan("●", color)
    } else if status == "paused" {
        color_dim("○", color)
    } else {
        color_green("●", color)
    }
}

fn short_status(status: &str, has_approval: bool) -> &str {
    if has_approval && status != "blocked" {
        "waiting"
    } else if status == "coordinating" {
        "coord"
    } else {
        status
    }
}

fn short_role(role: &str) -> String {
    match role {
        "Sales Development Rep" => "Sales Rep".into(),
        "Social Media Employee" => "Social".into(),
        "Support Buddy" => "Support".into(),
        "Lead Engineer" => "Lead".into(),
        "Backend Engineer" => "Backend".into(),
        "Frontend Engineer" => "Frontend".into(),
        "QA Runner" => "QA".into(),
        "Security Auditor" => "Security".into(),
        "Outreach Rep" => "Outreach".into(),
        "Copywriter" => "Writer".into(),
        other => other.to_string(),
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 1 {
        return "…".to_string();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn wrap_text(s: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in s.split_whitespace() {
        let wlen = word.chars().count();
        if cur.is_empty() {
            cur.push_str(&truncate_str(word, max_width));
        } else if cur.chars().count() + 1 + wlen <= max_width {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = truncate_str(word, max_width);
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn vis_len(s: &str) -> usize {
    let mut len = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for n in chars.by_ref() {
                if n == 'm' {
                    break;
                }
            }
        } else {
            len += 1;
        }
    }
    len
}

fn pad_visible(s: &str, width: usize) -> String {
    let v = vis_len(s);
    if v >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - v))
    }
}

fn fit_visible(s: &str, width: usize) -> String {
    let v = vis_len(s);
    if v <= width {
        return format!("{s}{}", " ".repeat(width - v));
    }
    let mut out = String::new();
    let mut shown = 0usize;
    let mut chars = s.chars().peekable();
    let mut had_ansi = false;
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            had_ansi = true;
            out.push(c);
            out.push(chars.next().unwrap_or('['));
            for n in chars.by_ref() {
                out.push(n);
                if n == 'm' {
                    break;
                }
            }
        } else {
            if shown + 1 >= width {
                out.push('…');
                shown += 1;
                break;
            }
            out.push(c);
            shown += 1;
        }
    }
    if had_ansi {
        out.push_str("\x1b[0m");
    }
    if shown < width {
        out.push_str(&" ".repeat(width - shown));
    }
    out
}

// --- Zero-Dependency Raw TTY Input (Unix `stty`) -----------------------------

struct RawTerminalGuard {
    saved_stty: Option<String>,
}

impl RawTerminalGuard {
    fn enter() -> Result<Self> {
        let saved = StdCommand::new("stty")
            .arg("-g")
            .stdin(std::process::Stdio::inherit())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());

        let _ = StdCommand::new("stty")
            .args(["-echo", "-icanon", "min", "0", "time", "5"])
            .stdin(std::process::Stdio::inherit())
            .status();

        // Enter alternate screen and hide cursor
        print!("\x1b[?1049h\x1b[?25l");
        io::stdout().flush().context("enter alt screen")?;
        Ok(Self { saved_stty: saved })
    }
}

impl Drop for RawTerminalGuard {
    fn drop(&mut self) {
        print!("\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
        if let Some(saved) = self.saved_stty.as_deref() {
            let _ = StdCommand::new("stty")
                .arg(saved)
                .stdin(std::process::Stdio::inherit())
                .status();
        } else {
            let _ = StdCommand::new("stty")
                .arg("sane")
                .stdin(std::process::Stdio::inherit())
                .status();
        }
    }
}

fn terminal_size() -> (usize, usize) {
    if let Ok(out) = StdCommand::new("stty")
        .arg("size")
        .stdin(std::process::Stdio::inherit())
        .output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let mut parts = text.split_whitespace();
        if let (Some(rows), Some(cols)) = (
            parts.next().and_then(|s| s.parse::<usize>().ok()),
            parts.next().and_then(|s| s.parse::<usize>().ok()),
        ) && rows > 0
            && cols > 0
        {
            return (cols, rows);
        }
    }
    let cols = std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    let rows = std::env::var("LINES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    (cols, rows)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DashKey {
    None,
    Up,
    Down,
    Tab,
    Enter,
    Esc,
    Backspace,
    CtrlC,
    Char(char),
}

fn read_key_timeout() -> Result<DashKey> {
    let mut stdin = io::stdin();
    let mut buf = [0u8; 8];
    let n = stdin.read(&mut buf)?;
    if n == 0 {
        return Ok(DashKey::None);
    }
    match buf[0] {
        3 => Ok(DashKey::CtrlC),
        9 => Ok(DashKey::Tab),
        10 | 13 => Ok(DashKey::Enter),
        127 | 8 => Ok(DashKey::Backspace),
        27 => {
            if n >= 3 && buf[1] == b'[' {
                match buf[2] {
                    b'A' => Ok(DashKey::Up),
                    b'B' => Ok(DashKey::Down),
                    _ => Ok(DashKey::Esc),
                }
            } else {
                Ok(DashKey::Esc)
            }
        }
        b if (32..=126).contains(&b) => Ok(DashKey::Char(b as char)),
        _ => Ok(DashKey::None),
    }
}

// --- Unit Tests --------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dash_data() -> DashData {
        DashData {
            org_name: "Northwind Labs".into(),
            user_name: "Maya".into(),
            spent_today_cents: 1840,
            daily_cap_cents: 10000,
            agents: vec![
                DashAgent {
                    id: "ag_pip".into(),
                    name: "Pip".into(),
                    role: "Sales Development Rep".into(),
                    swarm_id: None,
                    swarm_name: None,
                    status: "waiting".into(),
                    status_line: "14 leads ready".into(),
                    schedule: "continuous".into(),
                    model: "qwen4-35b-a3b".into(),
                    branch: None,
                    sandbox_label: None,
                    spent_today_cents: 240,
                    daily_cap_cents: 1500,
                    connectors: vec!["ando".into()],
                },
                DashAgent {
                    id: "ag_bolt".into(),
                    name: "Bolt".into(),
                    role: "Lead Engineer".into(),
                    swarm_id: Some("swm_eng".into()),
                    swarm_name: Some("Engineering Crew".into()),
                    status: "coordinating".into(),
                    status_line: "3 PRs open".into(),
                    schedule: "continuous".into(),
                    model: "qwen4-35b-a3b".into(),
                    branch: Some("main".into()),
                    sandbox_label: Some("sbx-eng-01 · Ubuntu 24.04 · air-gapped".into()),
                    spent_today_cents: 600,
                    daily_cap_cents: 2500,
                    connectors: vec!["ando".into()],
                },
                DashAgent {
                    id: "ag_shield".into(),
                    name: "Shield".into(),
                    role: "Security Auditor".into(),
                    swarm_id: Some("swm_eng".into()),
                    swarm_name: Some("Engineering Crew".into()),
                    status: "blocked".into(),
                    status_line: "idempotency check".into(),
                    schedule: "continuous".into(),
                    model: "qwen4-35b-a3b".into(),
                    branch: Some("feat/stripe-webhooks".into()),
                    sandbox_label: Some("sbx-sec-05 · Ubuntu 24.04 · air-gapped".into()),
                    spent_today_cents: 1000,
                    daily_cap_cents: 2500,
                    connectors: vec!["ando".into()],
                },
            ],
            swarms: vec![DashSwarm {
                id: "swm_eng".into(),
                name: "Engineering Crew".into(),
                kind: "engineering".into(),
                deliverables_done: 3,
                deliverables_total: 5,
            }],
            approvals: vec![DashApproval {
                id: "apr_05".into(),
                agent_id: "ag_shield".into(),
                agent_name: "Shield".into(),
                title: "Enforce 24h idempotency window?".into(),
                summary: "Enforce a strict 24-hour idempotency window on the invoice retry endpoint?".into(),
                preview_text: String::new(),
                diff_snippet: Some(
                    "retry_policy: RetryPolicy::Exponential,\n+ idempotency_ttl: Duration::hours(24),\nmax_attempts: 5,".into(),
                ),
                target_label: "ando · #eng-alerts".into(),
                choices: vec![
                    "Enforce 24-hour window (Recommended)".into(),
                    "Keep unlimited window for v1".into(),
                    "Reply with custom guidance".into(),
                ],
            }],
            connector: Some(DashConnector {
                workspace_label: "Marin Team".into(),
                status: "connected".into(),
                default_conversation: Some("#eng-alerts".into()),
                ask_before_post: true,
                ask_before_dm: true,
            }),
            recent_events: vec![DashEvent {
                time: "15:11".into(),
                author: "shield".into(),
                body: "Flagged missing idempotency check in billing/webhooks.rs".into(),
                agent_id: Some("ag_shield".into()),
            }],
        }
    }

    #[test]
    fn cap_and_connector_validation_rules() {
        assert_eq!(parse_daily_cap_cents("15/day").unwrap(), 1500);
        assert_eq!(parse_daily_cap_cents("$25.50/day").unwrap(), 2550);
        assert_eq!(parse_daily_cap_cents("10").unwrap(), 1000);
        assert!(parse_daily_cap_cents("not-a-number").is_err());

        assert!(parse_connect_providers(&["ando".into()]).unwrap());
        assert!(parse_connect_providers(&["slack".into()]).is_err());
        assert!(parse_connect_providers(&["ando,notion".into()]).is_err());

        assert_eq!(parse_ask_before(None).unwrap(), (true, true));
        assert_eq!(parse_ask_before(Some("none")).unwrap(), (false, false));
        assert_eq!(parse_ask_before(Some("post")).unwrap(), (true, false));
        assert_eq!(parse_ask_before(Some("dm,post")).unwrap(), (true, true));
        assert!(parse_ask_before(Some("delete")).is_err());
    }

    #[test]
    fn dash_tui_snapshot_renders_org_tree_and_decision_inspector() {
        let state = DashState::new(sample_dash_data(), false);
        let frame = render_dash_frame(&state, 118, 30, false);

        assert!(frame.contains("//. marin agent dash"));
        assert!(frame.contains("Northwind Labs"));
        assert!(frame.contains("Org Tree [Simple]"));
        assert!(frame.contains("Individual agents"));
        assert!(frame.contains("Engineering Crew"));
        assert!(frame.contains("Decision needed · #apr_05"));
        assert!(frame.contains("Enforce 24-hour window (Recommended)"));
        assert!(frame.contains("Sandbox & Connectors"));
        assert!(frame.contains("sbx-sec-05"));
        assert!(frame.contains("Ando · Marin Team"));
        assert!(frame.contains("Steer agent"));
        assert!(frame.contains("[↑↓] Select"));
        assert!(frame.contains("[Tab] Table"));
    }

    #[test]
    fn dash_tui_table_toggle_renders_table_view() {
        let mut state = DashState::new(sample_dash_data(), true);
        let frame = render_dash_frame(&state, 118, 30, false);
        assert!(frame.contains("Agents Table"));
        assert!(frame.contains("AGENT"));
        assert!(frame.contains("[Tab] Org Tree"));

        state.move_selection(1);
        assert!(state.selected_agent().is_some());
    }

    #[test]
    fn autonomous_v2_subcommands_parse_and_helpers_format() {
        use clap::Parser;

        #[derive(Parser)]
        struct TestCli {
            #[command(subcommand)]
            cmd: TestRoot,
        }

        #[derive(Subcommand)]
        enum TestRoot {
            Agent {
                #[command(subcommand)]
                cmd: AgentCmd,
            },
            Connector {
                #[command(subcommand)]
                cmd: ConnectorCmd,
            },
        }

        let parsed = TestCli::try_parse_from(["marin", "agent", "tasks", "pip"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Tasks {
                    ref agent,
                    add: None,
                    done: None
                }
            } if agent == "pip"
        ));

        let parsed = TestCli::try_parse_from([
            "marin",
            "agent",
            "tasks",
            "pip",
            "--add",
            "Follow up with Acme",
        ])
        .unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Tasks {
                    ref agent,
                    add: Some(ref title),
                    done: None
                }
            } if agent == "pip" && title == "Follow up with Acme"
        ));

        let parsed =
            TestCli::try_parse_from(["marin", "agent", "tasks", "pip", "--done", "#tsk_1"])
                .unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Tasks {
                    ref agent,
                    add: None,
                    done: Some(ref tid)
                }
            } if agent == "pip" && tid == "#tsk_1"
        ));

        let parsed = TestCli::try_parse_from(["marin", "agent", "memory", "pip"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Memory {
                    ref agent,
                    remember: None,
                    forget: None
                }
            } if agent == "pip"
        ));

        let parsed = TestCli::try_parse_from([
            "marin",
            "agent",
            "memory",
            "pip",
            "--remember",
            "Prefer concise bullets",
        ])
        .unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Memory {
                    ref agent,
                    remember: Some(ref note),
                    forget: None
                }
            } if agent == "pip" && note == "Prefer concise bullets"
        ));

        let parsed =
            TestCli::try_parse_from(["marin", "agent", "memory", "pip", "--forget", "mem_42"])
                .unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Memory {
                    ref agent,
                    remember: None,
                    forget: Some(ref mid)
                }
            } if agent == "pip" && mid == "mem_42"
        ));

        let parsed = TestCli::try_parse_from(["marin", "agent", "runs", "bolt"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Runs { ref agent }
            } if agent == "bolt"
        ));

        let parsed = TestCli::try_parse_from(["marin", "agent", "sandbox", "bolt"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Agent {
                cmd: AgentCmd::Sandbox { ref agent }
            } if agent == "bolt"
        ));

        let parsed = TestCli::try_parse_from(["marin", "connector", "inbound"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Connector {
                cmd: ConnectorCmd::Inbound { rotate: false }
            }
        ));

        let parsed =
            TestCli::try_parse_from(["marin", "connector", "inbound", "--rotate"]).unwrap();
        assert!(matches!(
            parsed.cmd,
            TestRoot::Connector {
                cmd: ConnectorCmd::Inbound { rotate: true }
            }
        ));

        assert_eq!(clean_resource_id(" #tsk_01 "), "tsk_01");
        assert_eq!(format_run_status("suspended_for_approval"), "suspended");
        assert_eq!(format_run_status("completed"), "completed");
        assert_eq!(format_run_turns(3, 6), "3/6");
        assert_eq!(format_run_turns(2, 0), "2");
        assert_eq!(
            format_run_summary(&json!({
                "summary": "Posted daily standup",
                "pending_tool_name": "ando_post_message"
            })),
            "Posted daily standup"
        );
        assert_eq!(
            format_run_summary(&json!({
                "summary": null,
                "pending_tool_name": "ando_post_message",
                "pending_approval_id": "apr_9"
            })),
            "waiting for approval #apr_9 (ando_post_message)"
        );
        assert_eq!(
            format_run_summary(&json!({
                "summary": "",
                "error": "upstream timeout"
            })),
            "error: upstream timeout"
        );
    }
}
