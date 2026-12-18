//! Account, fleet snapshot, API keys, organization, and billing commands:
//! `marin status`, `marin whoami`, `marin key ...`, `marin org ...`, `marin billing ...`.

use crate::auth::Config;
use crate::client::MarinClient;
use crate::output::{CliFailure, Output};
use anyhow::Result;
use clap::Subcommand;
use reqwest::Method;
use serde_json::{Value, json};

#[derive(Subcommand, Debug, Clone)]
pub enum KeyCmd {
    /// List organization API keys (secrets are never shown)
    #[command(alias = "list")]
    Ls,
    /// Create a new API key (prints secret once)
    Create {
        /// Key label
        name: String,
        /// Expiry in days from today (1-3650)
        #[arg(long)]
        expires_in_days: Option<u32>,
        /// Expiry date (YYYY-MM-DD)
        #[arg(long)]
        expires_on: Option<String>,
    },
    /// Rotate an API key's secret (old secret stops working immediately)
    Rotate { id: String },
    /// Revoke an API key permanently
    #[command(alias = "rm")]
    Revoke { id: String },
    /// Set per-key model allowlist and rate caps (owners only)
    Limits {
        id: String,
        /// Allowed model IDs (repeatable; empty allows all models)
        #[arg(long = "model")]
        models: Vec<String>,
        /// Requests per minute cap
        #[arg(long)]
        rpm: Option<u64>,
        /// Tokens per day cap
        #[arg(long)]
        daily_tokens: Option<u64>,
        /// Images per day cap
        #[arg(long)]
        daily_images: Option<u64>,
        /// Video seconds per day cap
        #[arg(long)]
        daily_video_seconds: Option<u64>,
    },
    /// Show organization model policy and active key limits
    Policy,
}

#[derive(Subcommand, Debug, Clone)]
pub enum OrgCmd {
    /// List organizations you belong to
    #[command(alias = "list")]
    Ls,
    /// Switch active CLI organization (uses saved session or guides sign-in)
    Use { org: String },
    /// Show or set the organization's model namespace
    Namespace {
        /// New namespace to claim or rename to
        name: Option<String>,
    },
    /// List organization members and pending invitations
    Members,
    /// Show recent organization audit activity
    Activity {
        #[arg(long, default_value_t = 30)]
        limit: u32,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub enum BillingCmd {
    /// Show prepaid credit balance and live spend standing
    Balance,
    /// Show daily API token and GPU-hour usage
    Usage {
        /// Number of recent UTC days (1-92)
        #[arg(long, default_value_t = 14)]
        days: i64,
        /// Start date (YYYY-MM-DD)
        #[arg(long)]
        from: Option<String>,
        /// End date (YYYY-MM-DD)
        #[arg(long)]
        to: Option<String>,
    },
    /// List monthly invoices
    Invoices,
    /// Show current catalog token prices and GPU hourly rates
    Pricing,
}

pub async fn run_status(client: &MarinClient, out: &Output) -> Result<()> {
    let v = client.dashboard(Method::GET, "/api/v1/status", None).await?;
    if out.emit_json(&v)? {
        return Ok(());
    }
    let email = v["email"].as_str().unwrap_or("?");
    let org_name = v["organization"]["name"].as_str().unwrap_or("?");
    let ns = v["organization"]["namespace"].as_str().unwrap_or("unset");
    let role = v["role"].as_str().unwrap_or("?");
    let credits = v["credits"]["available"]
        .as_str()
        .or_else(|| v["credits"]["total"].as_str())
        .unwrap_or("$0.00");
    let fleet = &v["fleet"];

    out.heading(&format!("{org_name}  ({email} · {role})"));
    println!("  namespace   {ns}");
    println!(
        "  credits     {} ({})",
        out.accent(credits),
        v["access"].as_str().unwrap_or("?")
    );
    println!(
        "  fleet       {} live models · {} active training · {} sandboxes · {} GPUs rented",
        fleet["private_models_live"].as_u64().unwrap_or(0),
        fleet["training_jobs_active"].as_u64().unwrap_or(0),
        fleet["sandboxes_active"].as_u64().unwrap_or(0),
        fleet["gpus_rented"].as_u64().unwrap_or(0),
    );
    if let Some(features) = v["features"].as_array() {
        let list: Vec<&str> = features.iter().filter_map(Value::as_str).collect();
        println!("  features    {}", list.join(", "));
    }
    Ok(())
}

pub async fn run_whoami(client: &MarinClient, out: &Output) -> Result<()> {
    if client.has_oauth() {
        let v = client.dashboard(Method::GET, "/api/v1/status", None).await?;
        if out.emit_json(&v)? {
            return Ok(());
        }
        let email = v["email"].as_str().unwrap_or("?");
        let org = v["organization"]["name"].as_str().unwrap_or("?");
        let role = v["role"].as_str().unwrap_or("?");
        if out.emit_quiet(email) {
            return Ok(());
        }
        println!("{email}  ({org} · {role})");
        return Ok(());
    }
    if client.has_api_key() {
        let payload = json!({
            "mode": "api_key",
            "api_url": client.api_url,
        });
        if out.emit_json(&payload)? {
            return Ok(());
        }
        println!("Authenticated via API key against {}", client.api_url);
        return Ok(());
    }
    Err(CliFailure::auth("Not signed in. Run `marin login` or set MARIN_API_KEY.").into())
}

pub async fn run_key(cmd: KeyCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        KeyCmd::Ls => {
            let v = client.dashboard(Method::GET, "/api/v1/keys", None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["keys"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|k| {
                    let state = if k["active"].as_bool().unwrap_or(false) {
                        out.state_badge("active")
                    } else {
                        out.state_badge("revoked")
                    };
                    vec![
                        k["id"].as_str().unwrap_or("?").to_string(),
                        k["name"].as_str().unwrap_or("?").to_string(),
                        state,
                        k["expires_at"].as_str().unwrap_or("never").to_string(),
                        k["last_used_at"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No API keys yet. Run `marin key create <name>` to make one.");
            } else {
                out.table(&["ID", "NAME", "STATE", "EXPIRES", "LAST USED"], &rows);
            }
        }
        KeyCmd::Create {
            name,
            expires_in_days,
            expires_on,
        } => {
            let body = json!({
                "name": name,
                "expires_in_days": expires_in_days,
                "expires_on": expires_on,
            });
            let v = client
                .dashboard(Method::POST, "/api/v1/keys", Some(body))
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let secret = v["secret"].as_str().unwrap_or("");
            if out.emit_quiet(secret) {
                return Ok(());
            }
            out.ok(&format!(
                "Created key {} ({})",
                v["name"].as_str().unwrap_or("?"),
                v["id"].as_str().unwrap_or("?")
            ));
            println!("  secret   {}", out.accent(secret));
            println!("  base     {}", v["api_base"].as_str().unwrap_or(""));
            eprintln!("Save this secret now — Marin cannot show this value again.");
        }
        KeyCmd::Rotate { id } => {
            let v = client
                .dashboard(Method::POST, &format!("/api/v1/keys/{id}/rotate"), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let secret = v["secret"].as_str().unwrap_or("");
            if out.emit_quiet(secret) {
                return Ok(());
            }
            out.ok(&format!("Rotated key {id}. Previous secret stopped working."));
            println!("  secret   {}", out.accent(secret));
        }
        KeyCmd::Revoke { id } => {
            let v = client
                .dashboard(Method::DELETE, &format!("/api/v1/keys/{id}"), None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Revoked key {id}."));
        }
        KeyCmd::Limits {
            id,
            models,
            rpm,
            daily_tokens,
            daily_images,
            daily_video_seconds,
        } => {
            let body = json!({
                "models": models,
                "requests_per_minute": rpm,
                "tokens_per_day": daily_tokens,
                "images_per_day": daily_images,
                "video_seconds_per_day": daily_video_seconds,
            });
            let v = client
                .dashboard(
                    Method::PUT,
                    &format!("/api/v1/keys/{id}/limits"),
                    Some(body),
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.ok(&format!("Updated limits for key {id}."));
        }
        KeyCmd::Policy => {
            let v = client.dashboard(Method::GET, "/api/v1/policy", None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading("Organization API Policy");
            println!(
                "  blocked           {}",
                v["blocked"].as_bool().unwrap_or(false)
            );
            println!(
                "  own_models_only   {}",
                v["own_models_only"].as_bool().unwrap_or(false)
            );
            if let Some(spend) = v.get("spend").filter(|s| !s.is_null()) {
                println!(
                    "  spend             {} available / {} limit ({} spent)",
                    spend["available"].as_str().unwrap_or("-"),
                    spend["limit"].as_str().unwrap_or("-"),
                    spend["spent"].as_str().unwrap_or("-"),
                );
            }
        }
    }
    Ok(())
}

pub async fn run_org(cmd: OrgCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        OrgCmd::Ls => {
            let v = client.dashboard(Method::GET, "/api/v1/orgs", None).await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["organizations"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|o| {
                    let active = if o["active"].as_bool().unwrap_or(false) {
                        out.accent("*")
                    } else {
                        String::new()
                    };
                    vec![
                        active,
                        o["name"].as_str().unwrap_or("?").to_string(),
                        o["kind"].as_str().unwrap_or("?").to_string(),
                        o["role"].as_str().unwrap_or("?").to_string(),
                        o["id"].as_str().unwrap_or("?").to_string(),
                    ]
                })
                .collect();
            out.table(&["", "ORGANIZATION", "KIND", "ROLE", "ID"], &rows);
        }
        OrgCmd::Use { org } => {
            let mut cfg = Config::load()?;
            let matched = cfg
                .sessions
                .iter()
                .find(|(k, v)| {
                    k.eq_ignore_ascii_case(&org)
                        || v.org_name
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case(&org))
                        || v.org_id.as_deref() == Some(org.as_str())
                })
                .map(|(k, v)| (k.clone(), v.clone()));
            let Some((key, session)) = matched else {
                return Err(CliFailure::not_found(format!(
                    "No saved session for organization '{org}'. Run `marin login` and pick '{org}' on the approval screen."
                ))
                .into());
            };
            cfg.active_org = Some(key.clone());
            cfg.oauth = Some(session);
            cfg.save()?;
            if !out.emit_json(&json!({ "active_org": key }))? {
                out.ok(&format!("Switched active organization to {key}."));
            }
        }
        OrgCmd::Namespace { name } => {
            let v = if let Some(ns) = name {
                client
                    .dashboard(
                        Method::PUT,
                        "/api/v1/org/namespace",
                        Some(json!({ "namespace": ns })),
                    )
                    .await?
            } else {
                client
                    .dashboard(Method::GET, "/api/v1/org/namespace", None)
                    .await?
            };
            if out.emit_json(&v)? {
                return Ok(());
            }
            let ns = v["namespace"].as_str().unwrap_or("(not set)");
            if out.emit_quiet(ns) {
                return Ok(());
            }
            println!("{ns}");
        }
        OrgCmd::Members => {
            let v = client
                .dashboard(Method::GET, "/api/v1/org/members", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["members"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    vec![
                        m["email"].as_str().unwrap_or("?").to_string(),
                        m["role"].as_str().unwrap_or("?").to_string(),
                        m["since"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            out.table(&["EMAIL", "ROLE", "SINCE"], &rows);
        }
        OrgCmd::Activity { limit } => {
            let v = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/org/activity?limit={limit}"),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["events"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|e| {
                    vec![
                        e["at"].as_str().unwrap_or("-").to_string(),
                        e["actor"].as_str().unwrap_or("-").to_string(),
                        e["action"].as_str().unwrap_or("-").to_string(),
                        e["object"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            out.table(&["AT", "ACTOR", "ACTION", "OBJECT"], &rows);
        }
    }
    Ok(())
}

pub async fn run_billing(cmd: BillingCmd, client: &MarinClient, out: &Output) -> Result<()> {
    match cmd {
        BillingCmd::Balance => {
            let v = client
                .dashboard(Method::GET, "/api/v1/billing/balance", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let total = v["credit_total"].as_str().unwrap_or("$0.00");
            if out.emit_quiet(total) {
                return Ok(());
            }
            out.heading("Billing & Credits");
            println!("  access      {}", v["access"].as_str().unwrap_or("?"));
            println!("  credits     {}", out.accent(total));
            if let Some(s) = v.get("spend").filter(|x| !x.is_null()) {
                println!("  available   {}", s["available"].as_str().unwrap_or("-"));
                println!("  spent       {}", s["spent"].as_str().unwrap_or("-"));
                println!("  set aside   {}", s["set_aside"].as_str().unwrap_or("-"));
            }
        }
        BillingCmd::Usage { days, from, to } => {
            let mut qs = Vec::new();
            if let Some(f) = from {
                qs.push(format!("from={f}"));
            }
            if let Some(t) = to {
                qs.push(format!("to={t}"));
            }
            if qs.is_empty() {
                qs.push(format!("days={days}"));
            }
            let v = client
                .dashboard(
                    Method::GET,
                    &format!("/api/v1/billing/usage?{}", qs.join("&")),
                    None,
                )
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading(&format!(
                "Usage ({} to {})",
                v["from"].as_str().unwrap_or("?"),
                v["to"].as_str().unwrap_or("?")
            ));
            let rows: Vec<Vec<String>> = v["totals_by_model"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    vec![
                        m["model"].as_str().unwrap_or("?").to_string(),
                        m["requests"].as_u64().unwrap_or(0).to_string(),
                        m["input_tokens"].as_u64().unwrap_or(0).to_string(),
                        m["output_tokens"].as_u64().unwrap_or(0).to_string(),
                        m["cached_tokens"].as_u64().unwrap_or(0).to_string(),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No API token usage in this window.");
            } else {
                out.table(&["MODEL", "REQUESTS", "INPUT", "OUTPUT", "CACHED"], &rows);
            }
        }
        BillingCmd::Invoices => {
            let v = client
                .dashboard(Method::GET, "/api/v1/billing/invoices", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            let rows: Vec<Vec<String>> = v["invoices"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|i| {
                    vec![
                        i["month"].as_str().unwrap_or("?").to_string(),
                        i["status"].as_str().unwrap_or("?").to_string(),
                        i["total"].as_str().unwrap_or("?").to_string(),
                        i["credit_used"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            if rows.is_empty() {
                println!("No invoices yet.");
            } else {
                out.table(&["MONTH", "STATUS", "TOTAL", "CREDIT USED"], &rows);
            }
        }
        BillingCmd::Pricing => {
            let v = client
                .dashboard(Method::GET, "/api/v1/billing/pricing", None)
                .await?;
            if out.emit_json(&v)? {
                return Ok(());
            }
            out.heading("Model Pricing (per 1M tokens)");
            let mrows: Vec<Vec<String>> = v["models"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    vec![
                        m["model"].as_str().unwrap_or("?").to_string(),
                        m["summary"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            out.table(&["MODEL", "PRICE"], &mrows);
            let grows: Vec<Vec<String>> = v["gpus"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|g| {
                    vec![
                        g["gpu_kind"].as_str().unwrap_or("?").to_string(),
                        g["rate"].as_str().unwrap_or("-").to_string(),
                    ]
                })
                .collect();
            if !grows.is_empty() {
                println!();
                out.heading("Dedicated GPU Rates");
                out.table(&["GPU", "METERED RATE"], &grows);
            }
        }
    }
    Ok(())
}
