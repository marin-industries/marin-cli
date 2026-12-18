//! Configuration, browser OAuth 2.1 + PKCE login (against Marin dashboard), refresh
//! token rotation, and API key storage in `~/.config/marin/config.json`.

use crate::output::{CliFailure, Output};
use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, Duration, Utc};
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

pub const DEFAULT_API_URL: &str = "https://fabric.marin.io";
pub const DEFAULT_DASHBOARD_URL: &str = "https://dashboard.marin.io";
const CLI_SCOPES: &str = "read keys policy models training sandboxes gpus";

/// Stored OAuth session for one Marin organization.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OAuthSession {
    pub dashboard_url: String,
    pub client_id: String,
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub org_id: Option<String>,
    #[serde(default)]
    pub org_name: Option<String>,
}

/// Top-level `~/.config/marin/config.json` file.
/// Backwards compatible with legacy `{ "api_key": "..." }` files.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_url: Option<String>,
    #[serde(default)]
    pub dashboard_url: Option<String>,
    #[serde(default)]
    pub active_org: Option<String>,
    #[serde(default)]
    pub oauth: Option<OAuthSession>,
    /// Named org sessions keyed by org slug/name for `marin org use <org>`.
    #[serde(default)]
    pub sessions: BTreeMap<String, OAuthSession>,
}

impl Config {
    pub fn path() -> Result<PathBuf> {
        if let Ok(p) = std::env::var("MARIN_CONFIG")
            && !p.trim().is_empty()
        {
            return Ok(PathBuf::from(p));
        }
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home).join(".config/marin/config.json"))
    }

    pub fn load() -> Result<Self> {
        let path = Self::path()?;
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Ok(Self::default());
        };
        let cfg: Config = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::path()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, raw.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(path)
    }

    /// Resolve the active OAuth session (optionally overridden by `--org <name>`).
    pub fn active_session(&self, org_override: Option<&str>) -> Option<&OAuthSession> {
        if let Some(target) = org_override {
            if let Some(s) = self.sessions.get(target) {
                return Some(s);
            }
            if let Some((_, s)) = self.sessions.iter().find(|(k, v)| {
                k.eq_ignore_ascii_case(target)
                    || v.org_name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case(target))
                    || v.org_id.as_deref() == Some(target)
            }) {
                return Some(s);
            }
        }
        if let Some(active) = self.active_org.as_deref()
            && let Some(s) = self.sessions.get(active)
        {
            return Some(s);
        }
        self.oauth.as_ref()
    }

    pub fn store_session(&mut self, session: OAuthSession) {
        let key = session
            .org_name
            .clone()
            .or_else(|| session.org_id.clone())
            .unwrap_or_else(|| "default".into());
        self.active_org = Some(key.clone());
        self.oauth = Some(session.clone());
        self.sessions.insert(key, session);
    }
}

fn random_base64url(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    rand::thread_rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(&buf)
}

fn pkce_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

fn try_open_browser(url: &str) -> bool {
    #[cfg(target_os = "macos")]
    let cmd = ("open", vec![url]);
    #[cfg(target_os = "windows")]
    let cmd = ("cmd", vec!["/C", "start", "", url]);
    #[cfg(all(unix, not(target_os = "macos")))]
    let cmd = ("xdg-open", vec![url]);

    std::process::Command::new(cmd.0)
        .args(&cmd.1)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .is_ok()
}

/// Interactive browser OAuth 2.1 + PKCE login against Marin, or direct `--api-key` login.
pub async fn run_login(
    dashboard_url: Option<String>,
    api_url: Option<String>,
    api_key: Option<String>,
    no_browser: bool,
    out: &Output,
) -> Result<()> {
    let mut cfg = Config::load()?;
    if let Some(url) = api_url {
        cfg.api_url = Some(url.trim_end_matches('/').to_string());
    }
    if let Some(key) = api_key {
        let trimmed = key.trim().to_string();
        if trimmed.is_empty() {
            return Err(CliFailure::validation("API key cannot be empty.").into());
        }
        cfg.api_key = Some(trimmed);
        let path = cfg.save()?;
        if !out.emit_json(&json!({ "mode": "api_key", "config": path.display().to_string() }))? {
            out.ok(&format!("Saved API key to {}", path.display()));
        }
        return Ok(());
    }

    let base = dashboard_url
        .or_else(|| std::env::var("MARIN_DASHBOARD_URL").ok())
        .or_else(|| cfg.dashboard_url.clone())
        .unwrap_or_else(|| DEFAULT_DASHBOARD_URL.to_string())
        .trim_end_matches('/')
        .to_string();

    let http = Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .build()?;

    // 1. Bind an ephemeral loopback callback port (RFC 8252).
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind local OAuth callback port")?;
    let port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");

    // 2. Discover OAuth metadata (falling back to standard paths).
    let meta: Value = match http
        .get(format!("{base}/.well-known/oauth-authorization-server"))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or(Value::Null),
        _ => Value::Null,
    };

    let auth_endpoint = meta["authorization_endpoint"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{base}/oauth/authorize"));
    let token_endpoint = meta["token_endpoint"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{base}/oauth/token"));
    let register_endpoint = meta["registration_endpoint"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{base}/oauth/register"));

    // 3. Dynamic client registration (RFC 7591).
    let reg_res = http
        .post(&register_endpoint)
        .json(&json!({
            "client_name": "Marin CLI",
            "redirect_uris": [&redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }))
        .send()
        .await
        .with_context(|| format!("register CLI client at {register_endpoint}"))?;
    if !reg_res.status().is_success() {
        let status = reg_res.status().as_u16();
        let body = reg_res.text().await.unwrap_or_default();
        return Err(CliFailure::from_http(
            status,
            format!("OAuth client registration failed (HTTP {status}): {body}"),
        )
        .into());
    }
    let reg: Value = reg_res.json().await?;
    let client_id = reg["client_id"]
        .as_str()
        .context("OAuth registration returned no client_id")?
        .to_string();

    // 4. Open browser with PKCE S256 challenge.
    let verifier = random_base64url(32);
    let challenge = pkce_challenge(&verifier);
    let state_nonce = random_base64url(24);
    let mut authorize_url = url::Url::parse(&auth_endpoint)?;
    authorize_url
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", &client_id)
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("scope", CLI_SCOPES)
        .append_pair("state", &state_nonce)
        .append_pair("code_challenge", &challenge)
        .append_pair("code_challenge_method", "S256");

    let url_str = authorize_url.to_string();
    if no_browser || !try_open_browser(&url_str) {
        eprintln!("Open this URL in your browser to sign in to Marin:\n\n  {url_str}\n");
    } else {
        eprintln!("Opened Marin sign-in in your browser. Waiting for approval...");
        eprintln!("If the browser did not open, visit:\n  {url_str}");
    }

    // 5. Wait for loopback callback (up to 5 minutes).
    let (code, returned_state) = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        accept_callback(listener),
    )
    .await
    .map_err(|_| CliFailure::auth("Timed out waiting for browser sign-in."))??;

    if returned_state != state_nonce {
        return Err(CliFailure::auth("OAuth state mismatch; please try `marin login` again.").into());
    }

    // 6. Exchange authorization code for access + refresh token.
    let tok_res = http
        .post(&token_endpoint)
        .form(&[
            ("grant_type", "authorization_code"),
            ("code", code.as_str()),
            ("redirect_uri", redirect_uri.as_str()),
            ("client_id", client_id.as_str()),
            ("code_verifier", verifier.as_str()),
        ])
        .send()
        .await
        .context("exchange OAuth authorization code")?;
    if !tok_res.status().is_success() {
        let status = tok_res.status().as_u16();
        let body = tok_res.text().await.unwrap_or_default();
        return Err(CliFailure::from_http(
            status,
            format!("Token exchange failed (HTTP {status}): {body}"),
        )
        .into());
    }
    let tok: Value = tok_res.json().await?;
    let access_token = tok["access_token"]
        .as_str()
        .context("missing access_token")?
        .to_string();
    let refresh_token = tok["refresh_token"].as_str().map(str::to_string);
    let expires_in = tok["expires_in"].as_i64().unwrap_or(3600);
    let expires_at = Some(Utc::now() + Duration::seconds(expires_in));

    // 7. Fetch account identity to label the session cleanly.
    let status_val: Value = match http
        .get(format!("{base}/api/v1/status"))
        .bearer_auth(&access_token)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or(Value::Null),
        _ => Value::Null,
    };

    let email = status_val["email"].as_str().map(str::to_string);
    let org_id = status_val["organization"]["id"].as_str().map(str::to_string);
    let org_name = status_val["organization"]["name"]
        .as_str()
        .map(str::to_string);

    let session = OAuthSession {
        dashboard_url: base.clone(),
        client_id,
        access_token,
        refresh_token,
        expires_at,
        email: email.clone(),
        org_id: org_id.clone(),
        org_name: org_name.clone(),
    };
    cfg.dashboard_url = Some(base);
    cfg.store_session(session);
    cfg.save()?;

    let payload = json!({
        "authenticated": true,
        "email": email,
        "organization": org_name,
        "org_id": org_id,
    });
    if !out.emit_json(&payload)? {
        let who = email.as_deref().unwrap_or("signed in");
        let org = org_name.as_deref().unwrap_or("default organization");
        out.ok(&format!("Signed in as {who} ({org})"));
    }
    Ok(())
}

/// Rotate an expired or expiring OAuth access token using the stored refresh token.
pub async fn refresh_session(http: &Client, session: &OAuthSession) -> Result<OAuthSession> {
    let refresh_token = session.refresh_token.as_deref().ok_or_else(|| {
        CliFailure::auth("Session expired and has no refresh token. Run `marin login` again.")
    })?;
    let endpoint = format!(
        "{}/oauth/token",
        session.dashboard_url.trim_end_matches('/')
    );
    let res = http
        .post(&endpoint)
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", session.client_id.as_str()),
        ])
        .send()
        .await
        .context("refresh Marin OAuth token")?;
    if !res.status().is_success() {
        return Err(CliFailure::auth(
            "Your Marin CLI session expired or was revoked. Run `marin login` to sign in again.",
        )
        .into());
    }
    let tok: Value = res.json().await?;
    let mut updated = session.clone();
    updated.access_token = tok["access_token"]
        .as_str()
        .context("refresh returned no access_token")?
        .to_string();
    if let Some(rt) = tok["refresh_token"].as_str() {
        updated.refresh_token = Some(rt.to_string());
    }
    let expires_in = tok["expires_in"].as_i64().unwrap_or(3600);
    updated.expires_at = Some(Utc::now() + Duration::seconds(expires_in));
    Ok(updated)
}

async fn accept_callback(listener: TcpListener) -> Result<(String, String)> {
    loop {
        let (mut stream, _) = listener.accept().await?;
        let mut buf = vec![0u8; 4096];
        let n = stream.read(&mut buf).await?;
        let req_str = String::from_utf8_lossy(&buf[..n]);
        let first_line = req_str.lines().next().unwrap_or_default();
        let target = first_line.split_whitespace().nth(1).unwrap_or("/");
        if !target.starts_with("/callback") {
            let _ = stream
                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                .await;
            continue;
        }
        let parsed = url::Url::parse(&format!("http://127.0.0.1{target}"))?;
        let mut code = None;
        let mut state = None;
        let mut error = None;
        for (k, v) in parsed.query_pairs() {
            match k.as_ref() {
                "code" => code = Some(v.into_owned()),
                "state" => state = Some(v.into_owned()),
                "error" => error = Some(v.into_owned()),
                _ => {}
            }
        }
        let html = if error.is_some() {
            "<!doctype html><html><body style='background:#121110;color:#f5f3f0;font-family:system-ui;padding:48px'><h2>Marin CLI sign-in cancelled</h2><p>You can close this tab and return to your terminal.</p></body></html>"
        } else {
            "<!doctype html><html><body style='background:#121110;color:#f5f3f0;font-family:system-ui;padding:48px'><h2 style='color:#fbe708'>Signed in to Marin CLI</h2><p>You can close this tab and return to your terminal.</p></body></html>"
        };
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
            html.len()
        );
        let _ = stream.write_all(resp.as_bytes()).await;
        let _ = stream.shutdown().await;
        if let Some(err) = error {
            return Err(CliFailure::auth(format!("Sign-in declined: {err}")).into());
        }
        let code = code.context("callback missing authorization code")?;
        let state = state.unwrap_or_default();
        return Ok((code, state));
    }
}

pub async fn run_logout(all: bool, out: &Output) -> Result<()> {
    let mut cfg = Config::load()?;
    let http = Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;

    let to_revoke: Vec<OAuthSession> = if all {
        let mut v: Vec<OAuthSession> = cfg.sessions.values().cloned().collect();
        if let Some(o) = cfg.oauth.take() {
            v.push(o);
        }
        cfg.sessions.clear();
        cfg.active_org = None;
        cfg.api_key = None;
        v
    } else {
        let mut v = Vec::new();
        if let Some(active) = cfg.active_org.take()
            && let Some(s) = cfg.sessions.remove(&active)
        {
            v.push(s);
        }
        if let Some(o) = cfg.oauth.take() {
            v.push(o);
        }
        cfg.api_key = None;
        v
    };

    for s in to_revoke {
        let endpoint = format!("{}/oauth/revoke", s.dashboard_url.trim_end_matches('/'));
        if let Some(rt) = s.refresh_token.as_deref() {
            let _ = http
                .post(&endpoint)
                .form(&[("token", rt), ("client_id", s.client_id.as_str())])
                .send()
                .await;
        }
    }
    cfg.save()?;
    if !out.emit_json(&json!({ "logged_out": true }))? {
        out.ok("Signed out and cleared local Marin credentials.");
    }
    Ok(())
}

pub fn open_url_in_browser(url: &str) -> Result<()> {
    if !try_open_browser(url) {
        bail!("Could not launch a browser automatically. Open:\n  {url}");
    }
    Ok(())
}
