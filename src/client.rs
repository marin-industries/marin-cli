//! Unified HTTP client routing between:
//! - Marin dashboard API (`/api/v1/*`) using OAuth 2.1 bearer tokens (with automatic refresh rotation)
//! - Marin public API (`/v1/*`) using `MARIN_API_KEY` (for headless CI, inference, training, and sandboxes)

use crate::auth::{self, Config, DEFAULT_API_URL, DEFAULT_DASHBOARD_URL, OAuthSession};
use crate::output::CliFailure;
use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use reqwest::{Client, Method};
use serde_json::{Value, json};
use std::sync::Mutex;

pub struct MarinClient {
    pub http: Client,
    pub api_url: String,
    pub dashboard_url: String,
    api_key: Option<String>,
    org_override: Option<String>,
    session: Mutex<Option<OAuthSession>>,
}

impl MarinClient {
    pub fn from_env(
        api_url: Option<String>,
        dashboard_url: Option<String>,
        api_key: Option<String>,
        org: Option<String>,
    ) -> Result<Self> {
        let cfg = Config::load().unwrap_or_default();
        let api_url = api_url
            .or_else(|| std::env::var("MARIN_API_URL").ok())
            .or(cfg.api_url.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_API_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let session = cfg.active_session(org.as_deref()).cloned();
        let dashboard_url = dashboard_url
            .or_else(|| std::env::var("MARIN_DASHBOARD_URL").ok())
            .or_else(|| session.as_ref().map(|s| s.dashboard_url.clone()))
            .or(cfg.dashboard_url.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_DASHBOARD_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let api_key = api_key
            .or_else(|| std::env::var("MARIN_API_KEY").ok())
            .or(cfg.api_key)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let http = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .build()?;

        Ok(Self {
            http,
            api_url,
            dashboard_url,
            api_key,
            org_override: org,
            session: Mutex::new(session),
        })
    }

    pub fn has_oauth(&self) -> bool {
        self.session.lock().ok().and_then(|g| g.clone()).is_some()
    }

    pub fn has_api_key(&self) -> bool {
        self.api_key.is_some()
    }

    pub fn api_key(&self) -> Result<&str> {
        self.api_key.as_deref().ok_or_else(|| {
            CliFailure::auth(
                "Missing Marin API key. Set MARIN_API_KEY, pass --api-key, or run `marin login --api-key <key>`.",
            )
            .into()
        })
    }

    async fn valid_oauth_token(&self) -> Result<String> {
        let current = self
            .session
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| {
                let msg = if let Some(org) = self.org_override.as_deref() {
                    format!(
                        "No saved Marin session for organization '{org}'. Run `marin login` and choose that organization."
                    )
                } else {
                    "This command requires a Marin account session. Run `marin login` to sign in."
                        .into()
                };
                CliFailure::auth(msg)
            })?;

        let expiring = current
            .expires_at
            .is_some_and(|exp| exp <= Utc::now() + Duration::seconds(60));
        if expiring && current.refresh_token.is_some() {
            let refreshed = auth::refresh_session(&self.http, &current).await?;
            self.persist_refreshed(refreshed.clone());
            return Ok(refreshed.access_token);
        }
        Ok(current.access_token)
    }

    fn persist_refreshed(&self, updated: OAuthSession) {
        if let Ok(mut guard) = self.session.lock() {
            *guard = Some(updated.clone());
        }
        if let Ok(mut cfg) = Config::load() {
            cfg.store_session(updated);
            let _ = cfg.save();
        }
    }

    /// Call a Marin dashboard `/api/v1/*` endpoint (automatically refreshing OAuth tokens on 401).
    pub async fn dashboard(&self, method: Method, path: &str, body: Option<Value>) -> Result<Value> {
        let token = self.valid_oauth_token().await?;
        let url = format!("{}{path}", self.dashboard_url);
        let res = self.send_once(method.clone(), &url, &token, body.as_ref()).await?;
        if res.status().as_u16() == 401 {
            let cur = self.session.lock().unwrap().clone();
            if let Some(cur) = cur
                && cur.refresh_token.is_some()
            {
                let refreshed = auth::refresh_session(&self.http, &cur).await?;
                let new_token = refreshed.access_token.clone();
                self.persist_refreshed(refreshed);
                let retry = self.send_once(method, &url, &new_token, body.as_ref()).await?;
                return parse_response(&url, retry).await;
            }
        }
        parse_response(&url, res).await
    }

    /// Call a public Marin `/v1/*` endpoint with `MARIN_API_KEY`.
    pub async fn api(&self, method: Method, path: &str, body: Option<Value>) -> Result<Value> {
        let key = self.api_key()?.to_string();
        let url = format!("{}{path}", self.api_url);
        let res = self.send_once(method, &url, &key, body.as_ref()).await?;
        parse_response(&url, res).await
    }

    /// Prefer `/v1/*` directly when an explicit API key is available and no OAuth session exists;
    /// otherwise route through Marin dashboard `/api/v1/*` seamlessly so `marin login` works for everything.
    pub async fn compute(
        &self,
        method: Method,
        api_v1_path: &str,
        dashboard_v1_path: &str,
        body: Option<Value>,
    ) -> Result<Value> {
        if self.has_api_key() && !self.has_oauth() {
            self.api(method, api_v1_path, body).await
        } else if self.has_oauth() {
            self.dashboard(method, dashboard_v1_path, body).await
        } else {
            Err(CliFailure::auth(
                "Not authenticated. Run `marin login` or set MARIN_API_KEY.",
            )
            .into())
        }
    }

    async fn send_once(
        &self,
        method: Method,
        url: &str,
        bearer: &str,
        body: Option<&Value>,
    ) -> Result<reqwest::Response> {
        let mut req = self.http.request(method, url).bearer_auth(bearer);
        if let Some(b) = body {
            req = req.json(b);
        }
        req.send()
            .await
            .with_context(|| format!("request failed: {url}"))
    }

    /// Return the bearer token and base URL for streaming endpoints on `/v1/*`.
    pub fn api_auth_pair(&self) -> Result<(&str, &str)> {
        Ok((&self.api_url, self.api_key()?))
    }
}

async fn parse_response(url: &str, res: reqwest::Response) -> Result<Value> {
    let status = res.status();
    let text = res.text().await?;
    if !status.is_success() {
        let msg = extract_error_message(&text)
            .unwrap_or_else(|| format!("HTTP {}: {}", status.as_u16(), text.trim()));
        return Err(CliFailure::from_http(status.as_u16(), msg).into());
    }
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(&text).with_context(|| format!("parse JSON from {url}"))
}

fn extract_error_message(text: &str) -> Option<String> {
    let v: Value = serde_json::from_str(text).ok()?;
    if let Some(msg) = v
        .get("error")
        .and_then(|e| e.get("message").or(Some(e)))
        .and_then(Value::as_str)
    {
        return Some(msg.to_string());
    }
    if let Some(msg) = v.get("error_description").and_then(Value::as_str) {
        return Some(msg.to_string());
    }
    None
}
