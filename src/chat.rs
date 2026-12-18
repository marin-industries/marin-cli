//! `marin chat [model] [prompt]` — instant Zero Data Retention inference
//! from the terminal (piped stdin, one-shot prompt, or interactive REPL).
//!
//! When no model is specified, queries `GET /v1/models` so chat always defaults
//! to a live chat model available to the caller's API key.

use crate::client::MarinClient;
use crate::output::{CliFailure, Output};
use anyhow::{Context, Result};
use clap::Args;
use futures::StreamExt;
use reqwest::Method;
use serde_json::{Value, json};
use std::io::{self, BufRead, IsTerminal, Read, Write};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Model ID to call (defaults to $MARIN_MODEL or the first available model from /v1/models)
    #[arg(short, long = "model")]
    pub model_flag: Option<String>,
    /// Optional model ID followed by prompt text
    pub args: Vec<String>,
    /// System prompt
    #[arg(short, long)]
    pub system: Option<String>,
    /// Disable reasoning / thinking tokens
    #[arg(long)]
    pub no_thinking: bool,
    /// Show reasoning / thinking tokens when present
    #[arg(long)]
    pub show_thinking: bool,
    /// Maximum output tokens
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Sampling temperature
    #[arg(long)]
    pub temperature: Option<f64>,
    /// Disable token streaming
    #[arg(long)]
    pub no_stream: bool,
}

/// Fetch live model IDs callable by the current API key.
pub async fn fetch_live_models(client: &MarinClient) -> Result<Vec<String>> {
    let v = client.api(Method::GET, "/v1/models", None).await?;
    Ok(extract_model_ids(&v))
}

/// Pick the best default chat model from a `/v1/models` response.
pub fn pick_default_chat_model(models: &[String]) -> Option<String> {
    let is_non_chat = |id: &str| {
        let lower = id.to_ascii_lowercase();
        lower.contains("embed")
            || lower.contains("rerank")
            || lower.contains("flux")
            || lower.contains("ltx")
            || lower.contains("video")
            || lower.contains("whisper")
            || lower.contains("tts")
    };
    let chat_models: Vec<&String> = models.iter().filter(|id| !is_non_chat(id)).collect();
    if let Some(m) = chat_models
        .iter()
        .find(|id| !id.to_ascii_lowercase().contains("uncensored"))
    {
        return Some((*m).clone());
    }
    chat_models
        .first()
        .copied()
        .or_else(|| models.first())
        .cloned()
}

fn extract_model_ids(v: &Value) -> Vec<String> {
    v["data"]
        .as_array()
        .or_else(|| v["hosted"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str().map(str::to_string))
        .collect()
}

/// Split positional args into `(optional_model, prompt_text)` using live model IDs.
fn resolve_model_and_prompt(
    model_flag: Option<&str>,
    args: &[String],
    live_models: &[String],
    env_model: Option<&str>,
) -> Result<(String, String)> {
    if let Some(m) = model_flag.filter(|s| !s.trim().is_empty()) {
        return Ok((m.trim().to_string(), args.join(" ")));
    }

    if let Some((first, rest)) = args.split_first() {
        let exact_match = live_models.iter().any(|m| m == first);
        let looks_like_model = exact_match
            || (first.contains('/') && !first.contains(char::is_whitespace))
            || (!rest.is_empty() && looks_like_bare_model_id(first));
        if looks_like_model {
            return Ok((first.clone(), rest.join(" ")));
        }
        // Single token with no spaces when live_models is empty (fallback) or clearly a prompt:
        if rest.is_empty() && exact_match {
            return Ok((first.clone(), String::new()));
        }
    }

    let chosen = env_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| pick_default_chat_model(live_models))
        .ok_or_else(|| {
            CliFailure::not_found(
                "No chat models are available for this API key. Check `marin model ls` or your key's model limits.",
            )
        })?;

    Ok((chosen, args.join(" ")))
}

fn looks_like_bare_model_id(token: &str) -> bool {
    !token.is_empty()
        && !token.contains(char::is_whitespace)
        && token.contains('-')
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'/' | b':'))
}

pub async fn run(args: ChatArgs, client: &MarinClient, out: &Output) -> Result<()> {
    let (base, key) = client.api_auth_pair()?;
    let url = format!("{base}/v1/chat/completions");

    let live_models = if args.model_flag.is_some() {
        Vec::new()
    } else {
        fetch_live_models(client).await?
    };
    let env_model = std::env::var("MARIN_MODEL").ok();
    let (mut model, prompt_text) = resolve_model_and_prompt(
        args.model_flag.as_deref(),
        &args.args,
        &live_models,
        env_model.as_deref(),
    )?;

    let mut piped = String::new();
    if !io::stdin().is_terminal() {
        io::stdin().read_to_string(&mut piped)?;
    }

    // Interactive REPL when neither prompt nor stdin was supplied.
    if piped.trim().is_empty() && prompt_text.trim().is_empty() {
        return run_repl(&args, &mut model, &live_models, client, &url, key, out).await;
    }

    let user_content = match (piped.trim().is_empty(), prompt_text.trim().is_empty()) {
        (false, false) => format!("{prompt_text}\n\n{piped}"),
        (false, true) => piped,
        (true, false) => prompt_text,
        (true, true) => unreachable!(),
    };

    let mut messages = Vec::new();
    if let Some(sys) = args.system.as_deref() {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    messages.push(json!({ "role": "user", "content": user_content }));

    let stream = !args.no_stream && !out.json && out.jq.is_none();
    send_turn(&args, &model, client, &url, key, &messages, stream, out).await?;
    Ok(())
}

async fn run_repl(
    args: &ChatArgs,
    model: &mut String,
    live_models: &[String],
    client: &MarinClient,
    url: &str,
    key: &str,
    out: &Output,
) -> Result<()> {
    eprintln!(
        "Marin Chat ({model} · Zero Data Retention). Type /models, /model <id>, or /exit to quit."
    );
    let mut messages = Vec::new();
    if let Some(sys) = args.system.as_deref() {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        eprint!("{} ", out.accent(">"));
        let _ = io::stderr().flush();
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        if trimmed == "/models" {
            let list = if live_models.is_empty() {
                fetch_live_models(client).await.unwrap_or_default()
            } else {
                live_models.to_vec()
            };
            for m in &list {
                let marker = if m == model { "*" } else { " " };
                eprintln!("  {marker} {m}");
            }
            continue;
        }
        if let Some(next) = trimmed.strip_prefix("/model ") {
            let next = next.trim();
            if !next.is_empty() {
                *model = next.to_string();
                eprintln!("Switched to {model}.");
            }
            continue;
        }
        messages.push(json!({ "role": "user", "content": trimmed }));
        let reply =
            send_turn(args, model, client, url, key, &messages, !args.no_stream, out).await?;
        messages.push(json!({ "role": "assistant", "content": reply }));
    }
    Ok(())
}

fn clean_error_message(text: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(text)
        && let Some(msg) = v
            .get("error")
            .and_then(|e| e.get("message").or(Some(e)))
            .and_then(Value::as_str)
    {
        return msg.to_string();
    }
    text.trim().to_string()
}

#[allow(clippy::too_many_arguments)]
async fn send_turn(
    args: &ChatArgs,
    model: &str,
    client: &MarinClient,
    url: &str,
    key: &str,
    messages: &[Value],
    stream: bool,
    out: &Output,
) -> Result<String> {
    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": stream,
    });
    if let Some(m) = args.max_tokens {
        body["max_tokens"] = json!(m);
    }
    if let Some(t) = args.temperature {
        body["temperature"] = json!(t);
    }
    if args.no_thinking {
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
    }

    let res = client
        .http
        .post(url)
        .bearer_auth(key)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("request failed: {url}"))?;

    let status = res.status();
    if !status.is_success() {
        let text = res.text().await.unwrap_or_default();
        return Err(CliFailure::from_http(status.as_u16(), clean_error_message(&text)).into());
    }

    if !stream {
        let val: Value = res.json().await?;
        if out.emit_json(&val)? {
            return Ok(String::new());
        }
        let msg = &val["choices"][0]["message"];
        if args.show_thinking
            && let Some(r) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
            && !r.is_empty()
        {
            eprintln!("{}", out.dim(r));
        }
        let content = msg["content"].as_str().unwrap_or_default().to_string();
        println!("{content}");
        return Ok(content);
    }

    let mut bytes = res.bytes_stream();
    let mut buf = String::new();
    let mut full = String::new();
    let mut stdout = io::stdout();
    while let Some(chunk) = bytes.next().await {
        let chunk = chunk?;
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(idx) = buf.find('\n') {
            let line = buf[..idx].trim_end_matches('\r').to_string();
            buf.drain(..=idx);
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                let delta = &v["choices"][0]["delta"];
                if args.show_thinking
                    && let Some(r) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                {
                    eprint!("{}", out.dim(r));
                    let _ = io::stderr().flush();
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    full.push_str(text);
                    write!(stdout, "{text}")?;
                    stdout.flush()?;
                }
            }
        }
    }
    if !full.ends_with('\n') {
        writeln!(stdout)?;
    }
    Ok(full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_live_chat_model_skipping_non_chat_and_uncensored() {
        let models = vec![
            "flux2-klein".to_string(),
            "deepseek-v4.1-flash-1214-uncensored".to_string(),
            "deepseek-v4.1-flash-1214".to_string(),
            "gemma-4-31b-it".to_string(),
        ];
        assert_eq!(
            pick_default_chat_model(&models).as_deref(),
            Some("deepseek-v4.1-flash-1214")
        );
    }

    #[test]
    fn resolves_model_vs_prompt_cleanly() {
        let live = vec![
            "deepseek-v4.1-flash-1214".to_string(),
            "gemma-4-31b-it".to_string(),
        ];

        // No args -> first live chat model, empty prompt (starts REPL)
        let (m, p) = resolve_model_and_prompt(None, &[], &live, None).unwrap();
        assert_eq!(m, "deepseek-v4.1-flash-1214");
        assert!(p.is_empty());

        // Single prompt with spaces -> auto-picks live model, keeps prompt
        let (m, p) =
            resolve_model_and_prompt(None, &["explain ZDR".into()], &live, None).unwrap();
        assert_eq!(m, "deepseek-v4.1-flash-1214");
        assert_eq!(p, "explain ZDR");

        // Explicit live model + prompt
        let (m, p) = resolve_model_and_prompt(
            None,
            &["gemma-4-31b-it".into(), "hi there".into()],
            &live,
            None,
        )
        .unwrap();
        assert_eq!(m, "gemma-4-31b-it");
        assert_eq!(p, "hi there");

        // Explicit -m flag
        let (m, p) = resolve_model_and_prompt(
            Some("acme/custom-v1"),
            &["hello".into()],
            &live,
            None,
        )
        .unwrap();
        assert_eq!(m, "acme/custom-v1");
        assert_eq!(p, "hello");
    }
}
