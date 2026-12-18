//! `marin chat [model] [prompt]` — instant Zero Data Retention inference
//! from the terminal (piped stdin, one-shot prompt, or interactive REPL).

use crate::client::MarinClient;
use crate::output::{CliFailure, Output};
use anyhow::{Context, Result};
use clap::Args;
use futures::StreamExt;
use serde_json::{Value, json};
use std::io::{self, BufRead, IsTerminal, Read, Write};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Model ID to call (hosted or `<namespace>/<model>`)
    #[arg(default_value = "qwen4-35b-a3b")]
    pub model: String,
    /// Prompt text (if omitted in a TTY, starts an interactive chat session)
    pub prompt: Vec<String>,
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

pub async fn run(args: ChatArgs, client: &MarinClient, out: &Output) -> Result<()> {
    let (base, key) = client.api_auth_pair()?;
    let url = format!("{base}/v1/chat/completions");

    let mut piped = String::new();
    if !io::stdin().is_terminal() {
        io::stdin().read_to_string(&mut piped)?;
    }
    let prompt_text = args.prompt.join(" ");

    // Interactive REPL when neither prompt nor stdin was supplied.
    if piped.trim().is_empty() && prompt_text.trim().is_empty() {
        return run_repl(&args, client, &url, key, out).await;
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
    send_turn(&args, client, &url, key, &messages, stream, out).await?;
    Ok(())
}

async fn run_repl(
    args: &ChatArgs,
    client: &MarinClient,
    url: &str,
    key: &str,
    out: &Output,
) -> Result<()> {
    eprintln!(
        "Marin Chat ({} · Zero Data Retention). Type /exit or Ctrl-D to quit.",
        args.model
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
        messages.push(json!({ "role": "user", "content": trimmed }));
        let reply = send_turn(args, client, url, key, &messages, !args.no_stream, out).await?;
        messages.push(json!({ "role": "assistant", "content": reply }));
    }
    Ok(())
}

async fn send_turn(
    args: &ChatArgs,
    client: &MarinClient,
    url: &str,
    key: &str,
    messages: &[Value],
    stream: bool,
    out: &Output,
) -> Result<String> {
    let mut body = json!({
        "model": args.model,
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
        return Err(CliFailure::from_http(status.as_u16(), text).into());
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
