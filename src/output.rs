//! Formatting, TTY styling, `--json`, built-in `--jq`, `-q/--quiet`,
//! and deterministic exit codes for the `marin` CLI.

use serde_json::Value;
use std::io::IsTerminal;

/// Exit codes documented for scripts and CI pipelines.
pub const EXIT_GENERAL: i32 = 1;
pub const EXIT_VALIDATION: i32 = 2;
pub const EXIT_AUTH: i32 = 3;
pub const EXIT_NOT_FOUND: i32 = 4;
pub const EXIT_RETRYABLE: i32 = 5;

/// Typed CLI failure carrying a deterministic process exit code.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct CliFailure {
    pub code: i32,
    pub message: String,
}

impl CliFailure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn validation(msg: impl Into<String>) -> Self {
        Self::new(EXIT_VALIDATION, msg)
    }

    pub fn auth(msg: impl Into<String>) -> Self {
        Self::new(EXIT_AUTH, msg)
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(EXIT_NOT_FOUND, msg)
    }

    pub fn from_http(status: u16, msg: impl Into<String>) -> Self {
        let code = match status {
            400 | 422 => EXIT_VALIDATION,
            401 | 403 => EXIT_AUTH,
            404 => EXIT_NOT_FOUND,
            429 | 502 | 503 | 504 => EXIT_RETRYABLE,
            _ => EXIT_GENERAL,
        };
        Self::new(code, msg)
    }
}

/// Output preferences shared across every subcommand.
#[derive(Debug, Clone)]
pub struct Output {
    pub json: bool,
    pub jq: Option<String>,
    pub quiet: bool,
    pub color: bool,
}

impl Output {
    pub fn new(json: bool, jq: Option<String>, quiet: bool, no_color: bool) -> Self {
        let env_no_color = std::env::var_os("NO_COLOR").is_some();
        let is_tty = std::io::stdout().is_terminal();
        Self {
            json: json || jq.is_some(),
            jq,
            quiet,
            color: !no_color && !env_no_color && is_tty,
        }
    }

    /// Emit raw JSON (or `--jq`-filtered JSON) when `--json` or `--jq` is active.
    /// Returns `true` if output was handled.
    pub fn emit_json(&self, value: &Value) -> anyhow::Result<bool> {
        if !self.json && self.jq.is_none() {
            return Ok(false);
        }
        if let Some(expr) = self.jq.as_deref() {
            let results = eval_jq(value, expr)
                .map_err(|e| anyhow::Error::new(CliFailure::validation(format!("--jq: {e}"))))?;
            for item in results {
                match item {
                    Value::String(s) => println!("{s}"),
                    other => println!("{}", serde_json::to_string_pretty(&other)?),
                }
            }
        } else {
            println!("{}", serde_json::to_string_pretty(value)?);
        }
        Ok(true)
    }

    /// Print a single bare identifier when `-q/--quiet` is active.
    pub fn emit_quiet(&self, id: &str) -> bool {
        if self.quiet {
            if !id.is_empty() {
                println!("{id}");
            }
            true
        } else {
            false
        }
    }

    /// Print a bulleted yellow/lumen accent heading in TTY mode.
    pub fn heading(&self, title: &str) {
        if self.color {
            println!("\x1b[1;33m{title}\x1b[0m");
        } else {
            println!("{title}");
        }
    }

    pub fn ok(&self, msg: &str) {
        if self.color {
            println!("\x1b[32m✓\x1b[0m {msg}");
        } else {
            println!("ok: {msg}");
        }
    }

    pub fn dim(&self, text: &str) -> String {
        if self.color {
            format!("\x1b[2m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn accent(&self, text: &str) -> String {
        if self.color {
            format!("\x1b[1;33m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn state_badge(&self, state: &str) -> String {
        if !self.color {
            return state.to_string();
        }
        let code = match state {
            "serving" | "running" | "active" | "succeeded" | "ready" | "passed" | "saved"
            | "sealed" => "32",
            "starting" | "staging" | "queued" | "checking" | "provisioning" | "saving"
            | "awaiting_payment" | "scaled_to_zero" => "33",
            "failed" | "lost" | "error" | "stopped" | "revoked" | "cancelled" => "31",
            _ => "37",
        };
        format!("\x1b[{code}m{state}\x1b[0m")
    }

    /// Render an aligned plain-text table (with bold headers in TTY mode, clean rows when piped).
    pub fn table(&self, headers: &[&str], rows: &[Vec<String>]) {
        if rows.is_empty() {
            return;
        }
        let cols = headers.len();
        let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
        for row in rows {
            for (i, cell) in row.iter().take(cols).enumerate() {
                widths[i] = widths[i].max(visible_len(cell));
            }
        }
        let mut header_line = String::new();
        for (i, h) in headers.iter().enumerate() {
            if i > 0 {
                header_line.push_str("  ");
            }
            if i + 1 < cols {
                header_line.push_str(&format!("{h:<w$}", w = widths[i]));
            } else {
                header_line.push_str(h);
            }
        }
        if self.color {
            println!("\x1b[2m{header_line}\x1b[0m");
        } else {
            println!("{header_line}");
        }
        for row in rows {
            let mut line = String::new();
            for (i, cell) in row.iter().take(cols).enumerate() {
                if i > 0 {
                    line.push_str("  ");
                }
                if i + 1 < cols {
                    let pad = widths[i].saturating_sub(visible_len(cell));
                    line.push_str(cell);
                    for _ in 0..pad {
                        line.push(' ');
                    }
                } else {
                    line.push_str(cell);
                }
            }
            println!("{line}");
        }
    }
}

/// Visible width ignoring ANSI SGR escape codes.
fn visible_len(s: &str) -> usize {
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

pub fn human_bytes(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2} GB", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1} MB", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1} KB", n as f64 / 1e3)
    } else {
        format!("{n} B")
    }
}

/// Lightweight built-in `--jq` evaluator supporting the practical scripting subset:
/// `.`, `.field`, `.a.b`, `.items[]`, `.items[0]`, `.items[].id`, `|`, `keys`, `length`.
pub fn eval_jq(root: &Value, expr: &str) -> Result<Vec<Value>, String> {
    let expr = expr.trim();
    if expr.is_empty() || expr == "." {
        return Ok(vec![root.clone()]);
    }
    let mut current = vec![root.clone()];
    for stage in expr.split('|') {
        let stage = stage.trim();
        if stage.is_empty() || stage == "." {
            continue;
        }
        let mut next = Vec::new();
        for val in current {
            match stage {
                "length" => {
                    let len = match &val {
                        Value::Array(a) => a.len(),
                        Value::Object(m) => m.len(),
                        Value::String(s) => s.chars().count(),
                        Value::Null => 0,
                        _ => return Err("length requires array, object, string, or null".into()),
                    };
                    next.push(Value::from(len as u64));
                }
                "keys" => match &val {
                    Value::Object(m) => {
                        let ks: Vec<Value> = m.keys().cloned().map(Value::String).collect();
                        next.push(Value::Array(ks));
                    }
                    Value::Array(a) => {
                        let ks: Vec<Value> = (0..a.len()).map(|i| Value::from(i as u64)).collect();
                        next.push(Value::Array(ks));
                    }
                    _ => return Err("keys requires object or array".into()),
                },
                path => {
                    let mut stepped = apply_path(val, path)?;
                    next.append(&mut stepped);
                }
            }
        }
        current = next;
    }
    Ok(current)
}

fn apply_path(val: Value, path: &str) -> Result<Vec<Value>, String> {
    let mut current = vec![val];
    let mut rest = path.trim();
    if let Some(stripped) = rest.strip_prefix('.') {
        rest = stripped;
    }
    while !rest.is_empty() {
        if rest.starts_with('[') {
            let end = rest
                .find(']')
                .ok_or_else(|| format!("unclosed '[' in {path:?}"))?;
            let inside = &rest[1..end];
            rest = &rest[end + 1..];
            if let Some(after) = rest.strip_prefix('.') {
                rest = after;
            }
            let mut next = Vec::new();
            for v in current {
                if inside.is_empty() {
                    match v {
                        Value::Array(arr) => next.extend(arr),
                        Value::Object(map) => next.extend(map.into_values()),
                        _ => return Err("cannot iterate non-array/object with []".into()),
                    }
                } else if let Ok(idx) = inside.parse::<isize>() {
                    if let Value::Array(arr) = v {
                        let resolved = if idx < 0 {
                            arr.len().checked_sub(idx.unsigned_abs())
                        } else {
                            Some(idx as usize)
                        };
                        next.push(
                            resolved
                                .and_then(|i| arr.get(i))
                                .cloned()
                                .unwrap_or(Value::Null),
                        );
                    } else {
                        next.push(Value::Null);
                    }
                } else {
                    let key = inside.trim_matches('"').trim_matches('\'');
                    next.push(v.get(key).cloned().unwrap_or(Value::Null));
                }
            }
            current = next;
        } else {
            let split_at = rest.find(['.', '[']).unwrap_or(rest.len());
            let key = &rest[..split_at];
            rest = &rest[split_at..];
            if let Some(after) = rest.strip_prefix('.') {
                rest = after;
            }
            let optional = key.ends_with('?');
            let key = key.trim_end_matches('?');
            let mut next = Vec::new();
            for v in current {
                if v.is_object() {
                    next.push(v.get(key).cloned().unwrap_or(Value::Null));
                } else if optional || v.is_null() {
                    next.push(Value::Null);
                } else {
                    return Err(format!("cannot index {v} with .{key}"));
                }
            }
            current = next;
        }
    }
    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn jq_path_and_pipes_work() {
        let doc = json!({
            "models": [
                {"id": "qwen4-35b-a3b", "ctx": 131072},
                {"id": "gemma-4-31b-it", "ctx": 131072}
            ]
        });
        let ids = eval_jq(&doc, ".models[].id").unwrap();
        assert_eq!(ids, vec![json!("qwen4-35b-a3b"), json!("gemma-4-31b-it")]);

        let first = eval_jq(&doc, ".models[0].id").unwrap();
        assert_eq!(first, vec![json!("qwen4-35b-a3b")]);

        let len = eval_jq(&doc, ".models | length").unwrap();
        assert_eq!(len, vec![json!(2)]);
    }

    #[test]
    fn exit_codes_match_http_status() {
        assert_eq!(CliFailure::from_http(400, "bad").code, EXIT_VALIDATION);
        assert_eq!(CliFailure::from_http(401, "nope").code, EXIT_AUTH);
        assert_eq!(CliFailure::from_http(403, "nope").code, EXIT_AUTH);
        assert_eq!(CliFailure::from_http(404, "missing").code, EXIT_NOT_FOUND);
        assert_eq!(CliFailure::from_http(429, "slow").code, EXIT_RETRYABLE);
        assert_eq!(CliFailure::from_http(503, "busy").code, EXIT_RETRYABLE);
    }
}
