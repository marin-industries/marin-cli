# Marin CLI (`marin`)

The official command-line interface for [Marin](https://marin.io) — Zero Data Retention inference, private model serving, SFT/DPO fine-tuning and custom GPU training jobs, resumable datasets, isolated KVM sandboxes, weekly dedicated GPU rentals, and offline AMD ROCm pre-flight checks.

## Install

### macOS & Linux (recommended)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/marin-industries/marin-cli/main/install.sh)"
```

Pin a specific release or install directory if desired:

```bash
MARIN_VERSION=v0.2.0 MARIN_INSTALL_DIR="$HOME/.local/bin" \
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/marin-industries/marin-cli/main/install.sh)"
```

### Build from source (Cargo)

```bash
cargo install --git https://github.com/marin-industries/marin-cli.git
```

Verify installation:

```bash
marin --version
```

## Quickstart

```bash
# Sign in via browser OAuth (PKCE)
marin login

# Snapshot of active organization, credits, and fleet
marin status

# Wire Claude Code to Marin's Zero Data Retention API
marin connect claude-code --model qwen4-35b-a3b

# Upload a dataset, launch a LoRA fine-tune, and deploy the best checkpoint
marin dataset push support-v2 ./jsonl --create --seal
marin train finetune --base qwen4-35b-a3b --data support-v2 --lora --watch
marin deploy ckpt:job_8f2a/best --as acme/support-v2 --gpu mi350x --min 0 --max 4

# Launch an air-gapped KVM desktop sandbox and open live noVNC view
marin sandbox create cu-01 --template linux_desktop --air-gapped --ttl 2h
marin sandbox view cu-01 --open
marin sandbox exec cu-01 -- pytest tests/
marin sandbox rm cu-01

# Offline NVIDIA-to-AMD MI350X readiness scan (zero auth required)
marin rocm check .
marin rocm scaffold . --profile sft

# Rent dedicated whole GPUs and connect as root over SSH
marin gpu offers
marin gpu ssh mi350x-01
```

## Scripting & CI

Set `MARIN_API_KEY` for headless CI and on-premise runners. Every command supports `--json`, built-in `--jq <expr>`, `-q/--quiet` (bare IDs), `--org <slug>`, and deterministic exit codes (`0` ok, `1` failure/blocker, `2` validation, `3` auth, `4` not found, `5` retryable rate-limit/capacity).

Full documentation: [docs.marin.io/cli](https://docs.marin.io/cli/)

## License

MIT — see [LICENSE](LICENSE).
