#!/usr/bin/env bash
# Marin CLI installer
# Usage:
#   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/marin-industries/marin-cli/main/install.sh)"
#
# Environment overrides:
#   MARIN_VERSION      Specific release tag to install (default: latest)
#   MARIN_INSTALL_DIR  Destination bin directory (default: /usr/local/bin if writable, else ~/.local/bin)
#   MARIN_REPO         GitHub repository (default: marin-industries/marin-cli)

set -euo pipefail

REPO="${MARIN_REPO:-marin-industries/marin-cli}"
VERSION="${MARIN_VERSION:-latest}"
BINARY="marin"

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  YELLOW=$'\033[1;33m'
  GREEN=$'\033[0;32m'
  DIM=$'\033[2m'
  RED=$'\033[0;31m'
  RESET=$'\033[0m'
else
  YELLOW=""
  GREEN=""
  DIM=""
  RED=""
  RESET=""
fi

info()  { printf '%s==>%s %s\n' "$YELLOW" "$RESET" "$*"; }
ok()    { printf '%s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
warn()  { printf '%s!%s %s\n' "$YELLOW" "$RESET" "$*" >&2; }
die()   { printf '%serror:%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

detect_target() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"

  case "$os" in
    Linux)  os="unknown-linux-gnu" ;;
    Darwin) os="apple-darwin" ;;
    *)      die "Unsupported OS: $os (macOS and Linux are supported)" ;;
  esac

  case "$arch" in
    x86_64|amd64)   arch="x86_64" ;;
    arm64|aarch64)  arch="aarch64" ;;
    *)              die "Unsupported CPU architecture: $arch" ;;
  esac

  printf '%s-%s' "$arch" "$os"
}

choose_install_dir() {
  if [[ -n "${MARIN_INSTALL_DIR:-}" ]]; then
    printf '%s' "$MARIN_INSTALL_DIR"
    return
  fi
  if [[ -d "/usr/local/bin" && -w "/usr/local/bin" ]]; then
    printf '%s' "/usr/local/bin"
  else
    printf '%s' "${HOME}/.local/bin"
  fi
}

verify_sha256() {
  local file="$1" expected="$2" actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    warn "sha256sum/shasum not found; skipping checksum verification"
    return 0
  fi
  if [[ "$actual" != "$expected" ]]; then
    die "SHA-256 mismatch for $(basename "$file"): expected $expected, got $actual"
  fi
}

resolve_version() {
  if [[ "$VERSION" != "latest" ]]; then
    printf '%s' "$VERSION"
    return
  fi
  local tag
  tag="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)" || true
  printf '%s' "$tag"
}

install_from_source() {
  local install_dir="$1"
  need_cmd cargo
  info "Building marin from source via Cargo (no prebuilt release found for this platform)..."
  cargo install --git "https://github.com/${REPO}.git" --locked --force --root "$(dirname "$install_dir")" marin-cli
}

main() {
  need_cmd curl
  need_cmd tar

  local target install_dir tag asset_name base_url tmpdir archive sums expected
  target="$(detect_target)"
  install_dir="$(choose_install_dir)"
  mkdir -p "$install_dir"

  info "Installing Marin CLI (${target}) -> ${install_dir}/${BINARY}"
  tag="$(resolve_version)"

  if [[ -z "$tag" ]]; then
    install_from_source "$install_dir"
  else
    asset_name="${BINARY}-${tag}-${target}.tar.gz"
    base_url="https://github.com/${REPO}/releases/download/${tag}"
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "${tmpdir:-}"' EXIT

    archive="${tmpdir}/${asset_name}"
    sums="${tmpdir}/SHA256SUMS"

    info "Downloading ${asset_name} (${tag})..."
    if curl -fsSL "${base_url}/${asset_name}" -o "$archive"; then
      if curl -fsSL "${base_url}/SHA256SUMS" -o "$sums" 2>/dev/null; then
        expected="$(grep " ${asset_name}\$" "$sums" | awk '{print $1}' | head -n 1 || true)"
        if [[ -n "$expected" ]]; then
          verify_sha256 "$archive" "$expected"
          ok "Verified SHA-256 checksum"
        fi
      fi
      tar -xzf "$archive" -C "$tmpdir"
      local bin_path
      bin_path="$(find "$tmpdir" -type f -name "$BINARY" | head -n 1)"
      [[ -n "$bin_path" ]] || die "archive did not contain '${BINARY}' binary"
      install -m 0755 "$bin_path" "${install_dir}/${BINARY}"
    else
      warn "Prebuilt binary not available for ${target} (${tag}); falling back to Cargo..."
      install_from_source "$install_dir"
    fi
  fi

  ok "Installed $("${install_dir}/${BINARY}" --version)"

  case ":${PATH}:" in
    *":${install_dir}:"*) ;;
    *)
      printf '\n%sAdd %s to your PATH:%s\n' "$DIM" "$install_dir" "$RESET"
      printf '  export PATH="%s:$PATH"\n' "$install_dir"
      ;;
  esac

  printf '\n%sNext steps:%s\n' "$DIM" "$RESET"
  printf '  marin login      # Sign in via browser OAuth\n'
  printf '  marin status     # View org, credits, and active fleet\n'
  printf '  marin --help     # Explore all commands\n'
}

main "$@"
