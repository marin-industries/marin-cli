//! Offline CUDA-to-ROCm pre-flight scanner (`marin rocm check`) and AMD Instinct
//! MI350X/MI355X starter generator (`marin rocm scaffold`).
//!
//! Runs 100% locally without `MARIN_API_KEY` or network access. Traverses a
//! repository safely (skipping build/virtualenv directories, binary/oversized
//! files, and refusing symlinks pointing outside the scan root), classifies
//! migration issues by severity and category, and optionally scaffolds a
//! ready-to-customize `Dockerfile.marin-rocm` and `marin-job-mi350x.json`.

use clap::{Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Maximum file size scanned (2 MiB). Larger files (weights, datasets, lock
/// dumps) are skipped cleanly.
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum number of leading bytes inspected for NUL bytes to detect binaries.
const BINARY_SNIFF_BYTES: usize = 8192;

/// Maximum characters retained in a finding's source snippet.
const MAX_SNIPPET_CHARS: usize = 140;

/// Directory names skipped unconditionally during repository traversal.
const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "__pycache__",
    ".pytest_cache",
];

/// JSON filenames skipped to avoid noisy false positives on tokenizer vocab or
/// lockfile payloads.
const IGNORED_JSON_FILES: &[&str] = &[
    "tokenizer.json",
    "vocab.json",
    "merges.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer_config.json",
    "package-lock.json",
];

/// Golden ROCm base image for SFT / DPO / LoRA post-training on AMD Instinct MI350X/MI355X.
pub const ROCM_BASE_IMAGE_SFT: &str = "registry.marin.io/marin/rocm-post-train-sft:1@sha256:729b2c0f1dfd603ecbbcb0b52c10690b7f358fed42efad6e84da9b001b955fd9";
/// Golden ROCm base image for RL / GRPO / PPO with vLLM rollouts on AMD Instinct MI350X/MI355X.
pub const ROCM_BASE_IMAGE_RL: &str = "registry.marin.io/marin/rocm-post-train-rl:1@sha256:e3d59123f3f6ae86e9bb2074daa7b95a725227f16fe32fbbd72b6edd3c37ad58";

/// Typed errors produced by `marin rocm` operations.
#[derive(Debug, thiserror::Error)]
pub enum RocmError {
    /// Target path passed on the command line does not exist.
    #[error("path does not exist: {}", .0.display())]
    PathNotFound(PathBuf),
    /// Filesystem I/O error with path context.
    #[error("failed to access {}: {source}", .path.display())]
    Io {
        /// Path involved in the failing I/O call.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Scaffold output file already exists and `--force` was not passed.
    #[error("file already exists: {} (pass --force to overwrite)", .0.display())]
    FileExists(PathBuf),
    /// Scaffold output target is a symlink, which is refused for safety.
    #[error("refusing to write through symlink: {}", .0.display())]
    SymlinkTarget(PathBuf),
    /// Output stream write failure.
    #[error("failed to write output: {0}")]
    Write(std::io::Error),
    /// JSON serialization error.
    #[error("failed to serialize JSON output: {0}")]
    Json(#[from] serde_json::Error),
}

/// Subcommands under `marin rocm`.
#[derive(Subcommand, Debug, Clone)]
pub enum RocmCmd {
    /// Scan a repository or file for CUDA-to-ROCm migration issues (offline)
    Check {
        /// Path to scan (directory or single file)
        #[arg(default_value = ".")]
        path: PathBuf,
        /// Exit with status code 1 if any Blocker findings are detected
        #[arg(long)]
        strict: bool,
    },
    /// Generate starter Dockerfile.marin-rocm and marin-job-mi350x.json configs
    Scaffold {
        /// Repository path to inspect before scaffolding
        #[arg(default_value = ".")]
        path: PathBuf,
        /// Post-training workload profile (`sft` or `rl`)
        #[arg(long, value_enum, default_value_t = ScaffoldProfile::Sft)]
        profile: ScaffoldProfile,
        /// Directory where scaffolded files will be written
        #[arg(long, default_value = ".")]
        output_dir: PathBuf,
        /// Overwrite existing Dockerfile.marin-rocm / marin-job-mi350x.json files
        #[arg(long)]
        force: bool,
        /// Preview generated files without writing anything to disk
        #[arg(long)]
        dry_run: bool,
    },
}

/// Target post-training profile for `marin rocm scaffold`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaffoldProfile {
    /// Supervised fine-tuning, DPO, and LoRA workflows.
    Sft,
    /// Reinforcement learning (GRPO/PPO/RLVR) with vLLM/verl rollouts.
    Rl,
}

impl ScaffoldProfile {
    fn base_image(self) -> &'static str {
        match self {
            Self::Sft => ROCM_BASE_IMAGE_SFT,
            Self::Rl => ROCM_BASE_IMAGE_RL,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sft => "sft",
            Self::Rl => "rl",
        }
    }
}

/// Impact severity for a migration finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Breaks execution or image build on AMD ROCm unless resolved.
    Blocker,
    /// Likely requires adaptation, ROCm-specific builds, or validation.
    Warning,
    /// Informational guidance or MI350X optimization opportunity.
    Info,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blocker => f.write_str("BLOCKER"),
            Self::Warning => f.write_str("WARNING"),
            Self::Info => f.write_str("INFO"),
        }
    }
}

/// Migration area for a finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Python/pip/uv dependency specifications and CUDA-only wheels.
    Dependencies,
    /// Custom `.cu`/`.cuh` kernels, PTX assembly, FA3, and warp-size assumptions.
    Kernels,
    /// Runtime APIs, optimizers, FP8 formats, telemetry, and device visibility.
    RuntimeApi,
    /// Container base images and sandbox filesystem compatibility.
    Container,
    /// Kubernetes, SkyPilot, and training job accelerator declarations.
    Orchestration,
    /// MI350X/MI355X 288 GB VRAM tuning opportunities.
    Performance,
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dependencies => f.write_str("Dependencies"),
            Self::Kernels => f.write_str("Kernels"),
            Self::RuntimeApi => f.write_str("Runtime API"),
            Self::Container => f.write_str("Container"),
            Self::Orchestration => f.write_str("Orchestration"),
            Self::Performance => f.write_str("Performance"),
        }
    }
}

/// Overall readiness summary for a scanned repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessVerdict {
    /// Zero blockers and zero warnings.
    Ready,
    /// Zero blockers, but one or more warnings need review.
    NeedsMinorChanges,
    /// One or more blockers prevent running on AMD ROCm as-is.
    Blocked,
}

impl ReadinessVerdict {
    fn human_label(self) -> &'static str {
        match self {
            Self::Ready => "READY — no CUDA blockers or warnings detected",
            Self::NeedsMinorChanges => {
                "NEEDS REVIEW — no hard blockers, review warnings before launching"
            }
            Self::Blocked => "BLOCKED — resolve blockers below before running on AMD ROCm",
        }
    }
}

/// A single actionable migration finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Finding {
    /// Blocker, warning, or informational severity.
    pub severity: Severity,
    /// Domain category of the finding.
    pub category: Category,
    /// Stable rule identifier (e.g. `deps.cuda_wheel_suffix`).
    pub rule_id: String,
    /// Path relative to the scan root (POSIX `/` separators).
    pub path: String,
    /// 1-based line number when tied to a specific line.
    pub line: Option<usize>,
    /// Trimmed source excerpt for quick context.
    pub snippet: String,
    /// Clear explanation of the compatibility issue.
    pub message: String,
    /// Actionable fix or ROCm replacement.
    pub suggestion: String,
}

/// Aggregate counts and verdict for a scan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScanSummary {
    /// Number of text files scanned.
    pub files_scanned: usize,
    /// Number of matching files skipped (binary, oversized, or unreadable).
    pub files_skipped: usize,
    /// Number of `.cu` / `.cuh` files discovered.
    pub cuda_kernel_files: usize,
    /// Count of `Blocker` findings.
    pub blockers: usize,
    /// Count of `Warning` findings.
    pub warnings: usize,
    /// Count of `Info` findings.
    pub info: usize,
    /// Overall readiness verdict.
    pub verdict: ReadinessVerdict,
}

/// Complete machine-readable report returned by [`scan_path`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScanReport {
    /// Canonicalized scan root path.
    pub root: String,
    /// High-level summary counts and verdict.
    pub summary: ScanSummary,
    /// Deterministically sorted findings.
    pub findings: Vec<Finding>,
    /// Relative paths of symlinks refused because they escaped the scan root.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub refused_symlinks: Vec<String>,
}

/// One file produced (or previewed) by `marin rocm scaffold`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScaffoldFile {
    /// File basename (`Dockerfile.marin-rocm` or `marin-job-mi350x.json`).
    pub name: String,
    /// Destination path on disk.
    pub path: String,
    /// Generated file contents.
    pub content: String,
    /// Whether the file was written (`false` under `--dry-run`).
    pub written: bool,
}

/// Complete output of `marin rocm scaffold`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScaffoldOutcome {
    /// Profile used (`sft` or `rl`).
    pub profile: ScaffoldProfile,
    /// Whether files were only previewed.
    pub dry_run: bool,
    /// Generated starter files.
    pub files: Vec<ScaffoldFile>,
    /// Pre-flight scan report used to build the blocker checklist.
    pub scan: ScanReport,
}

/// Run a `marin rocm` subcommand, writing formatted output to stdout and
/// returning the process exit code (`0` on success, `1` for `check --strict`
/// when blockers exist).
pub fn run(cmd: RocmCmd, json_out: bool) -> Result<i32, RocmError> {
    let mut stdout = std::io::stdout().lock();
    let code = run_with_writer(cmd, json_out, &mut stdout)?;
    stdout.flush().map_err(RocmError::Write)?;
    Ok(code)
}

/// Testable runner that writes output to any [`Write`] sink.
pub fn run_with_writer(
    cmd: RocmCmd,
    json_out: bool,
    out: &mut dyn Write,
) -> Result<i32, RocmError> {
    match cmd {
        RocmCmd::Check { path, strict } => {
            let report = scan_path(&path)?;
            if json_out {
                let text = serde_json::to_string_pretty(&report)?;
                writeln!(out, "{text}").map_err(RocmError::Write)?;
            } else {
                write_human_report(&report, out)?;
            }
            if strict && report.summary.blockers > 0 {
                Ok(1)
            } else {
                Ok(0)
            }
        }
        RocmCmd::Scaffold {
            path,
            profile,
            output_dir,
            force,
            dry_run,
        } => {
            let outcome = scaffold(&path, profile, &output_dir, force, dry_run)?;
            if json_out {
                let text = serde_json::to_string_pretty(&outcome)?;
                writeln!(out, "{text}").map_err(RocmError::Write)?;
            } else {
                write_human_scaffold(&outcome, out)?;
            }
            Ok(0)
        }
    }
}

/// Scan a local file or directory tree for CUDA-to-ROCm migration issues.
pub fn scan_path(root: &Path) -> Result<ScanReport, RocmError> {
    if !root.exists() {
        return Err(RocmError::PathNotFound(root.to_path_buf()));
    }
    let canon_root = std::fs::canonicalize(root).map_err(|source| RocmError::Io {
        path: root.to_path_buf(),
        source,
    })?;

    let mut targets = Vec::new();
    let mut refused_symlinks = Vec::new();
    let mut files_skipped = 0usize;

    if canon_root.is_file() {
        if let Some(kind) = classify_file(&canon_root) {
            let rel = canon_root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| canon_root.display().to_string());
            targets.push(ScanTarget {
                abs_path: canon_root.clone(),
                rel_path: rel,
                kind,
            });
        }
    } else if canon_root.is_dir() {
        collect_scan_targets(
            &canon_root,
            &mut targets,
            &mut refused_symlinks,
            &mut files_skipped,
        )?;
    }

    targets.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    refused_symlinks.sort();
    refused_symlinks.dedup();

    let mut files_scanned = 0usize;
    let mut cuda_kernel_files = 0usize;
    let mut findings = Vec::new();

    for target in &targets {
        match read_bounded_utf8(&target.abs_path, &canon_root) {
            ReadOutcome::Text(content) => {
                files_scanned += 1;
                if target.kind == FileKind::CudaKernel {
                    cuda_kernel_files += 1;
                }
                scan_file_content(target.kind, &target.rel_path, &content, &mut findings);
            }
            ReadOutcome::Skipped => {
                files_skipped += 1;
            }
            ReadOutcome::SymlinkEscape => {
                refused_symlinks.push(target.rel_path.clone());
            }
        }
    }

    refused_symlinks.sort();
    refused_symlinks.dedup();

    findings.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.rule_id.cmp(&b.rule_id))
    });
    findings.dedup();

    let blockers = findings
        .iter()
        .filter(|f| f.severity == Severity::Blocker)
        .count();
    let warnings = findings
        .iter()
        .filter(|f| f.severity == Severity::Warning)
        .count();
    let info = findings
        .iter()
        .filter(|f| f.severity == Severity::Info)
        .count();
    let verdict = if blockers > 0 {
        ReadinessVerdict::Blocked
    } else if warnings > 0 {
        ReadinessVerdict::NeedsMinorChanges
    } else {
        ReadinessVerdict::Ready
    };

    Ok(ScanReport {
        root: canon_root.display().to_string(),
        summary: ScanSummary {
            files_scanned,
            files_skipped,
            cuda_kernel_files,
            blockers,
            warnings,
            info,
            verdict,
        },
        findings,
        refused_symlinks,
    })
}

/// Run the pre-flight scan on `root` and generate starter
/// `Dockerfile.marin-rocm` and `marin-job-mi350x.json` files in `output_dir`.
pub fn scaffold(
    root: &Path,
    profile: ScaffoldProfile,
    output_dir: &Path,
    force: bool,
    dry_run: bool,
) -> Result<ScaffoldOutcome, RocmError> {
    let scan = scan_path(root)?;
    let canon_root = std::fs::canonicalize(root).map_err(|source| RocmError::Io {
        path: root.to_path_buf(),
        source,
    })?;

    let project_slug = derive_project_slug(&canon_root);
    let repo_dir = if canon_root.is_dir() {
        canon_root.as_path()
    } else {
        canon_root.parent().unwrap_or(canon_root.as_path())
    };
    let req_file = detect_requirements_file(repo_dir);
    let has_pyproject = repo_dir.join("pyproject.toml").is_file();
    let has_train_py = repo_dir.join("train.py").is_file();

    let dockerfile_content = render_dockerfile(profile, req_file.as_deref(), has_pyproject, &scan);
    let job_spec_content = render_job_spec(profile, &project_slug, has_train_py)?;

    let planned = [
        ("Dockerfile.marin-rocm", dockerfile_content),
        ("marin-job-mi350x.json", job_spec_content),
    ];

    if !dry_run {
        // Validate every target before writing anything so partial writes do
        // not occur if the second file already exists without `--force`.
        for (name, _) in &planned {
            let dest = output_dir.join(name);
            if let Ok(meta) = std::fs::symlink_metadata(&dest) {
                if meta.file_type().is_symlink() {
                    return Err(RocmError::SymlinkTarget(dest));
                }
                if !force {
                    return Err(RocmError::FileExists(dest));
                }
            }
        }
        std::fs::create_dir_all(output_dir).map_err(|source| RocmError::Io {
            path: output_dir.to_path_buf(),
            source,
        })?;
    }

    let mut files = Vec::with_capacity(planned.len());
    for (name, content) in planned {
        let dest = output_dir.join(name);
        if !dry_run {
            std::fs::write(&dest, content.as_bytes()).map_err(|source| RocmError::Io {
                path: dest.clone(),
                source,
            })?;
        }
        files.push(ScaffoldFile {
            name: name.to_string(),
            path: dest.display().to_string(),
            content,
            written: !dry_run,
        });
    }

    Ok(ScaffoldOutcome {
        profile,
        dry_run,
        files,
        scan,
    })
}

// ---------------------------------------------------------------------------
// Directory traversal & safe bounded file reads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileKind {
    Requirements,
    PyProject,
    SetupPy,
    SetupCfg,
    Python,
    Dockerfile,
    Shell,
    CudaKernel,
    Yaml,
    Json,
}

struct ScanTarget {
    abs_path: PathBuf,
    rel_path: String,
    kind: FileKind,
}

fn classify_file(path: &Path) -> Option<FileKind> {
    let name = path.file_name()?.to_str()?;
    let lower = name.to_ascii_lowercase();

    if lower.starts_with("requirements") && lower.ends_with(".txt") {
        return Some(FileKind::Requirements);
    }
    if lower == "pyproject.toml" {
        return Some(FileKind::PyProject);
    }
    if lower == "setup.py" {
        return Some(FileKind::SetupPy);
    }
    if lower == "setup.cfg" {
        return Some(FileKind::SetupCfg);
    }
    if lower == "dockerfile"
        || lower.starts_with("dockerfile.")
        || lower.starts_with("dockerfile-")
        || lower.starts_with("dockerfile_")
        || lower.ends_with(".dockerfile")
    {
        return Some(FileKind::Dockerfile);
    }

    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "py" => Some(FileKind::Python),
        "sh" => Some(FileKind::Shell),
        "cu" | "cuh" => Some(FileKind::CudaKernel),
        "yaml" | "yml" => Some(FileKind::Yaml),
        "json" => {
            if IGNORED_JSON_FILES.contains(&lower.as_str()) {
                None
            } else {
                Some(FileKind::Json)
            }
        }
        _ => None,
    }
}

fn to_posix_rel(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_scan_targets(
    canon_root: &Path,
    targets: &mut Vec<ScanTarget>,
    refused_symlinks: &mut Vec<String>,
    files_skipped: &mut usize,
) -> Result<(), RocmError> {
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    visited_dirs.insert(canon_root.to_path_buf());
    let mut stack = vec![canon_root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|source| RocmError::Io {
            path: dir.clone(),
            source,
        })?;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(_) => {
                    *files_skipped += 1;
                    continue;
                }
            };
            let path = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => {
                    *files_skipped += 1;
                    continue;
                }
            };

            if ft.is_symlink() {
                let rel = to_posix_rel(canon_root, &path);
                match std::fs::canonicalize(&path) {
                    Ok(resolved) => {
                        if !resolved.starts_with(canon_root) {
                            refused_symlinks.push(rel);
                            continue;
                        }
                        if resolved.is_dir() {
                            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                                continue;
                            }
                            if visited_dirs.insert(resolved.clone()) {
                                stack.push(path);
                            }
                        } else if resolved.is_file()
                            && let Some(kind) = classify_file(&path)
                        {
                            targets.push(ScanTarget {
                                abs_path: resolved,
                                rel_path: rel,
                                kind,
                            });
                        }
                    }
                    Err(_) => {
                        // Broken symlink: check whether its raw target attempts
                        // to escape root (absolute path or leading `..`).
                        if let Ok(link_target) = std::fs::read_link(&path) {
                            let escapes = link_target.is_absolute()
                                || link_target
                                    .components()
                                    .any(|c| matches!(c, std::path::Component::ParentDir));
                            if escapes {
                                refused_symlinks.push(rel);
                                continue;
                            }
                        }
                        *files_skipped += 1;
                    }
                }
                continue;
            }

            if ft.is_dir() {
                if IGNORED_DIRS.contains(&name_str.as_ref()) {
                    continue;
                }
                if let Ok(canon_dir) = std::fs::canonicalize(&path) {
                    if !canon_dir.starts_with(canon_root) {
                        refused_symlinks.push(to_posix_rel(canon_root, &path));
                        continue;
                    }
                    if visited_dirs.insert(canon_dir) {
                        stack.push(path);
                    }
                } else {
                    *files_skipped += 1;
                }
            } else if ft.is_file()
                && let Some(kind) = classify_file(&path)
            {
                targets.push(ScanTarget {
                    rel_path: to_posix_rel(canon_root, &path),
                    abs_path: path,
                    kind,
                });
            }
        }
    }

    Ok(())
}

enum ReadOutcome {
    Text(String),
    Skipped,
    SymlinkEscape,
}

fn read_bounded_utf8(path: &Path, canon_root: &Path) -> ReadOutcome {
    let Ok(canon) = std::fs::canonicalize(path) else {
        return ReadOutcome::Skipped;
    };
    if !canon.starts_with(canon_root) {
        return ReadOutcome::SymlinkEscape;
    }
    let Ok(meta) = std::fs::metadata(&canon) else {
        return ReadOutcome::Skipped;
    };
    if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
        return ReadOutcome::Skipped;
    }
    let Ok(file) = std::fs::File::open(&canon) else {
        return ReadOutcome::Skipped;
    };
    let mut buf = Vec::with_capacity(meta.len().min(64 * 1024) as usize);
    let mut limited = file.take(MAX_FILE_BYTES + 1);
    if limited.read_to_end(&mut buf).is_err() {
        return ReadOutcome::Skipped;
    }
    if buf.len() as u64 > MAX_FILE_BYTES {
        return ReadOutcome::Skipped;
    }
    let sniff_len = buf.len().min(BINARY_SNIFF_BYTES);
    if buf[..sniff_len].contains(&0u8) {
        return ReadOutcome::Skipped;
    }
    match String::from_utf8(buf) {
        Ok(s) => ReadOutcome::Text(s),
        Err(_) => ReadOutcome::Skipped,
    }
}

// ---------------------------------------------------------------------------
// Scanning dispatch & rule helpers
// ---------------------------------------------------------------------------

fn scan_file_content(kind: FileKind, rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    match kind {
        FileKind::Requirements => scan_requirements(rel_path, content, findings),
        FileKind::PyProject => scan_pyproject(rel_path, content, findings),
        FileKind::SetupCfg => scan_setup_cfg(rel_path, content, findings),
        FileKind::SetupPy => {
            scan_python(rel_path, content, true, findings);
        }
        FileKind::Python => {
            scan_python(rel_path, content, false, findings);
        }
        FileKind::Dockerfile => scan_dockerfile(rel_path, content, findings),
        FileKind::Shell => scan_shell(rel_path, content, findings),
        FileKind::CudaKernel => scan_cuda_kernel(rel_path, content, findings),
        FileKind::Yaml => scan_yaml(rel_path, content, findings),
        FileKind::Json => scan_json(rel_path, content, findings),
    }
}

fn snippet_of(line: &str) -> String {
    let trimmed = line.trim();
    let mut chars = trimmed.chars();
    let taken: String = chars.by_ref().take(MAX_SNIPPET_CHARS).collect();
    if chars.next().is_some() {
        format!("{taken}...")
    } else {
        taken
    }
}

#[allow(clippy::too_many_arguments)]
fn push_finding(
    findings: &mut Vec<Finding>,
    severity: Severity,
    category: Category,
    rule_id: &str,
    rel_path: &str,
    line: Option<usize>,
    raw_line: &str,
    message: impl Into<String>,
    suggestion: impl Into<String>,
) {
    findings.push(Finding {
        severity,
        category,
        rule_id: rule_id.to_string(),
        path: rel_path.to_string(),
        line,
        snippet: snippet_of(raw_line),
        message: message.into(),
        suggestion: suggestion.into(),
    });
}

/// Strip `# ...` comments outside single or double quotes.
fn strip_hash_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' && (in_single || in_double) {
            escaped = true;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if b == b'#' && !in_single && !in_double {
            return &line[..i];
        }
    }
    line
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_pkg_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')
}

/// Case-insensitive word-bounded match (ASCII identifiers).
fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    find_word_ci(haystack, needle).is_some()
}

fn find_word_ci(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let hb = h.as_bytes();
    let mut start = 0;
    while let Some(rel) = h[start..].find(&n) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !is_ident_byte(hb[idx - 1]);
        let right_ok = end == hb.len() || !is_ident_byte(hb[end]);
        if left_ok && right_ok {
            return Some(idx);
        }
        start = idx + 1;
    }
    None
}

/// Match a Python package token normalizing `-` and `_` (PEP 503 style) so
/// `deep-gemm` and `deep_gemm` both match cleanly without matching unrelated
/// longer names like `my_apex_util`.
fn contains_pkg_token(line: &str, normalized_pkg: &str) -> bool {
    let norm: String = line
        .bytes()
        .map(|b| match b {
            b'_' => '-',
            b'A'..=b'Z' => b.to_ascii_lowercase() as char,
            other if other.is_ascii() => other as char,
            _ => ' ',
        })
        .collect();
    let nb = norm.as_bytes();
    let mut start = 0;
    while let Some(rel) = norm[start..].find(normalized_pkg) {
        let idx = start + rel;
        let end = idx + normalized_pkg.len();
        let left_ok = idx == 0 || !is_pkg_byte(nb[idx - 1]);
        let right_ok = end == nb.len() || !is_pkg_byte(nb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Find a `+cu11*`, `+cu12*`, or `+cu13*` wheel local version suffix.
fn find_cuda_wheel_suffix(line: &str) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut start = 0;
    while let Some(rel) = lower[start..].find("+cu") {
        let idx = start + rel;
        let rest = &bytes[idx + 3..];
        if rest.len() >= 2 && rest[0] == b'1' && matches!(rest[1], b'1' | b'2' | b'3') {
            let mut end = idx + 5;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            let boundary_ok = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
            if boundary_ok {
                return Some(lower[idx..end].to_string());
            }
        }
        start = idx + 3;
    }
    None
}

/// Find a `nvidia-(cublas|cudnn|nccl|cuda)*` wheel token.
fn find_nvidia_cuda_pkg(line: &str) -> Option<String> {
    let norm: String = line
        .bytes()
        .map(|b| match b {
            b'_' => '-',
            b'A'..=b'Z' => b.to_ascii_lowercase() as char,
            other if other.is_ascii() => other as char,
            _ => ' ',
        })
        .collect();
    let nb = norm.as_bytes();
    for prefix in [
        "nvidia-cublas",
        "nvidia-cudnn",
        "nvidia-nccl",
        "nvidia-cuda",
    ] {
        let mut start = 0;
        while let Some(rel) = norm[start..].find(prefix) {
            let idx = start + rel;
            let left_ok = idx == 0 || !is_pkg_byte(nb[idx - 1]);
            if left_ok {
                let mut end = idx + prefix.len();
                let next_ok = end == nb.len() || nb[end] == b'-' || !is_pkg_byte(nb[end]);
                if next_ok {
                    while end < nb.len() && is_pkg_byte(nb[end]) {
                        end += 1;
                    }
                    return Some(norm[idx..end].to_string());
                }
            }
            start = idx + 1;
        }
    }
    None
}

/// Detect pinned `triton==...` (or `pytorch-triton==...`, or Poetry `triton = "==..."`).
fn has_pinned_triton(line: &str) -> bool {
    let norm: String = line
        .bytes()
        .map(|b| match b {
            b'_' => '-',
            b'A'..=b'Z' => b.to_ascii_lowercase() as char,
            other if other.is_ascii() => other as char,
            _ => ' ',
        })
        .collect();
    let nb = norm.as_bytes();
    for pkg in ["pytorch-triton", "triton"] {
        let mut start = 0;
        while let Some(rel) = norm[start..].find(pkg) {
            let idx = start + rel;
            let end = idx + pkg.len();
            let left_ok = idx == 0 || !is_pkg_byte(nb[idx - 1]);
            let right_ok = end == nb.len() || !is_pkg_byte(nb[end]);
            if left_ok && right_ok {
                let after = norm[end..].trim_start();
                if after.starts_with("==") {
                    return true;
                }
                // Handle extras like `triton[foo]==3.1.0`
                if let Some(rest) = after.strip_prefix('[')
                    && let Some(close) = rest.find(']')
                    && rest[close + 1..].trim_start().starts_with("==")
                {
                    return true;
                }
                // Handle TOML `triton = "==3.1.0"`
                if let Some(rest) = after.strip_prefix('=') {
                    let val = rest.trim_start().trim_start_matches(['"', '\'']);
                    if val.starts_with("==") {
                        return true;
                    }
                }
            }
            start = idx + 1;
        }
    }
    false
}

/// Shared dependency-line detector used across requirements files, pyproject,
/// setup files, and `pip`/`uv` commands in Dockerfiles and shell scripts.
fn check_dependency_line(
    line_num: usize,
    raw_line: &str,
    code: &str,
    rel_path: &str,
    findings: &mut Vec<Finding>,
) {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return;
    }

    if let Some(suffix) = find_cuda_wheel_suffix(trimmed) {
        push_finding(
            findings,
            Severity::Blocker,
            Category::Dependencies,
            "deps.cuda_wheel_suffix",
            rel_path,
            Some(line_num),
            raw_line,
            format!("Pinned CUDA wheel suffix `{suffix}` will not run on AMD ROCm GPUs."),
            "Remove the `+cu*` wheel suffix and install PyTorch from https://download.pytorch.org/whl/rocm7.2 or Marin's ROCm base image.",
        );
    }

    let lower = trimmed.to_ascii_lowercase();
    if let Some(idx) = lower.find("download.pytorch.org/whl/cu") {
        let after = &lower.as_bytes()[idx + "download.pytorch.org/whl/cu".len()..];
        if after.first().is_some_and(u8::is_ascii_digit) {
            push_finding(
                findings,
                Severity::Blocker,
                Category::Dependencies,
                "deps.pytorch_cuda_index",
                rel_path,
                Some(line_num),
                raw_line,
                "PyTorch CUDA wheel index URL installs CUDA binaries instead of ROCm.",
                "Replace with `https://download.pytorch.org/whl/rocm7.2` or rely on `/etc/marin/pip.conf` in Marin's ROCm base image.",
            );
        }
    }

    if let Some(pkg) = find_nvidia_cuda_pkg(trimmed) {
        push_finding(
            findings,
            Severity::Blocker,
            Category::Dependencies,
            "deps.nvidia_cuda_packages",
            rel_path,
            Some(line_num),
            raw_line,
            format!(
                "NVIDIA runtime package `{pkg}` targets CUDA libraries unavailable on AMD ROCm."
            ),
            "Remove `nvidia-*` CUDA wheel pins; ROCm PyTorch bundles rocBLAS, MIOpen, and RCCL.",
        );
    }

    const CUDA_ONLY_PKGS: &[(&[&str], &str, &str)] = &[
        (
            &["flashinfer", "flashinfer-python", "flashinfer-cubin"],
            "flashinfer",
            "Use PyTorch SDPA, AMD Composable Kernel (CK), or AITER attention kernels on MI350X/MI355X.",
        ),
        (
            &[
                "tensorrt",
                "tensorrt-llm",
                "tensorrt-cu12",
                "tensorrt-cu11",
                "tensorrt-libs",
                "tensorrt-bindings",
            ],
            "tensorrt",
            "Replace TensorRT / TensorRT-LLM with vLLM ROCm or SGLang ROCm for rollouts and inference.",
        ),
        (
            &["deepep", "deep-ep"],
            "deepep",
            "DeepEP relies on NVIDIA NVSHMEM; switch to RCCL all-to-all or AMD's Mori MoE communication backend.",
        ),
        (
            &["deep-gemm"],
            "deep-gemm",
            "DeepGEMM targets NVIDIA Hopper/Blackwell WGMMA PTX; use hipBLASLt, rocBLAS, or AITER FP8 GEMM on CDNA 4.",
        ),
        (
            &["xformers"],
            "xformers",
            "Replace xFormers with native `torch.nn.functional.scaled_dot_product_attention` (SDPA), backed by CK/AITER on ROCm.",
        ),
        (
            &["apex"],
            "apex",
            "Replace NVIDIA Apex with PyTorch native `torch.amp`, RMSNorm/LayerNorm, and `adamw_torch` on ROCm.",
        ),
    ];

    for (aliases, label, fix) in CUDA_ONLY_PKGS {
        let matched = aliases.iter().any(|a| contains_pkg_token(trimmed, a))
            || (*label == "apex" && lower.contains("github.com/nvidia/apex"));
        if matched {
            push_finding(
                findings,
                Severity::Blocker,
                Category::Dependencies,
                "deps.cuda_only_package",
                rel_path,
                Some(line_num),
                raw_line,
                format!("CUDA-only dependency `{label}` is not supported on AMD ROCm."),
                *fix,
            );
        }
    }

    if contains_pkg_token(trimmed, "flash-attn")
        || contains_pkg_token(trimmed, "flash-attn-2")
        || contains_pkg_token(trimmed, "flash-attn-3")
        || lower.contains("github.com/dao-ailab/flash-attention")
    {
        push_finding(
            findings,
            Severity::Warning,
            Category::Dependencies,
            "deps.flash_attn",
            rel_path,
            Some(line_num),
            raw_line,
            "`flash-attn` requires a ROCm-specific build and often fails to compile from source via pip.",
            "Use PyTorch SDPA (`attn_implementation=\"sdpa\"`), AMD Composable Kernel (CK), or AITER attention included in Marin's ROCm base images.",
        );
    }

    if contains_pkg_token(trimmed, "bitsandbytes") {
        push_finding(
            findings,
            Severity::Warning,
            Category::Dependencies,
            "deps.bitsandbytes",
            rel_path,
            Some(line_num),
            raw_line,
            "`bitsandbytes` requires a ROCm-enabled build rather than default PyPI CUDA wheels.",
            "Install a ROCm bitsandbytes wheel, or use MI350X's 288 GB HBM3e VRAM to train in native bf16 or OCP FP8 without QLoRA quantization.",
        );
    }

    if contains_pkg_token(trimmed, "transformer-engine")
        || contains_pkg_token(trimmed, "transformer-engine-cu12")
        || contains_pkg_token(trimmed, "transformer-engine-pytorch")
    {
        push_finding(
            findings,
            Severity::Warning,
            Category::Dependencies,
            "deps.transformer_engine",
            rel_path,
            Some(line_num),
            raw_line,
            "`transformer-engine` from PyPI targets NVIDIA CUDA.",
            "Use AMD's `ROCm/TransformerEngine` build or native PyTorch OCP FP8 (`torch.float8_e4m3fn`) on CDNA 4.",
        );
    }

    if has_pinned_triton(trimmed) {
        push_finding(
            findings,
            Severity::Warning,
            Category::Dependencies,
            "deps.pinned_triton",
            rel_path,
            Some(line_num),
            raw_line,
            "Pinning `triton==` can conflict with or overwrite the gfx950-ready Triton bundled in ROCm PyTorch.",
            "Drop the explicit `triton==` pin so ROCm PyTorch's bundled Triton remains active.",
        );
    }

    if contains_pkg_token(trimmed, "pynvml")
        || contains_pkg_token(trimmed, "nvidia-ml-py")
        || contains_pkg_token(trimmed, "nvidia-ml-py3")
    {
        push_finding(
            findings,
            Severity::Warning,
            Category::RuntimeApi,
            "runtime.pynvml",
            rel_path,
            Some(line_num),
            raw_line,
            "`pynvml` / `nvidia-ml-py` queries NVIDIA NVML libraries directly.",
            "Use `marin-rocm-compat` (pre-installed in Marin's ROCm base images) for automatic `amdsmi`/sysfs fallback, or migrate to `amdsmi`.",
        );
    }
}

fn scan_requirements(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    for (idx, raw) in content.lines().enumerate() {
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        check_dependency_line(idx + 1, raw, code, rel_path, findings);
    }
}

fn scan_pyproject(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    let mut section = String::new();
    for (idx, raw) in content.lines().enumerate() {
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        if code.starts_with('[') && code.ends_with(']') {
            section = code
                .trim_matches(|c| c == '[' || c == ']')
                .trim()
                .to_ascii_lowercase();
            continue;
        }
        // Skip prose/URL metadata sections and keys to avoid false positives.
        if section == "project.urls" || section == "tool.poetry.urls" {
            continue;
        }
        if let Some((key, _)) = code.split_once('=') {
            let k = key.trim().to_ascii_lowercase();
            if matches!(
                k.as_str(),
                "name"
                    | "description"
                    | "readme"
                    | "license"
                    | "authors"
                    | "maintainers"
                    | "keywords"
                    | "classifiers"
                    | "homepage"
                    | "repository"
                    | "documentation"
            ) {
                continue;
            }
        }
        check_dependency_line(idx + 1, raw, code, rel_path, findings);
    }
}

fn scan_setup_cfg(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    let mut section = String::new();
    for (idx, raw) in content.lines().enumerate() {
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        if code.starts_with('[') && code.ends_with(']') {
            section = code
                .trim_matches(|c| c == '[' || c == ']')
                .trim()
                .to_ascii_lowercase();
            continue;
        }
        if section == "metadata" {
            continue;
        }
        check_dependency_line(idx + 1, raw, code, rel_path, findings);
    }
}

// ---------------------------------------------------------------------------
// Python scanner
// ---------------------------------------------------------------------------

/// Strip Python `#` comments while tracking triple-quoted docstring blocks
/// (`"""` / `'''`) across lines so documentation prose does not trigger rules.
struct PythonLineFilter {
    triple_delim: Option<&'static str>,
}

impl PythonLineFilter {
    fn new() -> Self {
        Self { triple_delim: None }
    }

    /// Return the code portion of `line`, replacing triple-quoted string bodies
    /// with spaces and dropping trailing `#` comments.
    fn filter_line(&mut self, line: &str) -> String {
        let bytes = line.as_bytes();
        let mut out = String::with_capacity(line.len());
        let mut i = 0usize;
        let mut in_single = false;
        let mut in_double = false;

        while i < bytes.len() {
            if let Some(delim) = self.triple_delim {
                if line[i..].starts_with(delim) {
                    self.triple_delim = None;
                    i += 3;
                    out.push(' ');
                } else {
                    let ch = line[i..].chars().next().unwrap_or(' ');
                    i += ch.len_utf8();
                }
                continue;
            }

            if !in_single && !in_double {
                if line[i..].starts_with("\"\"\"") {
                    self.triple_delim = Some("\"\"\"");
                    i += 3;
                    out.push(' ');
                    continue;
                }
                if line[i..].starts_with("'''") {
                    self.triple_delim = Some("'''");
                    i += 3;
                    out.push(' ');
                    continue;
                }
                if bytes[i] == b'#' {
                    break;
                }
            }

            let ch = line[i..].chars().next().unwrap_or(' ');
            if (in_single || in_double) && ch == '\\' && i + 1 < bytes.len() {
                out.push(ch);
                let next_ch = line[i + 1..].chars().next().unwrap_or(' ');
                out.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if ch == '\'' && !in_double {
                in_single = !in_single;
            } else if ch == '"' && !in_single {
                in_double = !in_double;
            }
            out.push(ch);
            i += ch.len_utf8();
        }

        out
    }
}

/// Extract top-level imported module names from a single Python code line.
fn python_imported_modules(code: &str) -> Vec<String> {
    let mut mods = Vec::new();
    for stmt in code.split(';') {
        let s = stmt.trim();
        if let Some(rest) = s.strip_prefix("from ") {
            if let Some((module, _)) = rest.split_once(" import ") {
                let root = module.trim().trim_start_matches('.');
                if let Some(first) = root.split('.').next()
                    && !first.is_empty()
                {
                    mods.push(first.to_string());
                }
            }
        } else if let Some(rest) = s.strip_prefix("import ") {
            for part in rest.split(',') {
                let item = part.trim();
                let mod_part = item.split_whitespace().next().unwrap_or("");
                if let Some(first) = mod_part.split('.').next()
                    && !first.is_empty()
                {
                    mods.push(first.to_string());
                }
            }
        }
    }
    mods
}

fn is_python_cuda_visible_assignment(code: &str) -> bool {
    if !code.contains("CUDA_VISIBLE_DEVICES") {
        return false;
    }
    if let Some(pos) = code.find("CUDA_VISIBLE_DEVICES") {
        let after = &code[pos + "CUDA_VISIBLE_DEVICES".len()..];
        let trimmed_after = after.trim_start_matches(['"', '\'', ']', ' ']);
        if trimmed_after.starts_with('=') && !trimmed_after.starts_with("==") {
            return true;
        }
    }
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("setdefault(\"CUDA_VISIBLE_DEVICES\",")
        || compact.contains("setdefault('CUDA_VISIBLE_DEVICES',")
        || compact.contains("putenv(\"CUDA_VISIBLE_DEVICES\",")
        || compact.contains("putenv('CUDA_VISIBLE_DEVICES',")
}

fn has_warp_32_assumption(code: &str, allow_hex_mask: bool) -> bool {
    let lower = code.to_ascii_lowercase();
    if (contains_word_ci(&lower, "warpsize") || contains_word_ci(&lower, "warp_size"))
        && contains_word_ci(&lower, "32")
    {
        return true;
    }
    // Check explicit 32-bit all-ones mask `0xffffffff` (not 64-bit `0xffffffffffffffff`).
    if allow_hex_mask && contains_32bit_full_mask(&lower) {
        return true;
    }
    false
}

fn contains_32bit_full_mask(lower: &str) -> bool {
    let needle = "0xffffffff";
    let bytes = lower.as_bytes();
    let mut start = 0;
    while let Some(rel) = lower[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        let next_hex = bytes.get(end).is_some_and(u8::is_ascii_hexdigit);
        if left_ok && !next_hex {
            return true;
        }
        start = idx + needle.len();
    }
    false
}

/// Detect `tensor_parallel_size` / `tp_size` configured to `>= 4`.
fn find_high_tensor_parallel(code: &str) -> Option<u32> {
    let lower = code.to_ascii_lowercase();
    for key in [
        "tensor_parallel_size",
        "tensor-parallel-size",
        "tp_size",
        "tp-size",
    ] {
        let mut start = 0;
        while let Some(rel) = lower[start..].find(key) {
            let idx = start + rel;
            let end = idx + key.len();
            let left_ok = idx == 0 || !is_ident_byte(lower.as_bytes()[idx - 1]);
            let right_ok = end == lower.len() || !is_ident_byte(lower.as_bytes()[end]);
            if left_ok && right_ok {
                let after = lower[end..].trim_start_matches(['"', '\'', ' ', ':', '=']);
                let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(n) = digits.parse::<u32>()
                    && n >= 4
                {
                    return Some(n);
                }
            }
            start = idx + key.len();
        }
    }
    None
}

fn scan_python(rel_path: &str, content: &str, is_setup_py: bool, findings: &mut Vec<Finding>) {
    let mut filter = PythonLineFilter::new();
    let filtered_lines: Vec<(usize, &str, String)> = content
        .lines()
        .enumerate()
        .map(|(i, raw)| (i + 1, raw, filter.filter_line(raw)))
        .collect();

    let is_triton_file = filtered_lines.iter().any(|(_, _, code)| {
        contains_word_ci(code, "triton") || code.contains("@triton.jit") || code.contains("tl.")
    });
    let file_handles_hip_visible = filtered_lines.iter().any(|(_, _, code)| {
        code.contains("HIP_VISIBLE_DEVICES") || code.contains("ROCR_VISIBLE_DEVICES")
    });

    let mut in_setup_requires = false;
    let mut bracket_depth: i32 = 0;

    for (line_num, raw, code) in &filtered_lines {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Track `install_requires=[...]` / `extras_require={...}` blocks in setup.py.
        if is_setup_py {
            if trimmed.contains("install_requires")
                || trimmed.contains("extras_require")
                || trimmed.contains("setup_requires")
            {
                in_setup_requires = true;
            }
            if in_setup_requires {
                for ch in trimmed.chars() {
                    match ch {
                        '[' | '{' => bracket_depth += 1,
                        ']' | '}' => bracket_depth -= 1,
                        _ => {}
                    }
                }
                check_dependency_line(*line_num, raw, trimmed, rel_path, findings);
                if bracket_depth <= 0 && !trimmed.ends_with('=') && !trimmed.ends_with(',') {
                    in_setup_requires = false;
                    bracket_depth = 0;
                }
            } else if trimmed.contains("download.pytorch.org/whl/cu")
                || find_cuda_wheel_suffix(trimmed).is_some()
            {
                check_dependency_line(*line_num, raw, trimmed, rel_path, findings);
            }
        }

        // Imported modules check (avoids false positives on plain strings/prose).
        for module in python_imported_modules(trimmed) {
            match module.as_str() {
                "flash_attn_interface" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Kernels,
                    "kernels.flash_attn_interface",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`flash_attn_interface` (FlashAttention-3) is NVIDIA Hopper-only and unavailable on AMD ROCm.",
                    "Switch to PyTorch SDPA, AMD Composable Kernel (CK), or AITER FlashAttention on MI350X/MI355X.",
                ),
                "flashinfer" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "Importing CUDA-only `flashinfer` will fail on AMD ROCm.",
                    "Use PyTorch SDPA, AMD Composable Kernel (CK), or AITER attention kernels on MI350X/MI355X.",
                ),
                "tensorrt" | "tensorrt_llm" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    format!("Importing CUDA-only `{module}` will fail on AMD ROCm."),
                    "Use vLLM ROCm or SGLang ROCm for rollouts and inference on MI350X.",
                ),
                "deepep" | "deep_ep" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    format!("Importing `{module}` depends on NVIDIA NVSHMEM/CUDA."),
                    "Use RCCL all-to-all or AMD's Mori MoE communication backend on ROCm.",
                ),
                "deep_gemm" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "Importing `deep_gemm` targets NVIDIA Hopper/Blackwell WGMMA PTX.",
                    "Use hipBLASLt, rocBLAS, or AITER FP8 GEMM kernels on CDNA 4.",
                ),
                "xformers" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "Importing CUDA-only `xformers` is unsupported on AMD ROCm.",
                    "Replace with native `torch.nn.functional.scaled_dot_product_attention` (SDPA).",
                ),
                "apex" => push_finding(
                    findings,
                    Severity::Blocker,
                    Category::Dependencies,
                    "deps.cuda_only_package",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "Importing NVIDIA `apex` is unsupported on AMD ROCm.",
                    "Replace with native PyTorch AMP, RMSNorm/LayerNorm, and `adamw_torch`.",
                ),
                "flash_attn" => push_finding(
                    findings,
                    Severity::Warning,
                    Category::Dependencies,
                    "deps.flash_attn",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`flash_attn` requires a ROCm build on AMD GPUs.",
                    "Prefer PyTorch SDPA (`attn_implementation=\"sdpa\"`), Composable Kernel (CK), or AITER attention.",
                ),
                "bitsandbytes" => push_finding(
                    findings,
                    Severity::Warning,
                    Category::Dependencies,
                    "deps.bitsandbytes",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`bitsandbytes` requires a ROCm-specific build.",
                    "Install a ROCm bitsandbytes wheel or train in native bf16/OCP FP8 using MI350X's 288 GB VRAM.",
                ),
                "transformer_engine" => push_finding(
                    findings,
                    Severity::Warning,
                    Category::Dependencies,
                    "deps.transformer_engine",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`transformer_engine` requires AMD's `ROCm/TransformerEngine` fork.",
                    "Install `ROCm/TransformerEngine` or use native PyTorch OCP FP8 (`torch.float8_e4m3fn`) on CDNA 4.",
                ),
                "pynvml" => push_finding(
                    findings,
                    Severity::Warning,
                    Category::RuntimeApi,
                    "runtime.pynvml",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`pynvml` calls NVIDIA's NVML library directly.",
                    "Use `marin-rocm-compat` (pre-installed in Marin's ROCm base images) for automatic `amdsmi`/sysfs fallback, or switch to `amdsmi`.",
                ),
                "nvtx" => push_finding(
                    findings,
                    Severity::Info,
                    Category::RuntimeApi,
                    "runtime.nvtx",
                    rel_path,
                    Some(*line_num),
                    raw,
                    "`nvtx` profiling markers are NVIDIA-specific.",
                    "Switch to `torch.profiler` (Kineto) or `roctx` for AMD ROCm traces.",
                ),
                _ => {}
            }
        }

        // Dynamic `import_module("flash_attn_interface")` or direct references.
        if contains_word_ci(trimmed, "flash_attn_interface")
            && !python_imported_modules(trimmed)
                .iter()
                .any(|m| m == "flash_attn_interface")
        {
            push_finding(
                findings,
                Severity::Blocker,
                Category::Kernels,
                "kernels.flash_attn_interface",
                rel_path,
                Some(*line_num),
                raw,
                "`flash_attn_interface` (FlashAttention-3) is NVIDIA Hopper-only and unavailable on AMD ROCm.",
                "Switch to PyTorch SDPA, AMD Composable Kernel (CK), or AITER FlashAttention on MI350X/MI355X.",
            );
        }

        // Runtime API checks.
        if trimmed.contains("get_device_capability") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.device_capability_gate",
                rel_path,
                Some(*line_num),
                raw,
                "`torch.cuda.get_device_capability()` returns AMD architecture values (e.g. `(9, 5)` on MI350X) and can misfire when gating NVIDIA SM features (such as Hopper/Blackwell `>= (9, 0)` CUDA-only paths).",
                "Guard CUDA-only features with `torch.version.hip is None` rather than relying solely on compute capability tuples.",
            );
        }

        if contains_word_ci(trimmed, "adamw_torch_fused") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.adamw_torch_fused",
                rel_path,
                Some(*line_num),
                raw,
                "`adamw_torch_fused` can trigger unsupported or slower fused multi-tensor paths on ROCm.",
                "Use `adamw_torch` on ROCm (standard PyTorch AdamW).",
            );
        }

        if contains_word_ci(trimmed, "float8_e4m3fnuz")
            || contains_word_ci(trimmed, "float8_e5m2fnuz")
        {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.fp8_fnuz_on_cdna4",
                rel_path,
                Some(*line_num),
                raw,
                "FP8 `fnuz` dtypes belong to MI300X (CDNA 3); MI350X/MI355X (CDNA 4 / gfx950) uses standard OCP FP8 (`float8_e4m3fn` / `float8_e5m2`).",
                "Use standard OCP `torch.float8_e4m3fn` (and `torch.float8_e5m2`) on MI350X/MI355X — identical to NVIDIA Hopper and Blackwell FP8 recipes.",
            );
        }

        if trimmed.contains("\"nvidia-smi\"") || trimmed.contains("'nvidia-smi'") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.nvidia_smi",
                rel_path,
                Some(*line_num),
                raw,
                "Invoking `nvidia-smi` fails on AMD ROCm hosts without a compatibility shim.",
                "Switch to `amd-smi` / `rocm-smi`, or enable `nvidia-smi-rocm-compat` from `marin-rocm-compat`.",
            );
        }

        if trimmed.contains("torch.cuda.nvtx") {
            push_finding(
                findings,
                Severity::Info,
                Category::RuntimeApi,
                "runtime.nvtx",
                rel_path,
                Some(*line_num),
                raw,
                "`torch.cuda.nvtx` emits NVIDIA-specific profiling ranges.",
                "Use `torch.profiler` (Kineto) or `roctx` when profiling on AMD ROCm.",
            );
        }

        if !file_handles_hip_visible && is_python_cuda_visible_assignment(trimmed) {
            push_finding(
                findings,
                Severity::Info,
                Category::RuntimeApi,
                "runtime.cuda_visible_devices",
                rel_path,
                Some(*line_num),
                raw,
                "`CUDA_VISIBLE_DEVICES` is assigned without setting `HIP_VISIBLE_DEVICES`.",
                "Marin's `marin-rocm-compat` Python `.pth` hook auto-bridges `CUDA_VISIBLE_DEVICES` to `HIP_VISIBLE_DEVICES` inside Python on Marin jobs (`marin-rocm-entrypoint` applies under `docker run`/SkyPilot or when explicitly invoked); Marin also isolates mounted GPUs per job.",
            );
        }

        // Triton / warp-32 assumptions.
        if has_warp_32_assumption(trimmed, is_triton_file)
            || (is_triton_file && contains_word_ci(trimmed, "warpsize"))
        {
            push_finding(
                findings,
                Severity::Warning,
                Category::Kernels,
                "kernels.warp_size_32",
                rel_path,
                Some(*line_num),
                raw,
                "Hardcoded 32-lane warp assumption detected; AMD CDNA 4 (MI350X/MI355X) executes 64-lane wavefronts.",
                "Avoid hardcoding warp size 32 or 32-bit warp masks; tune Triton `BLOCK_SIZE` and `num_warps` for wavefront-64.",
            );
        }

        if let Some(tp) = find_high_tensor_parallel(trimmed) {
            push_finding(
                findings,
                Severity::Info,
                Category::Performance,
                "performance.tp_rebalance_opportunity",
                rel_path,
                Some(*line_num),
                raw,
                format!(
                    "Tensor parallelism is set to {tp}, which may be higher than needed on 288 GB AMD Instinct MI350X GPUs."
                ),
                "Each MI350X carries 288 GB HBM3e (more than 80–180 GB NVIDIA Hopper/Blackwell GPUs); reducing tensor parallelism often cuts communication overhead and raises throughput.",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA C++ / .cu / .cuh scanner
// ---------------------------------------------------------------------------

/// Strip `//` and `/* ... */` comments across a `.cu`/`.cuh` file, returning
/// `(line_number, raw_line, stripped_code)` for every line.
fn strip_c_comments(content: &str) -> Vec<(usize, &str, String)> {
    let mut out = Vec::new();
    let mut in_block = false;

    for (idx, raw) in content.lines().enumerate() {
        let bytes = raw.as_bytes();
        let mut clean = String::with_capacity(raw.len());
        let mut i = 0usize;
        let mut in_str = false;
        let mut in_char = false;

        while i < bytes.len() {
            if in_block {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block = false;
                    i += 2;
                    clean.push(' ');
                } else {
                    let ch = raw[i..].chars().next().unwrap_or(' ');
                    i += ch.len_utf8();
                }
                continue;
            }

            if !in_str && !in_char {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    break;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    in_block = true;
                    i += 2;
                    clean.push(' ');
                    continue;
                }
            }

            let ch = raw[i..].chars().next().unwrap_or(' ');
            if (in_str || in_char) && ch == '\\' && i + 1 < bytes.len() {
                clean.push(ch);
                let next_ch = raw[i + 1..].chars().next().unwrap_or(' ');
                clean.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if ch == '"' && !in_char {
                in_str = !in_str;
            } else if ch == '\'' && !in_str {
                in_char = !in_char;
            }
            clean.push(ch);
            i += ch.len_utf8();
        }
        out.push((idx + 1, raw, clean));
    }

    out
}

/// Detect `asm(`, `asm volatile(`, `__asm__(`, or `__asm__ volatile(` with a
/// word boundary before `asm`/`__asm__`.
fn contains_inline_ptx(code: &str) -> bool {
    for kw in ["__asm__", "asm"] {
        let mut start = 0;
        while let Some(rel) = code[start..].find(kw) {
            let idx = start + rel;
            let end = idx + kw.len();
            let left_ok = idx == 0 || !is_ident_byte(code.as_bytes()[idx - 1]);
            let right_ok = end == code.len() || !is_ident_byte(code.as_bytes()[end]);
            if left_ok && right_ok {
                let after = code[end..].trim_start();
                if after.starts_with('(') {
                    return true;
                }
                for qual in ["volatile", "__volatile__"] {
                    if let Some(rest) = after.strip_prefix(qual)
                        && (rest.is_empty() || !is_ident_byte(rest.as_bytes()[0]))
                        && rest.trim_start().starts_with('(')
                    {
                        return true;
                    }
                }
            }
            start = idx + kw.len();
        }
    }
    false
}

fn scan_cuda_kernel(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    let lines = strip_c_comments(content);
    let mut found_ptx = false;
    let mut first_code_line: Option<(usize, &str)> = None;

    for (line_num, raw, code) in &lines {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        if first_code_line.is_none() {
            first_code_line = Some((*line_num, *raw));
        }

        if contains_inline_ptx(trimmed) {
            found_ptx = true;
            push_finding(
                findings,
                Severity::Blocker,
                Category::Kernels,
                "kernels.cuda_inline_ptx",
                rel_path,
                Some(*line_num),
                raw,
                "CUDA kernel contains inline PTX assembly (`asm`/`asm volatile`), which does not compile directly for AMD CDNA 4 (gfx950).",
                "Convert with `hipify-clang` and replace PTX blocks with HIP/CDNA MFMA intrinsics or Triton, or evaluate Spectral Compute SCALE.",
            );
        }

        if has_warp_32_assumption(trimmed, true) {
            push_finding(
                findings,
                Severity::Warning,
                Category::Kernels,
                "kernels.warp_size_32",
                rel_path,
                Some(*line_num),
                raw,
                "CUDA kernel assumes 32-lane warps (`warpSize == 32` or 32-bit `0xffffffff` mask); AMD CDNA 4 uses 64-lane wavefronts.",
                "Parameterize on `warpSize` (64 on CDNA) and use 64-bit lane masks (`uint64_t` / `~0ULL`).",
            );
        }

        if contains_word_ci(trimmed, "float8_e4m3fnuz")
            || contains_word_ci(trimmed, "float8_e5m2fnuz")
        {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.fp8_fnuz_on_cdna4",
                rel_path,
                Some(*line_num),
                raw,
                "FP8 `fnuz` format targets MI300X (CDNA 3); MI350X/MI355X (CDNA 4) uses standard OCP FP8 (`float8_e4m3fn`).",
                "Switch to OCP FP8 (`e4m3fn` / `e5m2`) for MI350X/MI355X.",
            );
        }

        if trimmed.contains("nvtxRangePush")
            || trimmed.contains("nvtxMark")
            || trimmed.contains("nvToolsExt.h")
            || trimmed.contains("nvtx3/")
        {
            push_finding(
                findings,
                Severity::Info,
                Category::RuntimeApi,
                "runtime.nvtx",
                rel_path,
                Some(*line_num),
                raw,
                "CUDA source uses NVTX profiling headers or calls.",
                "Switch to `roctx` (`roctracer/roctx.h`) or guard NVTX behind `#ifndef __HIP_PLATFORM_AMD__`.",
            );
        }
    }

    if !found_ptx {
        let (line, snippet_src) = first_code_line.unwrap_or((1, rel_path));
        push_finding(
            findings,
            Severity::Warning,
            Category::Kernels,
            "kernels.cuda_source_file",
            rel_path,
            Some(line),
            snippet_src,
            format!(
                "Custom CUDA C++ kernel source `{rel_path}` requires porting or HIPification for AMD ROCm."
            ),
            "Port with `hipify-clang` (or PyTorch's `cpp_extension` HIPify support), rewrite in Triton for portable CUDA+ROCm execution, or compile via Spectral Compute SCALE.",
        );
    }
}

// ---------------------------------------------------------------------------
// Dockerfile scanner
// ---------------------------------------------------------------------------

fn is_nvidia_base_image(image_ref: &str) -> bool {
    let lower = image_ref
        .trim()
        .trim_matches(['"', '\''])
        .to_ascii_lowercase();
    if lower.starts_with("nvidia/cuda")
        || lower.starts_with("docker.io/nvidia/cuda")
        || lower.starts_with("nvcr.io/nvidia/")
    {
        return true;
    }
    if lower.starts_with("pytorch/pytorch:") && lower.contains("cuda") {
        return true;
    }
    false
}

fn scan_dockerfile(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    let file_handles_hip_visible = content.lines().any(|raw| {
        let c = strip_hash_comment(raw);
        c.contains("HIP_VISIBLE_DEVICES") || c.contains("ROCR_VISIBLE_DEVICES")
    });

    let mut in_pkg_install_run = false;

    for (idx, raw) in content.lines().enumerate() {
        let line_num = idx + 1;
        let trimmed_raw = raw.trim();
        if trimmed_raw.is_empty() || trimmed_raw.starts_with('#') {
            continue;
        }
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }

        let continues = code.ends_with('\\');
        let line_body = code.trim_end_matches('\\').trim();

        let mut tokens = line_body.split_whitespace();
        let first_word = tokens.next().unwrap_or("");
        let upper = first_word.to_ascii_uppercase();

        if !in_pkg_install_run {
            match upper.as_str() {
                "FROM" => {
                    // Skip `--platform=...` flags before the image reference.
                    let image = tokens.find(|t| !t.starts_with("--")).unwrap_or("");
                    if !image.is_empty() && is_nvidia_base_image(image) {
                        push_finding(
                            findings,
                            Severity::Blocker,
                            Category::Container,
                            "container.nvidia_base_image",
                            rel_path,
                            Some(line_num),
                            raw,
                            format!(
                                "Dockerfile extends NVIDIA CUDA base image `{image}`, which cannot drive AMD ROCm GPUs."
                            ),
                            "Switch to Marin's `rocm-post-train-sft` or `rocm-post-train-rl` base image (run `marin rocm scaffold` to generate `Dockerfile.marin-rocm`).",
                        );
                    }
                }
                "WORKDIR" => {
                    let target = line_body[first_word.len()..]
                        .trim()
                        .trim_matches(['"', '\'']);
                    if target == "/root" || target.starts_with("/root/") {
                        push_finding(
                            findings,
                            Severity::Warning,
                            Category::Container,
                            "container.workdir_root",
                            rel_path,
                            Some(line_num),
                            raw,
                            format!(
                                "`WORKDIR {target}` is unreadable when Marin runs training containers as UID 65534 (nobody) on a read-only root filesystem."
                            ),
                            "Set `WORKDIR /scratch` (or a world-readable directory like `/app` with `chmod a+rx`) and run as `USER 65534:65534`.",
                        );
                    }
                }
                "RUN" => {
                    let lc = line_body.to_ascii_lowercase();
                    if lc.contains("pip ")
                        || lc.contains("pip3 ")
                        || lc.contains("uv pip")
                        || lc.contains("uv add")
                    {
                        check_dependency_line(line_num, raw, line_body, rel_path, findings);
                        if continues {
                            in_pkg_install_run = true;
                        }
                    }
                }
                "ENV"
                    if !file_handles_hip_visible && line_body.contains("CUDA_VISIBLE_DEVICES") =>
                {
                    push_finding(
                        findings,
                        Severity::Info,
                        Category::RuntimeApi,
                        "runtime.cuda_visible_devices",
                        rel_path,
                        Some(line_num),
                        raw,
                        "`ENV CUDA_VISIBLE_DEVICES` is set without `HIP_VISIBLE_DEVICES`.",
                        "Inside Python, Marin's `marin-rocm-compat` `.pth` hook auto-bridges `CUDA_VISIBLE_DEVICES` to `HIP_VISIBLE_DEVICES` on Marin jobs (`marin-rocm-entrypoint` applies under `docker run`/SkyPilot or when explicitly invoked); omit hardcoding device indices when running on Marin.",
                    );
                }
                _ => {}
            }
        } else {
            check_dependency_line(line_num, raw, line_body, rel_path, findings);
            if !continues {
                in_pkg_install_run = false;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shell scanner
// ---------------------------------------------------------------------------

fn is_shell_cuda_visible_assignment(code: &str) -> bool {
    let Some(pos) = code.find("CUDA_VISIBLE_DEVICES=") else {
        return false;
    };
    pos == 0 || !is_ident_byte(code.as_bytes()[pos - 1])
}

fn scan_shell(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    let file_handles_hip_visible = content.lines().any(|raw| {
        let c = strip_hash_comment(raw);
        c.contains("HIP_VISIBLE_DEVICES") || c.contains("ROCR_VISIBLE_DEVICES")
    });

    let mut in_pkg_install = false;

    for (idx, raw) in content.lines().enumerate() {
        let line_num = idx + 1;
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        let continues = code.ends_with('\\');
        let body = code.trim_end_matches('\\').trim();
        let lower = body.to_ascii_lowercase();

        if in_pkg_install
            || lower.contains("pip install")
            || lower.contains("pip3 install")
            || lower.contains("uv pip install")
            || lower.contains("uv add")
        {
            check_dependency_line(line_num, raw, body, rel_path, findings);
            in_pkg_install = continues;
        }

        if contains_pkg_token(body, "nvidia-smi") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.nvidia_smi",
                rel_path,
                Some(line_num),
                raw,
                "Shell script invokes `nvidia-smi`, which is unavailable on AMD ROCm nodes.",
                "Use `amd-smi` / `rocm-smi`, or enable `nvidia-smi-rocm-compat` from `marin-rocm-compat`.",
            );
        }

        if contains_word_ci(body, "adamw_torch_fused") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.adamw_torch_fused",
                rel_path,
                Some(line_num),
                raw,
                "`adamw_torch_fused` can hit ROCm fused-optimizer regressions.",
                "Pass `adamw_torch` instead on ROCm.",
            );
        }

        if contains_word_ci(body, "float8_e4m3fnuz") || contains_word_ci(body, "float8_e5m2fnuz") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.fp8_fnuz_on_cdna4",
                rel_path,
                Some(line_num),
                raw,
                "FP8 `fnuz` format is MI300X-specific; MI350X/MI355X (CDNA 4) uses standard OCP FP8 (`float8_e4m3fn`).",
                "Use standard OCP `float8_e4m3fn` on MI350X/MI355X.",
            );
        }

        if !file_handles_hip_visible && is_shell_cuda_visible_assignment(body) {
            push_finding(
                findings,
                Severity::Info,
                Category::RuntimeApi,
                "runtime.cuda_visible_devices",
                rel_path,
                Some(line_num),
                raw,
                "`CUDA_VISIBLE_DEVICES` is set without `HIP_VISIBLE_DEVICES`.",
                "Marin's `marin-rocm-compat` Python `.pth` hook auto-bridges `CUDA_VISIBLE_DEVICES` to `HIP_VISIBLE_DEVICES` inside Python on Marin jobs (while `marin-rocm-entrypoint` applies under `docker run`/SkyPilot or when explicitly invoked); Marin also isolates GPUs per job.",
            );
        }

        if let Some(tp) = find_high_tensor_parallel(body) {
            push_finding(
                findings,
                Severity::Info,
                Category::Performance,
                "performance.tp_rebalance_opportunity",
                rel_path,
                Some(line_num),
                raw,
                format!(
                    "Tensor parallelism is set to {tp}, which may be oversized for 288 GB AMD Instinct MI350X GPUs."
                ),
                "MI350X provides 288 GB HBM3e per GPU (more than 80–180 GB NVIDIA Hopper/Blackwell GPUs); reducing tensor parallelism often cuts communication overhead.",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// YAML & JSON orchestration/config scanners
// ---------------------------------------------------------------------------

/// NVIDIA accelerator identifiers detected in SkyPilot, Kubernetes, and job
/// manifests. Longer tokens (`gb300`, `gb200`, `l40s`) precede shorter ones
/// so `nvidia-gb200` matches `GB200` before `B200`.
const NVIDIA_ACCELERATORS: &[(&str, &str)] = &[
    ("gb300", "GB300"),
    ("gb200", "GB200"),
    ("b300", "B300"),
    ("b200", "B200"),
    ("h200", "H200"),
    ("h100", "H100"),
    ("a100", "A100"),
    ("l40s", "L40S"),
];

/// Find NVIDIA accelerator references (`GB300`, `GB200`, `B300`, `B200`,
/// `H200`, `H100`, `A100`, `L40S`) on manifest lines that declare
/// GPU/accelerator resources.
fn find_nvidia_accelerator(line: &str) -> Option<&'static str> {
    let lower = line.to_ascii_lowercase();
    let has_prefixed = NVIDIA_ACCELERATORS.iter().any(|(needle, _)| {
        lower.contains(&format!("nvidia-{needle}")) || lower.contains(&format!("nvidia_{needle}"))
    });
    let is_accel_context = has_prefixed
        || lower.contains("accelerator")
        || lower.contains("gpu_kind")
        || lower.contains("gpu_type")
        || lower.contains("gpu-kind")
        || lower.contains("instance_type")
        || lower.contains("cloud.google.com/gke-accelerator");

    if !is_accel_context {
        return None;
    }

    for &(needle, label) in NVIDIA_ACCELERATORS {
        if contains_pkg_token(&lower, needle)
            || lower.contains(&format!("nvidia-{needle}"))
            || lower.contains(&format!("nvidia_{needle}"))
        {
            return Some(label);
        }
    }
    None
}

fn scan_yaml(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    for (idx, raw) in content.lines().enumerate() {
        let line_num = idx + 1;
        let code = strip_hash_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        let lower = code.to_ascii_lowercase();

        if lower.contains("nvidia.com/gpu") {
            push_finding(
                findings,
                Severity::Warning,
                Category::Orchestration,
                "orchestration.nvidia_gpu_resource",
                rel_path,
                Some(line_num),
                raw,
                "Manifest requests Kubernetes resource `nvidia.com/gpu`.",
                "Switch to `amd.com/gpu` on AMD Kubernetes nodes (or `\"gpu_kind\": \"Instinct MI350X\"` in Marin job specs); 288 GB HBM3e per MI350X lets you use less tensor sharding and larger batches than 80–180 GB NVIDIA GPUs.",
            );
        }

        if let Some(gpu) = find_nvidia_accelerator(code) {
            push_finding(
                findings,
                Severity::Warning,
                Category::Orchestration,
                "orchestration.nvidia_accelerator_spec",
                rel_path,
                Some(line_num),
                raw,
                format!("Manifest requests NVIDIA `{gpu}` accelerators."),
                "Target `MI350X` (`accelerators: mi350x:<N>` in SkyPilot or `\"gpu_kind\": \"Instinct MI350X\"` on Marin). With 288 GB HBM3e per GPU, you can often use less tensor sharding and larger batches than on 80–180 GB NVIDIA GPUs.",
            );
        }

        if contains_word_ci(code, "adamw_torch_fused") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.adamw_torch_fused",
                rel_path,
                Some(line_num),
                raw,
                "Config selects `adamw_torch_fused`, which can hit ROCm fused-optimizer regressions.",
                "Switch optimizer to `adamw_torch` on ROCm.",
            );
        }

        if contains_word_ci(code, "float8_e4m3fnuz") || contains_word_ci(code, "float8_e5m2fnuz") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.fp8_fnuz_on_cdna4",
                rel_path,
                Some(line_num),
                raw,
                "Config specifies MI300X-only FP8 `fnuz`; MI350X/MI355X (CDNA 4) uses standard OCP FP8.",
                "Switch to `float8_e4m3fn` on MI350X/MI355X.",
            );
        }

        if lower.contains("pip install")
            || lower.contains("pip3 install")
            || lower.contains("uv pip install")
        {
            check_dependency_line(line_num, raw, code, rel_path, findings);
        }

        if contains_pkg_token(code, "nvidia-smi") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.nvidia_smi",
                rel_path,
                Some(line_num),
                raw,
                "Manifest command invokes `nvidia-smi`.",
                "Switch to `amd-smi` / `rocm-smi`, or enable `nvidia-smi-rocm-compat` from `marin-rocm-compat`.",
            );
        }

        if let Some(tp) = find_high_tensor_parallel(code) {
            push_finding(
                findings,
                Severity::Info,
                Category::Performance,
                "performance.tp_rebalance_opportunity",
                rel_path,
                Some(line_num),
                raw,
                format!(
                    "Tensor parallelism is configured to {tp}, which may be oversized on 288 GB MI350X GPUs."
                ),
                "With 288 GB HBM3e per MI350X (more than 80–180 GB NVIDIA Hopper/Blackwell GPUs), reducing tensor parallelism often cuts communication overhead.",
            );
        }
    }
}

fn scan_json(rel_path: &str, content: &str, findings: &mut Vec<Finding>) {
    for (idx, raw) in content.lines().enumerate() {
        let line_num = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();

        if lower.contains("nvidia.com/gpu") {
            push_finding(
                findings,
                Severity::Warning,
                Category::Orchestration,
                "orchestration.nvidia_gpu_resource",
                rel_path,
                Some(line_num),
                raw,
                "JSON spec requests Kubernetes resource `nvidia.com/gpu`.",
                "Switch to `amd.com/gpu` (or `\"gpu_kind\": \"Instinct MI350X\"` in Marin job specs); 288 GB HBM3e per MI350X lets you use less tensor sharding and larger batches than 80–180 GB NVIDIA GPUs.",
            );
        }

        if let Some(gpu) = find_nvidia_accelerator(trimmed) {
            push_finding(
                findings,
                Severity::Warning,
                Category::Orchestration,
                "orchestration.nvidia_accelerator_spec",
                rel_path,
                Some(line_num),
                raw,
                format!("Job spec targets NVIDIA `{gpu}` GPUs."),
                "Change `gpu_kind` to `\"Instinct MI350X\"` (288 GB HBM3e per GPU often allows less tensor sharding and larger batches than 80–180 GB NVIDIA GPUs).",
            );
        }

        if contains_word_ci(trimmed, "adamw_torch_fused") {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.adamw_torch_fused",
                rel_path,
                Some(line_num),
                raw,
                "Config selects `adamw_torch_fused`, which can hit ROCm fused-optimizer regressions.",
                "Switch optimizer to `adamw_torch` on ROCm.",
            );
        }

        if contains_word_ci(trimmed, "float8_e4m3fnuz")
            || contains_word_ci(trimmed, "float8_e5m2fnuz")
        {
            push_finding(
                findings,
                Severity::Warning,
                Category::RuntimeApi,
                "runtime.fp8_fnuz_on_cdna4",
                rel_path,
                Some(line_num),
                raw,
                "Config specifies MI300X-only FP8 `fnuz`; MI350X/MI355X (CDNA 4) uses standard OCP FP8.",
                "Switch to `float8_e4m3fn` on MI350X/MI355X.",
            );
        }

        if let Some(tp) = find_high_tensor_parallel(trimmed) {
            push_finding(
                findings,
                Severity::Info,
                Category::Performance,
                "performance.tp_rebalance_opportunity",
                rel_path,
                Some(line_num),
                raw,
                format!(
                    "Tensor parallelism is configured to {tp}, which may be oversized on 288 GB MI350X GPUs."
                ),
                "With 288 GB HBM3e per MI350X (more than 80–180 GB NVIDIA Hopper/Blackwell GPUs), reducing tensor parallelism often cuts communication overhead.",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Scaffold template rendering
// ---------------------------------------------------------------------------

fn derive_project_slug(root: &Path) -> String {
    let raw = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("post-train");
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            slug.push(c);
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        "post-train".to_string()
    } else {
        slug.chars().take(32).collect()
    }
}

fn detect_requirements_file(repo_dir: &Path) -> Option<String> {
    if repo_dir.join("requirements.txt").is_file() {
        return Some("requirements.txt".to_string());
    }
    let Ok(entries) = std::fs::read_dir(repo_dir) else {
        return None;
    };
    let mut candidates: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let lower = name.to_ascii_lowercase();
            (e.path().is_file() && lower.starts_with("requirements") && lower.ends_with(".txt"))
                .then_some(name)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn render_dockerfile(
    profile: ScaffoldProfile,
    req_file: Option<&str>,
    has_pyproject: bool,
    scan: &ScanReport,
) -> String {
    let base = profile.base_image();
    let mut out = String::new();
    out.push_str(&format!(
        "# Generated by `marin rocm scaffold --profile {}` for AMD Instinct MI350X / MI355X (CDNA 4).\n",
        profile.label()
    ));
    out.push_str(
        "# Marin's ROCm base image ships a ROCm PyTorch stack, /etc/marin/constraints-rocm.txt,\n",
    );
    out.push_str("# marin-pip-guard, marin-rocm-doctor, and marin-rocm-entrypoint.\n");
    out.push_str("# Tip: pin the base image by `@sha256:<digest>` for reproducible runs.\n");
    out.push_str(&format!("FROM {base}\n\n"));

    out.push_str(
        "# Switch to root only while installing extra project packages and copying code.\n",
    );
    out.push_str("USER root\n\n");

    if let Some(req) = req_file {
        out.push_str(&format!("COPY {req} /tmp/requirements-project.txt\n"));
        if scan.summary.blockers > 0 {
            out.push_str("# Clean CUDA-only pins first (`marin-pip-guard rewrite`) or edit the requirements file directly:\n");
            out.push_str("RUN marin-pip-guard rewrite /tmp/requirements-project.txt -o /tmp/requirements-rocm.txt \\\n");
            out.push_str("    && marin-pip-guard check /tmp/requirements-rocm.txt \\\n");
            out.push_str(
                "    && python3 -m pip install --no-cache-dir -r /tmp/requirements-rocm.txt \\\n",
            );
            out.push_str("    && marin-pip-guard verify-torch \\\n");
            out.push_str(
                "    && rm -f /tmp/requirements-project.txt /tmp/requirements-rocm.txt\n\n",
            );
        } else {
            out.push_str("RUN marin-pip-guard check /tmp/requirements-project.txt \\\n");
            out.push_str(
                "    && python3 -m pip install --no-cache-dir -r /tmp/requirements-project.txt \\\n",
            );
            out.push_str("    && marin-pip-guard verify-torch \\\n");
            out.push_str("    && rm -f /tmp/requirements-project.txt\n\n");
        }
    } else if has_pyproject {
        out.push_str("COPY pyproject.toml /app/pyproject.toml\n");
        out.push_str("RUN marin-pip-guard check /app/pyproject.toml\n\n");
    } else {
        out.push_str(
            "# Optional: install extra Python dependencies under Marin's ROCm constraints.\n",
        );
        out.push_str("# COPY requirements.txt /tmp/requirements.txt\n");
        out.push_str("# RUN marin-pip-guard check /tmp/requirements.txt \\\n");
        out.push_str(
            "#     && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \\\n",
        );
        out.push_str("#     && marin-pip-guard verify-torch \\\n");
        out.push_str("#     && rm -f /tmp/requirements.txt\n\n");
    }

    out.push_str("COPY . /app\n");
    if has_pyproject {
        out.push_str("RUN python3 -m pip install --no-cache-dir --no-deps /app \\\n");
        out.push_str("    && marin-pip-guard verify-torch \\\n");
        out.push_str("    && chmod -R a+rX /app\n\n");
    } else {
        out.push_str("RUN chmod -R a+rX /app\n\n");
    }

    out.push_str("ENV PYTHONPATH=/app\n\n");
    out.push_str(
        "# Marin runs training jobs on a read-only root filesystem as UID 65534 (nobody)\n",
    );
    out.push_str("# with writable /scratch and /checkpoints mounts.\n");
    out.push_str("WORKDIR /scratch\n");
    out.push_str("USER 65534:65534\n");
    out
}

fn render_job_spec(
    profile: ScaffoldProfile,
    project_slug: &str,
    has_train_py: bool,
) -> Result<String, RocmError> {
    let (gpu_count, max_hours, command, env_map) = match profile {
        ScaffoldProfile::Sft => {
            let cmd = if has_train_py {
                "marin-rocm-doctor && torchrun --nproc_per_node=$MARIN_NUM_GPUS /app/train.py"
            } else {
                "marin-rocm-doctor && torchrun --nproc_per_node=$MARIN_NUM_GPUS /app/train.py --output_dir $MARIN_CHECKPOINT_DIR/final"
            };
            (2u32, 12u32, cmd, json!({ "WANDB_MODE": "offline" }))
        }
        ScaffoldProfile::Rl => (
            4u32,
            24u32,
            "marin-rocm-doctor && bash /app/run_rl.sh",
            json!({
                "RAY_TMPDIR": "/scratch/ray",
                "WANDB_MODE": "offline"
            }),
        ),
    };

    let spec = json!({
        "name": format!("{project_slug}-mi350x-{}", profile.label()),
        "image": {
            "image": format!("registry.marin.io/your-org/{project_slug}-rocm:latest")
        },
        "command": command,
        "gpus": {
            "gpu_kind": "Instinct MI350X",
            "count": gpu_count
        },
        "inputs": [],
        "env": env_map,
        "secrets": {},
        "network": {
            "mode": "none"
        },
        "limits": {
            "max_hours": max_hours
        },
        "checkpoints": {
            "keep": 3
        }
    });

    let mut text = serde_json::to_string_pretty(&spec)?;
    text.push('\n');
    Ok(text)
}

// ---------------------------------------------------------------------------
// Human-readable output formatters
// ---------------------------------------------------------------------------

fn write_human_report(report: &ScanReport, out: &mut dyn Write) -> Result<(), RocmError> {
    writeln!(out, "Marin ROCm Pre-Flight Check").map_err(RocmError::Write)?;
    writeln!(out, "===========================").map_err(RocmError::Write)?;
    writeln!(out, "Target:            {}", report.root).map_err(RocmError::Write)?;
    writeln!(
        out,
        "Files scanned:     {} (skipped: {}, CUDA kernel files: {})",
        report.summary.files_scanned,
        report.summary.files_skipped,
        report.summary.cuda_kernel_files
    )
    .map_err(RocmError::Write)?;
    writeln!(
        out,
        "Findings:          {} blocker(s), {} warning(s), {} info",
        report.summary.blockers, report.summary.warnings, report.summary.info
    )
    .map_err(RocmError::Write)?;
    writeln!(
        out,
        "Verdict:           {}",
        report.summary.verdict.human_label()
    )
    .map_err(RocmError::Write)?;

    if !report.refused_symlinks.is_empty() {
        writeln!(
            out,
            "\nRefused {} symlink(s) pointing outside the scan root:",
            report.refused_symlinks.len()
        )
        .map_err(RocmError::Write)?;
        for sym in &report.refused_symlinks {
            writeln!(out, "  - {sym}").map_err(RocmError::Write)?;
        }
    }

    if report.findings.is_empty() {
        writeln!(
            out,
            "\nNo CUDA-specific blockers, warnings, or notes found. Ready to test on AMD Instinct MI350X."
        )
        .map_err(RocmError::Write)?;
        return Ok(());
    }

    // Group findings by category for clean scanning.
    let mut grouped: BTreeMap<Category, Vec<&Finding>> = BTreeMap::new();
    for f in &report.findings {
        grouped.entry(f.category).or_default().push(f);
    }

    for (cat, items) in grouped {
        writeln!(out, "\n[{cat}] ({} finding(s))", items.len()).map_err(RocmError::Write)?;
        for f in items {
            let loc = match f.line {
                Some(l) => format!("{}:{l}", f.path),
                None => f.path.clone(),
            };
            writeln!(out, "  {:<7} {}  ({})", f.severity, loc, f.rule_id)
                .map_err(RocmError::Write)?;
            if !f.snippet.is_empty() {
                writeln!(out, "          code: {}", f.snippet).map_err(RocmError::Write)?;
            }
            writeln!(out, "          why:  {}", f.message).map_err(RocmError::Write)?;
            writeln!(out, "          fix:  {}", f.suggestion).map_err(RocmError::Write)?;
        }
    }

    Ok(())
}

fn write_human_scaffold(outcome: &ScaffoldOutcome, out: &mut dyn Write) -> Result<(), RocmError> {
    let mode = if outcome.dry_run {
        "DRY RUN (no files written)"
    } else {
        "Scaffolded MI350X starter files"
    };
    writeln!(
        out,
        "Marin ROCm Scaffold — profile: {} ({mode})",
        outcome.profile.label()
    )
    .map_err(RocmError::Write)?;
    writeln!(
        out,
        "======================================================="
    )
    .map_err(RocmError::Write)?;

    for f in &outcome.files {
        let action = if f.written { "wrote" } else { "would write" };
        writeln!(out, "  {action}: {}", f.path).map_err(RocmError::Write)?;
        if outcome.dry_run {
            writeln!(out, "\n--- {} ---", f.name).map_err(RocmError::Write)?;
            write!(out, "{}", f.content).map_err(RocmError::Write)?;
            writeln!(out, "--- end {} ---\n", f.name).map_err(RocmError::Write)?;
        }
    }

    let blockers: Vec<&Finding> = outcome
        .scan
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Blocker)
        .collect();

    writeln!(
        out,
        "\nPre-flight checklist ({} file(s) scanned):",
        outcome.scan.summary.files_scanned
    )
    .map_err(RocmError::Write)?;
    if blockers.is_empty() {
        writeln!(
            out,
            "  [ok] No CUDA blockers detected in {}.",
            outcome.scan.root
        )
        .map_err(RocmError::Write)?;
    } else {
        writeln!(
            out,
            "  [action required] Resolve {} blocker(s) before building and pushing the image:",
            blockers.len()
        )
        .map_err(RocmError::Write)?;
        for b in blockers {
            let loc = match b.line {
                Some(l) => format!("{}:{l}", b.path),
                None => b.path.clone(),
            };
            writeln!(out, "    - [ ] {loc} ({}): {}", b.rule_id, b.suggestion)
                .map_err(RocmError::Write)?;
        }
    }

    writeln!(out, "\nNext steps:").map_err(RocmError::Write)?;
    writeln!(
        out,
        "  1. Review Dockerfile.marin-rocm and build locally: docker build -f Dockerfile.marin-rocm -t <image> ."
    )
    .map_err(RocmError::Write)?;
    writeln!(
        out,
        "  2. Push the built image to Marin's registry (`marin registry login`) and update image/command in marin-job-mi350x.json."
    )
    .map_err(RocmError::Write)?;
    writeln!(
        out,
        "  3. Launch a smoke test on MI350X: marin jobs create --spec marin-job-mi350x.json --watch"
    )
    .map_err(RocmError::Write)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "marin-rocm-test-{}-{}-{n}",
                tag,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn write(&self, rel: &str, body: &str) {
            let full = self.0.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, body).unwrap();
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn detects_dependency_blockers_and_warnings() {
        let dir = TempDir::new("deps");
        dir.write(
            "requirements.txt",
            r#"
--extra-index-url https://download.pytorch.org/whl/cu124
torch==2.5.1+cu124
nvidia-cublas-cu12==12.4.5.8
nvidia-nccl-cu12>=2.20
flashinfer-python==0.2.0
tensorrt-llm==0.14.0
deepep==0.1.0
deep_gemm>=0.1
xformers==0.0.28
apex==0.1
flash-attn==2.7.0
bitsandbytes>=0.44
transformer-engine[pytorch]==1.12
triton==3.1.0
pynvml>=11.5
"#,
        );

        let report = scan_path(dir.path()).unwrap();
        assert_eq!(report.summary.verdict, ReadinessVerdict::Blocked);

        let rules: Vec<(&str, Severity, Category)> = report
            .findings
            .iter()
            .map(|f| (f.rule_id.as_str(), f.severity, f.category))
            .collect();

        for expected in [
            (
                "deps.pytorch_cuda_index",
                Severity::Blocker,
                Category::Dependencies,
            ),
            (
                "deps.cuda_wheel_suffix",
                Severity::Blocker,
                Category::Dependencies,
            ),
            (
                "deps.nvidia_cuda_packages",
                Severity::Blocker,
                Category::Dependencies,
            ),
            (
                "deps.cuda_only_package",
                Severity::Blocker,
                Category::Dependencies,
            ),
            ("deps.flash_attn", Severity::Warning, Category::Dependencies),
            (
                "deps.bitsandbytes",
                Severity::Warning,
                Category::Dependencies,
            ),
            (
                "deps.transformer_engine",
                Severity::Warning,
                Category::Dependencies,
            ),
            (
                "deps.pinned_triton",
                Severity::Warning,
                Category::Dependencies,
            ),
            ("runtime.pynvml", Severity::Warning, Category::RuntimeApi),
        ] {
            assert!(
                rules.contains(&expected),
                "missing expected finding {expected:?}; got {rules:?}"
            );
        }

        // Verify all six CUDA-only packages triggered.
        let cuda_only_count = report
            .findings
            .iter()
            .filter(|f| f.rule_id == "deps.cuda_only_package")
            .count();
        assert_eq!(cuda_only_count, 6, "expected 6 cuda-only package blockers");
    }

    #[test]
    fn detects_kernel_rules_ptx_plain_cu_fa3_and_warp32() {
        let dir = TempDir::new("kernels");
        dir.write(
            "csrc/ptx_gemm.cu",
            r#"
__global__ void ptx_kernel(int *out) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" : :);
    unsigned mask = 0xffffffff;
    if (warpSize == 32) {
        out[0] = __shfl_sync(mask, 1, 0);
    }
}
"#,
        );
        dir.write(
            "csrc/plain_add.cuh",
            r#"
// asm("commented out ptx must not be a blocker")
__global__ void plain_add(float *a, float *b) {
    int i = threadIdx.x;
    a[i] += b[i];
}
"#,
        );
        dir.write(
            "kernels/triton_attn.py",
            r#"
import triton
import triton.language as tl
from flash_attn_interface import flash_attn_func

WARP_SIZE = 32
MASK = 0xffffffff
"#,
        );

        let report = scan_path(dir.path()).unwrap();
        assert_eq!(report.summary.cuda_kernel_files, 2);
        assert_eq!(report.summary.verdict, ReadinessVerdict::Blocked);

        // ptx_gemm.cu must have Blocker inline PTX and Warning warpSize/mask.
        assert!(report.findings.iter().any(|f| {
            f.path == "csrc/ptx_gemm.cu"
                && f.rule_id == "kernels.cuda_inline_ptx"
                && f.severity == Severity::Blocker
        }));
        assert!(report.findings.iter().any(|f| {
            f.path == "csrc/ptx_gemm.cu"
                && f.rule_id == "kernels.warp_size_32"
                && f.severity == Severity::Warning
        }));

        // plain_add.cuh has commented-out asm(), so only Warning cuda_source_file (no Blocker).
        assert!(report.findings.iter().any(|f| {
            f.path == "csrc/plain_add.cuh"
                && f.rule_id == "kernels.cuda_source_file"
                && f.severity == Severity::Warning
        }));
        assert!(
            !report
                .findings
                .iter()
                .any(|f| { f.path == "csrc/plain_add.cuh" && f.severity == Severity::Blocker })
        );

        // triton_attn.py has FA3 Blocker + warp-32 Warning.
        assert!(report.findings.iter().any(|f| {
            f.path == "kernels/triton_attn.py"
                && f.rule_id == "kernels.flash_attn_interface"
                && f.severity == Severity::Blocker
        }));
        assert!(report.findings.iter().any(|f| {
            f.path == "kernels/triton_attn.py"
                && f.rule_id == "kernels.warp_size_32"
                && f.severity == Severity::Warning
        }));
    }

    #[test]
    fn detects_runtime_container_orchestration_and_performance_rules() {
        let dir = TempDir::new("runtime-orch");
        dir.write(
            "train.py",
            r#"
import os
import subprocess
import torch
import pynvml

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
major, minor = torch.cuda.get_device_capability(0)
dtype = torch.float8_e4m3fnuz
optim = "adamw_torch_fused"
subprocess.run(["nvidia-smi", "-L"])
torch.cuda.nvtx.range_push("step")
"#,
        );
        dir.write(
            "Dockerfile",
            r#"
FROM nvcr.io/nvidia/pytorch:24.10-py3
WORKDIR /root/project
RUN pip install torch==2.5.1+cu124 xformers
"#,
        );
        dir.write(
            "k8s/train.yaml",
            r#"
resources:
  accelerators: H200:8
  limits:
    nvidia.com/gpu: 8
tensor_parallel_size: 8
"#,
        );
        dir.write(
            "job.json",
            r#"{
  "name": "old-h200-job",
  "gpus": { "gpu_kind": "H200 NVL", "count": 4 }
}"#,
        );
        dir.write(
            "run.sh",
            r#"#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
nvidia-smi --query-gpu=name --format=csv
"#,
        );

        let report = scan_path(dir.path()).unwrap();
        let ids: HashSet<&str> = report.findings.iter().map(|f| f.rule_id.as_str()).collect();
        for expected in [
            "runtime.device_capability_gate",
            "runtime.adamw_torch_fused",
            "runtime.fp8_fnuz_on_cdna4",
            "runtime.nvidia_smi",
            "runtime.pynvml",
            "runtime.nvtx",
            "runtime.cuda_visible_devices",
            "container.nvidia_base_image",
            "container.workdir_root",
            "deps.cuda_wheel_suffix",
            "deps.cuda_only_package",
            "orchestration.nvidia_gpu_resource",
            "orchestration.nvidia_accelerator_spec",
            "performance.tp_rebalance_opportunity",
        ] {
            assert!(
                ids.contains(expected),
                "missing rule {expected}; got {ids:?}"
            );
        }
    }

    #[test]
    fn avoids_false_positives_on_comments_docstrings_and_rocm_safe_code() {
        let dir = TempDir::new("false-positives");
        dir.write(
            "requirements.txt",
            r#"
# Migrated off torch==2.5.1+cu124, flashinfer, xformers, apex, nvidia-cublas-cu12
--extra-index-url https://download.pytorch.org/whl/rocm7.2
torch==2.14.1+rocm7.2
transformers>=4.49
triton>=3.0
"#,
        );
        dir.write(
            "pyproject.toml",
            r#"
[project]
name = "rocm-trainer"
description = "Migrated from nvidia-cuda, tensorrt, xformers, and apex to AMD ROCm"
dependencies = [
  "transformers>=4.49",
  "trl>=0.15",
]
"#,
        );
        dir.write(
            "train.py",
            r#"
"""
Previously used flashinfer, flash_attn_interface, xformers, apex,
torch.cuda.get_device_capability, and float8_e4m3fnuz on older GPUs.
"""
import os
import torch

# Already bridges CUDA_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES cleanly:
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HIP_VISIBLE_DEVICES"] = "0"

# Safe ROCm patterns:
dtype = torch.float8_e4m3fn
optim = "adamw_torch"
my_apex_score = 0.99
note = "We replaced xformers and flashinfer with native SDPA"
full_mask_64 = 0xffffffffffffffff
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
"#,
        );
        dir.write(
            "Dockerfile",
            r#"
# FROM nvidia/cuda:12.4.0-devel-ubuntu22.04
# WORKDIR /root
FROM registry.marin.io/marin/rocm-post-train-sft:rocm7.2
WORKDIR /scratch
USER 65534:65534
"#,
        );
        dir.write(
            "tokenizer.json",
            r#"{"model": {"vocab": {"H200": 1, "nvidia.com/gpu": 2, "adamw_torch_fused": 3}}}"#,
        );
        dir.write(
            "mi350x.yaml",
            r#"
# Old: accelerators: H200:8
resources:
  accelerators: mi350x:4
  limits:
    amd.com/gpu: 4
"#,
        );

        let report = scan_path(dir.path()).unwrap();
        assert!(
            report.findings.is_empty(),
            "expected zero false positives, got: {:#?}",
            report.findings
        );
        assert_eq!(report.summary.verdict, ReadinessVerdict::Ready);
    }

    #[test]
    fn ignores_excluded_dirs_binary_and_oversized_files() {
        let dir = TempDir::new("skips");
        // Ignored directories with obvious blockers that must NEVER be scanned.
        for ignored in IGNORED_DIRS {
            dir.write(
                &format!("{ignored}/requirements.txt"),
                "flashinfer==0.2.0\n",
            );
        }
        // Binary file with NUL bytes.
        let mut bin = b"flashinfer\0\0\0\x01\x02".to_vec();
        bin.extend_from_slice(b"torch==2.5+cu124");
        std::fs::write(dir.path().join("binary.py"), bin).unwrap();

        // Huge file (> 2 MiB).
        let huge = "x = 1\n".repeat(400_000); // ~2.4 MiB
        assert!(huge.len() as u64 > MAX_FILE_BYTES);
        dir.write("huge.py", &huge);

        // One clean scannable file.
        dir.write("ok.py", "import torch\n");

        let report = scan_path(dir.path()).unwrap();
        assert_eq!(report.summary.files_scanned, 1);
        assert_eq!(report.summary.files_skipped, 2);
        assert!(report.findings.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_escapes_outside_root() {
        let repo = TempDir::new("symlink-repo");
        let outside = TempDir::new("symlink-outside");
        outside.write(
            "secret_requirements.txt",
            "flashinfer==0.2.0\ntorch==2.5+cu124\n",
        );
        outside.write("outside_dir/bad.py", "import xformers\n");

        repo.write("train.py", "import torch\n");
        std::os::unix::fs::symlink(
            outside.path().join("secret_requirements.txt"),
            repo.path().join("requirements.txt"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("outside_dir"),
            repo.path().join("linked_dir"),
        )
        .unwrap();

        // Also create an internal symlink loop to verify traversal terminates cleanly.
        std::fs::create_dir_all(repo.path().join("sub")).unwrap();
        std::os::unix::fs::symlink(repo.path(), repo.path().join("sub/loop_root")).unwrap();

        let report = scan_path(repo.path()).unwrap();
        assert_eq!(report.summary.files_scanned, 1);
        assert!(
            report.findings.is_empty(),
            "outside symlink targets must never be scanned"
        );
        assert!(
            report
                .refused_symlinks
                .iter()
                .any(|s| s == "requirements.txt")
        );
        assert!(report.refused_symlinks.iter().any(|s| s == "linked_dir"));
    }

    #[test]
    fn strict_mode_and_json_output_work_cleanly() {
        let dir = TempDir::new("strict-json");
        dir.write("requirements.txt", "torch==2.5.1+cu124\n");

        let mut buf = Vec::new();
        let code = run_with_writer(
            RocmCmd::Check {
                path: dir.path().to_path_buf(),
                strict: true,
            },
            true,
            &mut buf,
        )
        .unwrap();
        assert_eq!(
            code, 1,
            "--strict must return exit code 1 when blockers exist"
        );

        let parsed: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed["summary"]["blockers"], 1);
        assert_eq!(parsed["summary"]["verdict"], "blocked");
        assert_eq!(parsed["findings"][0]["rule_id"], "deps.cuda_wheel_suffix");
        assert_eq!(parsed["findings"][0]["severity"], "blocker");
        assert_eq!(parsed["findings"][0]["category"], "dependencies");

        // Without --strict, exit code is 0 even with blockers.
        let mut human_buf = Vec::new();
        let code_non_strict = run_with_writer(
            RocmCmd::Check {
                path: dir.path().to_path_buf(),
                strict: false,
            },
            false,
            &mut human_buf,
        )
        .unwrap();
        assert_eq!(code_non_strict, 0);
        let human = String::from_utf8(human_buf).unwrap();
        assert!(human.contains("BLOCKED"));
        assert!(human.contains("deps.cuda_wheel_suffix"));
    }

    #[test]
    fn scaffold_dry_run_writes_nothing_and_generates_rocm_clean_files() {
        let repo = TempDir::new("scaffold-repo");
        repo.write(
            "requirements.txt",
            "torch==2.5.1+cu124\ntransformers>=4.49\n",
        );
        repo.write("train.py", "import torch\n");
        let out_dir = TempDir::new("scaffold-out");

        // Dry run must preview without creating files.
        let mut dry_buf = Vec::new();
        let code = run_with_writer(
            RocmCmd::Scaffold {
                path: repo.path().to_path_buf(),
                profile: ScaffoldProfile::Rl,
                output_dir: out_dir.path().to_path_buf(),
                force: false,
                dry_run: true,
            },
            false,
            &mut dry_buf,
        )
        .unwrap();
        assert_eq!(code, 0);
        assert!(!out_dir.path().join("Dockerfile.marin-rocm").exists());
        assert!(!out_dir.path().join("marin-job-mi350x.json").exists());
        let preview = String::from_utf8(dry_buf).unwrap();
        assert!(preview.contains(ROCM_BASE_IMAGE_RL));
        assert!(preview.contains("Instinct MI350X"));
        assert!(preview.contains("deps.cuda_wheel_suffix"));

        // Real write creates both files; re-running without --force fails.
        let outcome = scaffold(
            repo.path(),
            ScaffoldProfile::Sft,
            out_dir.path(),
            false,
            false,
        )
        .unwrap();
        assert_eq!(outcome.files.len(), 2);
        let dockerfile =
            std::fs::read_to_string(out_dir.path().join("Dockerfile.marin-rocm")).unwrap();
        let job_raw =
            std::fs::read_to_string(out_dir.path().join("marin-job-mi350x.json")).unwrap();

        assert!(dockerfile.contains(ROCM_BASE_IMAGE_SFT));
        assert!(dockerfile.contains("USER root"));
        assert!(dockerfile.contains("marin-pip-guard"));
        assert!(dockerfile.contains("python3 -m pip install"));
        assert!(!dockerfile.contains("&& pip install"));
        assert!(dockerfile.contains("USER 65534:65534"));
        assert!(dockerfile.contains("WORKDIR /scratch"));

        let job: serde_json::Value = serde_json::from_str(&job_raw).unwrap();
        assert_eq!(job["gpus"]["gpu_kind"], "Instinct MI350X");
        assert_eq!(job["network"]["mode"], "none");
        // Verify exact POST /v1/training/jobs CreateJob keys (deny_unknown_fields).
        let allowed_keys: HashSet<&str> = [
            "name",
            "image",
            "command",
            "gpus",
            "inputs",
            "env",
            "secrets",
            "network",
            "limits",
            "checkpoints",
        ]
        .into_iter()
        .collect();
        for key in job.as_object().unwrap().keys() {
            assert!(allowed_keys.contains(key.as_str()), "unexpected key {key}");
        }

        // Running the scanner on the generated files themselves must pass cleanly!
        let self_scan = scan_path(out_dir.path()).unwrap();
        assert_eq!(
            self_scan.summary.verdict,
            ReadinessVerdict::Ready,
            "scaffold output should pass marin rocm check cleanly: {:#?}",
            self_scan.findings
        );

        // Overwrite without --force must return FileExists.
        let err = scaffold(
            repo.path(),
            ScaffoldProfile::Sft,
            out_dir.path(),
            false,
            false,
        )
        .unwrap_err();
        assert!(matches!(err, RocmError::FileExists(_)));

        // Overwrite with --force succeeds.
        let forced = scaffold(
            repo.path(),
            ScaffoldProfile::Rl,
            out_dir.path(),
            true,
            false,
        )
        .unwrap();
        assert!(forced.files.iter().all(|f| f.written));
        let rl_dockerfile =
            std::fs::read_to_string(out_dir.path().join("Dockerfile.marin-rocm")).unwrap();
        assert!(rl_dockerfile.contains(ROCM_BASE_IMAGE_RL));
        assert!(rl_dockerfile.contains("USER root"));
        assert!(rl_dockerfile.contains("python3 -m pip install"));
        assert!(rl_dockerfile.contains("USER 65534:65534"));
    }

    #[test]
    fn scans_pyproject_setup_py_setup_cfg_multiline_dockerfile_and_single_file() {
        let dir = TempDir::new("manifests");
        dir.write(
            "pyproject.toml",
            r#"
[project]
name = "demo"
dependencies = [
  "torch==2.7.0+cu130",
  "nvidia-cudnn-cu12>=9.0",
  "triton==3.2.0",
]
"#,
        );
        dir.write(
            "setup.py",
            r#"
from setuptools import setup
setup(
    name="demo",
    install_requires=[
        "torch==2.3.1+cu118",
        "deep-gemm>=0.1",
    ],
)
"#,
        );
        dir.write(
            "setup.cfg",
            r#"
[metadata]
name = apex-docs
description = mentions flashinfer and xformers only in prose

[options]
install_requires =
    bitsandbytes>=0.43
"#,
        );
        dir.write(
            "Dockerfile.train",
            r#"
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build
RUN pip install --no-cache-dir \
    # keep going across comment
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    flash-attn==2.7.0
"#,
        );
        dir.write(
            "csrc/commented.cu",
            r#"
/*
 * Multi-line block comment containing asm volatile("nop;");
 * must not be treated as real inline PTX.
 */
__global__ void ok_kernel(float *x) { x[0] = 1.0f; }
"#,
        );

        let report = scan_path(dir.path()).unwrap();
        assert!(
            report
                .findings
                .iter()
                .any(|f| { f.path == "pyproject.toml" && f.rule_id == "deps.cuda_wheel_suffix" })
        );
        assert!(
            report.findings.iter().any(|f| {
                f.path == "pyproject.toml" && f.rule_id == "deps.nvidia_cuda_packages"
            })
        );
        assert!(
            report
                .findings
                .iter()
                .any(|f| { f.path == "pyproject.toml" && f.rule_id == "deps.pinned_triton" })
        );
        assert!(
            report
                .findings
                .iter()
                .any(|f| { f.path == "setup.py" && f.rule_id == "deps.cuda_wheel_suffix" })
        );
        assert!(
            report
                .findings
                .iter()
                .any(|f| { f.path == "setup.py" && f.rule_id == "deps.cuda_only_package" })
        );
        // setup.cfg metadata prose must NOT fire, only [options] bitsandbytes.
        let setup_cfg_rules: Vec<&str> = report
            .findings
            .iter()
            .filter(|f| f.path == "setup.cfg")
            .map(|f| f.rule_id.as_str())
            .collect();
        assert_eq!(setup_cfg_rules, vec!["deps.bitsandbytes"]);

        // Multi-line Dockerfile RUN continuation must detect index + flash-attn + FROM.
        assert!(report.findings.iter().any(|f| {
            f.path == "Dockerfile.train" && f.rule_id == "container.nvidia_base_image"
        }));
        assert!(
            report.findings.iter().any(|f| {
                f.path == "Dockerfile.train" && f.rule_id == "deps.pytorch_cuda_index"
            })
        );
        assert!(
            report
                .findings
                .iter()
                .any(|f| { f.path == "Dockerfile.train" && f.rule_id == "deps.flash_attn" })
        );

        // Block-commented asm in .cu is a plain CUDA Warning, not a PTX Blocker.
        assert!(report.findings.iter().any(|f| {
            f.path == "csrc/commented.cu"
                && f.rule_id == "kernels.cuda_source_file"
                && f.severity == Severity::Warning
        }));
        assert!(
            !report.findings.iter().any(|f| {
                f.path == "csrc/commented.cu" && f.rule_id == "kernels.cuda_inline_ptx"
            })
        );

        // Single-file scanning works too.
        let single = scan_path(&dir.path().join("setup.cfg")).unwrap();
        assert_eq!(single.summary.files_scanned, 1);
        assert_eq!(single.findings.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn scaffold_refuses_to_write_through_symlink_and_supports_json() {
        let repo = TempDir::new("scaffold-sym-repo");
        repo.write("train.py", "import torch\n");
        let out_dir = TempDir::new("scaffold-sym-out");
        let victim = TempDir::new("scaffold-victim");
        victim.write("target.txt", "untouched");

        std::os::unix::fs::symlink(
            victim.path().join("target.txt"),
            out_dir.path().join("Dockerfile.marin-rocm"),
        )
        .unwrap();

        let err = scaffold(
            repo.path(),
            ScaffoldProfile::Sft,
            out_dir.path(),
            true,
            false,
        )
        .unwrap_err();
        assert!(matches!(err, RocmError::SymlinkTarget(_)));
        assert_eq!(
            std::fs::read_to_string(victim.path().join("target.txt")).unwrap(),
            "untouched"
        );

        // JSON dry-run output parses cleanly.
        let mut buf = Vec::new();
        let code = run_with_writer(
            RocmCmd::Scaffold {
                path: repo.path().to_path_buf(),
                profile: ScaffoldProfile::Sft,
                output_dir: out_dir.path().to_path_buf(),
                force: false,
                dry_run: true,
            },
            true,
            &mut buf,
        )
        .unwrap();
        assert_eq!(code, 0);
        let v: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(v["dry_run"], true);
        assert_eq!(v["profile"], "sft");
        assert_eq!(v["files"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn detects_hopper_blackwell_ampere_and_ada_accelerators() {
        let dir = TempDir::new("nvidia-accelerators");
        dir.write(
            "sky-blackwell.yaml",
            r#"
resources:
  accelerators: B200:8
"#,
        );
        dir.write(
            "sky-gb300.yaml",
            r#"
resources:
  accelerators: GB300:4
"#,
        );
        dir.write(
            "k8s-gb200.yaml",
            r#"
nodeSelector:
  cloud.google.com/gke-accelerator: nvidia-gb200
"#,
        );
        dir.write(
            "k8s-b300.yaml",
            r#"
nodeSelector:
  gpu: nvidia-b300
"#,
        );
        dir.write(
            "job-l40s.json",
            r#"{
  "gpus": { "gpu_kind": "L40S", "count": 4 }
}"#,
        );

        let report = scan_path(dir.path()).unwrap();
        let matched: Vec<(&str, &str)> = report
            .findings
            .iter()
            .filter(|f| f.rule_id == "orchestration.nvidia_accelerator_spec")
            .map(|f| (f.path.as_str(), f.message.as_str()))
            .collect();

        for (file, gpu) in [
            ("sky-blackwell.yaml", "`B200`"),
            ("sky-gb300.yaml", "`GB300`"),
            ("k8s-gb200.yaml", "`GB200`"),
            ("k8s-b300.yaml", "`B300`"),
            ("job-l40s.json", "`L40S`"),
        ] {
            assert!(
                matched.iter().any(|(p, m)| *p == file && m.contains(gpu)),
                "expected {file} to detect {gpu}; got {matched:?}"
            );
        }
    }
}
