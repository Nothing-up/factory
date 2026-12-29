//! Nothing Up Factory Desktop — cross-platform Tauri v2 shell (macOS Apple Silicon MLX,
//! Windows PC CUDA/PyTorch, and Linux).
//!
//! Instead of requiring desktop users to run terminal install scripts first, this shell:
//!   1. Generates a per-session random bearer token (passed via `NOTHINGUP_API_TOKEN` env var,
//!      never on CLI argv).
//!   2. Locates an existing `nothingup` engine (or local dev `.venv` in debug builds only, verified
//!      with `import nothingup`) and spawns `nothingup serve --local`.
//!   3. On a fresh Mac or Windows PC where `nothingup` is not yet installed, automatically bootstraps
//!      `uv`, Python 3.12, and the platform-appropriate accelerator (`mlx` + `mlx-lm` on Apple Silicon;
//!      `--torch-backend=auto` + `torch` + `peft` + `transformers` on NVIDIA CUDA; CPU fallback otherwise)
//!      in the background while streaming live setup progress into the desktop UI.
//!   4. Allocates the loopback port immediately before spawn (avoiding TOCTOU races across bootstrap),
//!      verifies readiness via HTTP `GET /api/factory/hardware` with `X-NothingUp-Token`, pipes engine
//!      `stderr` into the in-app log buffer, and gracefully terminates the sidecar on exit.

use serde::Serialize;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_LOG_LINES: usize = 40;
const HEALTHCHECK_TIMEOUT: Duration = Duration::from_secs(25);

#[derive(Clone, Serialize)]
pub struct EngineConnection {
    pub api_base: String,
    pub token: String,
    pub platform: String,
    pub arch: String,
    pub status: String,
    pub stage: String,
    pub progress: u8,
    pub logs: Vec<String>,
    pub engine_spawned: bool,
    pub engine_command: String,
    pub engine_error: Option<String>,
}

struct EngineState {
    port: Mutex<u16>,
    token: String,
    conn: Mutex<EngineConnection>,
    child: Mutex<Option<Child>>,
    bootstrapping: AtomicBool,
}

impl EngineState {
    fn current_port(&self) -> u16 {
        self.port.lock().map(|g| *g).unwrap_or(0)
    }

    fn set_port(&self, port: u16) {
        if let Ok(mut g) = self.port.lock() {
            *g = port;
        }
        if let Ok(mut g) = self.conn.lock() {
            g.api_base = format!("http://127.0.0.1:{port}");
        }
    }

    fn snapshot(&self) -> EngineConnection {
        let port = self.current_port();
        self.conn
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| EngineConnection {
                api_base: if port > 0 {
                    format!("http://127.0.0.1:{port}")
                } else {
                    String::new()
                },
                token: self.token.clone(),
                platform: env::consts::OS.to_string(),
                arch: env::consts::ARCH.to_string(),
                status: "error".to_string(),
                stage: "Internal state lock poisoned".to_string(),
                progress: 0,
                logs: Vec::new(),
                engine_spawned: false,
                engine_command: String::new(),
                engine_error: Some("Internal engine state unavailable".to_string()),
            })
    }

    fn set_stage(&self, status: &str, stage: impl Into<String>, progress: u8) {
        if let Ok(mut g) = self.conn.lock() {
            g.status = status.to_string();
            g.stage = stage.into();
            g.progress = progress;
            if status != "error" {
                g.engine_error = None;
            }
        }
    }

    fn push_log(&self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let redacted = redact_token(trimmed, &self.token);
        if let Ok(mut g) = self.conn.lock() {
            g.logs.push(redacted);
            if g.logs.len() > MAX_LOG_LINES {
                let overflow = g.logs.len() - MAX_LOG_LINES;
                g.logs.drain(0..overflow);
            }
        }
    }

    fn set_error(&self, stage: impl Into<String>, err: impl Into<String>) {
        if let Ok(mut g) = self.conn.lock() {
            g.status = "error".to_string();
            g.stage = stage.into();
            g.engine_spawned = false;
            g.engine_error = Some(redact_token(&err.into(), &self.token));
        }
    }
}

fn configure_background_cmd(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn pick_free_port() -> Result<u16, String> {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| format!("Could not bind an ephemeral loopback port: {e}"))
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("OS CSPRNG failed to generate session token");
    let mut hex = String::with_capacity(4 + 32);
    hex.push_str("nup-");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
}

fn redact_token(text: &str, token: &str) -> String {
    if token.is_empty() {
        return text.to_string();
    }
    text.replace(token, "[REDACTED]")
}

fn build_serve_args(port: u16) -> Vec<String> {
    vec![
        "serve".to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--local".to_string(),
    ]
}

fn format_command_preview(program: &str, args: &[String], token: &str) -> String {
    let raw = if args.is_empty() {
        program.to_string()
    } else {
        format!("{program} {}", args.join(" "))
    };
    redact_token(&raw, token)
}

fn is_valid_git_ref(git_ref: &str) -> bool {
    !git_ref.is_empty()
        && !git_ref.starts_with('-')
        && !git_ref.contains("..")
        && git_ref
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '/' | '-'))
}

fn enhanced_path() -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let base = env::var("PATH").unwrap_or_default();
    let mut extras: Vec<String> = Vec::new();
    if cfg!(target_os = "macos") {
        extras.push("/opt/homebrew/bin".to_string());
        extras.push("/usr/local/bin".to_string());
    }
    if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        if !home.is_empty() {
            if cfg!(windows) {
                extras.push(format!("{home}\\.local\\bin"));
                extras.push(format!("{home}\\.cargo\\bin"));
            } else {
                extras.push(format!("{home}/.local/bin"));
                extras.push(format!("{home}/.cargo/bin"));
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            extras.push(dir.display().to_string());
        }
    }
    // Always append fallback directories AFTER system PATH to prevent binary/PATH hijacking
    // (e.g. launching the installer from a shared Downloads folder on Windows).
    if extras.is_empty() {
        base
    } else if base.is_empty() {
        extras.join(sep)
    } else {
        format!("{base}{sep}{}", extras.join(sep))
    }
}

fn command_succeeds(program: &str, args: &[&str], path_env: &str) -> bool {
    let mut cmd = Command::new(program);
    configure_background_cmd(&mut cmd);
    cmd.args(args)
        .env("PATH", path_env)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn command_succeeds_with_pythonpath(
    program: &str,
    args: &[&str],
    path_env: &str,
    extra_pythonpath: Option<&PathBuf>,
) -> bool {
    let mut cmd = Command::new(program);
    configure_background_cmd(&mut cmd);
    cmd.args(args)
        .env("PATH", path_env)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(src_dir) = extra_pythonpath {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let existing = env::var("PYTHONPATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            src_dir.display().to_string()
        } else {
            format!("{}{sep}{existing}", src_dir.display())
        };
        cmd.env("PYTHONPATH", combined);
    }
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

fn has_nvidia_gpu(path_env: &str) -> bool {
    command_succeeds("nvidia-smi", &["--version"], path_env)
        || command_succeeds("nvidia-smi", &[], path_env)
}

fn detect_accelerator(path_env: &str) -> (&'static str, Vec<&'static str>) {
    if env::var("NOTHINGUP_CPU").as_deref() == Ok("1") {
        return ("Local Python (CPU)", Vec::new());
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return ("Apple Silicon MLX", vec!["--with", "mlx", "--with", "mlx-lm"]);
    }
    if has_nvidia_gpu(path_env) {
        if cfg!(windows) {
            return (
                "NVIDIA CUDA (PyTorch + PEFT)",
                vec![
                    "--torch-backend=auto",
                    "--with",
                    "torch",
                    "--with",
                    "peft",
                    "--with",
                    "transformers",
                ],
            );
        }
        return (
            "NVIDIA CUDA (PyTorch + PEFT)",
            vec![
                "--torch-backend=auto",
                "--with",
                "torch",
                "--with",
                "peft",
                "--with",
                "transformers",
            ],
        );
    }
    ("Local Python (CPU)", Vec::new())
}

fn resolve_existing_engine(
    port: u16,
    path_env: &str,
) -> Option<(String, Vec<String>, Option<PathBuf>)> {
    let serve_args = build_serve_args(port);

    // 1. Explicit Python interpreter override (`NOTHINGUP_PYTHON`)
    if let Ok(py) = env::var("NOTHINGUP_PYTHON") {
        let trimmed = py.trim();
        if !trimmed.is_empty() {
            let mut args = vec!["-m".to_string(), "nothingup".to_string()];
            args.extend(serve_args);
            return Some((trimmed.to_string(), args, None));
        }
    }

    // 2. Sibling or repo engine checkout (debug builds only, verified with `import nothingup`)
    #[cfg(debug_assertions)]
    {
        let venv_rel = if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        };
        if let Ok(cwd) = env::current_dir() {
            for base in [
                cwd.clone(),
                cwd.join(".."),
                cwd.join("../.."),
                cwd.join("../../.."),
            ] {
                for candidate_dir in ["nothingup-engine", "engine", "."] {
                    let root = base.join(candidate_dir);
                    let py = root.join(venv_rel);
                    if py.is_file() {
                        let src = root.join("src");
                        let src_opt = if src.is_dir() { Some(src) } else { None };
                        let py_str = py.display().to_string();
                        if command_succeeds_with_pythonpath(
                            &py_str,
                            &["-c", "import nothingup"],
                            path_env,
                            src_opt.as_ref(),
                        ) {
                            let mut args = vec!["-m".to_string(), "nothingup".to_string()];
                            args.extend(serve_args);
                            return Some((py_str, args, src_opt));
                        }
                    }
                }
            }
        }
    }

    // 3. `nothingup` CLI on PATH (installed via `uv tool install nothingup` or auto-bootstrap)
    let cli_name = if cfg!(windows) {
        "nothingup.exe"
    } else {
        "nothingup"
    };
    if command_succeeds(cli_name, &["--version"], path_env) {
        return Some((cli_name.to_string(), serve_args, None));
    }

    // 4. Existing system Python that already has `nothingup` installed
    let py = if cfg!(windows) { "python" } else { "python3" };
    if command_succeeds(py, &["-c", "import nothingup"], path_env) {
        let mut args = vec!["-m".to_string(), "nothingup".to_string()];
        args.extend(serve_args);
        return Some((py.to_string(), args, None));
    }

    None
}

fn run_logged_command(mut cmd: Command, state: &Arc<EngineState>) -> Result<(), String> {
    configure_background_cmd(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn setup process: {e}"))?;

    let stdout_handle = child.stdout.take().map(|out| {
        let st = Arc::clone(state);
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                st.push_log(&line);
            }
        })
    });

    let stderr_handle = child.stderr.take().map(|err| {
        let st = Arc::clone(state);
        thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                st.push_log(&line);
            }
        })
    });

    let status = child
        .wait()
        .map_err(|e| format!("Failed while waiting for setup process: {e}"))?;

    if let Some(h) = stdout_handle {
        let _ = h.join();
    }
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }

    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "Setup command exited with status {}",
            status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string())
        ))
    }
}

fn find_uv_binary(path_env: &str) -> Option<String> {
    let uv_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    if command_succeeds(uv_name, &["--version"], path_env) {
        return Some(uv_name.to_string());
    }
    if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        let candidate = if cfg!(windows) {
            PathBuf::from(&home).join(".local").join("bin").join("uv.exe")
        } else {
            PathBuf::from(&home).join(".local").join("bin").join("uv")
        };
        if candidate.is_file() {
            let s = candidate.display().to_string();
            if command_succeeds(&s, &["--version"], path_env) {
                return Some(s);
            }
        }
    }
    None
}

fn powershell_exe() -> String {
    if cfg!(windows) {
        if let Ok(root) = env::var("SystemRoot") {
            let full = PathBuf::from(root)
                .join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe");
            if full.is_file() {
                return full.display().to_string();
            }
        }
    }
    "powershell.exe".to_string()
}

fn ensure_uv(state: &Arc<EngineState>) -> Result<String, String> {
    let path_env = enhanced_path();
    if let Some(uv) = find_uv_binary(&path_env) {
        state.push_log(&format!("Found uv runtime manager ({uv})."));
        return Ok(uv);
    }

    state.set_stage("installing", "Installing uv runtime manager (one-time setup)…", 20);
    state.push_log("Downloading uv from astral.sh…");

    let mut cmd = if cfg!(windows) {
        let mut c = Command::new(powershell_exe());
        c.args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
             $tmp = Join-Path $env:TEMP ('uv-install-' + [guid]::NewGuid() + '.ps1'); \
             try { Invoke-WebRequest -UseBasicParsing -Uri 'https://astral.sh/uv/install.ps1' -OutFile $tmp; & $tmp } \
             finally { Remove-Item -Force -ErrorAction SilentlyContinue $tmp }",
        ]);
        c
    } else {
        let mut c = Command::new("/bin/sh");
        c.args([
            "-c",
            "set -eu; \
             tmp=$(mktemp); \
             trap 'rm -f \"$tmp\"' EXIT INT TERM; \
             if command -v curl >/dev/null 2>&1; then \
               curl --proto '=https' --tlsv1.2 -fsSL https://astral.sh/uv/install.sh -o \"$tmp\"; \
             elif command -v wget >/dev/null 2>&1; then \
               wget --https-only --secure-protocol=TLSv1_2 -qO \"$tmp\" https://astral.sh/uv/install.sh; \
             else \
               echo 'Neither curl nor wget is available' >&2; exit 1; \
             fi; \
             sh \"$tmp\"",
        ]);
        c
    };
    cmd.env("PATH", &path_env);

    run_logged_command(cmd, state).map_err(|e| {
        format!("Could not install uv (internet connection required on first launch): {e}")
    })?;

    let refreshed_path = enhanced_path();
    find_uv_binary(&refreshed_path)
        .ok_or_else(|| "uv finished installing but could not be found in ~/.local/bin.".to_string())
}

fn bootstrap_engine(state: &Arc<EngineState>) -> Result<(), String> {
    let uv = ensure_uv(state)?;
    let path_env = enhanced_path();
    let (accel_label, extras) = detect_accelerator(&path_env);
    let git_ref = env::var("NOTHINGUP_REF")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "main".to_string());
    if !is_valid_git_ref(&git_ref) {
        return Err(format!("Invalid NOTHINGUP_REF value: {git_ref}"));
    }
    let engine_spec = format!("nothingup @ git+https://github.com/Nothing-up/engine.git@{git_ref}");

    state.set_stage(
        "installing",
        format!("Installing {accel_label} engine (first-time setup)…"),
        48,
    );
    state.push_log(&format!("Accelerator: {accel_label}"));
    state.push_log(&format!("Installing {engine_spec} via uv…"));

    let mut cmd = Command::new(&uv);
    cmd.args(["tool", "install", "--upgrade", "--python", "3.12"]);
    for arg in &extras {
        cmd.arg(arg);
    }
    cmd.arg(&engine_spec).env("PATH", &path_env);

    run_logged_command(cmd, state)
        .map_err(|e| format!("Failed to install {accel_label} engine: {e}"))?;

    Ok(())
}

fn verify_engine_health(port: u16, token: &str) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let req = format!(
        "GET /api/factory/hardware HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-NothingUp-Token: {token}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 64];
    match stream.read(&mut buf) {
        Ok(n) if n >= 12 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
        }
        _ => false,
    }
}

fn terminate_child_gracefully(mut child: Child) {
    #[cfg(unix)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("/bin/kill")
            .args(["-TERM", &pid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_resolved_engine(
    state: &Arc<EngineState>,
    program: String,
    args: Vec<String>,
    extra_pythonpath: Option<PathBuf>,
    port: u16,
) -> Result<(), String> {
    let cmd_preview = format_command_preview(&program, &args, &state.token);
    if let Ok(mut g) = state.conn.lock() {
        g.engine_command = cmd_preview;
    }
    state.set_stage("starting", "Starting local Nothing Up engine…", 88);
    state.push_log(&format!("Launching {program} serve --local on 127.0.0.1:{port}…"));

    let mut cmd = Command::new(&program);
    configure_background_cmd(&mut cmd);
    cmd.args(&args)
        .env("PATH", enhanced_path())
        .env("NOTHINGUP_LOCAL", "1")
        .env("NOTHINGUP_API_TOKEN", &state.token)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(src_dir) = extra_pythonpath {
        let existing_pp = env::var("PYTHONPATH").unwrap_or_default();
        let sep = if cfg!(windows) { ";" } else { ":" };
        let combined = if existing_pp.is_empty() {
            src_dir.display().to_string()
        } else {
            format!("{}{sep}{existing_pp}", src_dir.display())
        };
        cmd.env("PYTHONPATH", combined);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start local Nothing Up engine ({program}): {e}"))?;

    if let Some(stderr) = child.stderr.take() {
        let st = Arc::clone(state);
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                st.push_log(&line);
            }
        });
    }

    if let Ok(mut guard) = state.child.lock() {
        if let Some(prev) = guard.take() {
            terminate_child_gracefully(prev);
        }
        *guard = Some(child);
    }

    // Verify authenticated HTTP readiness instead of raw TCP connect.
    let deadline = Instant::now() + HEALTHCHECK_TIMEOUT;
    while Instant::now() < deadline {
        if verify_engine_health(port, &state.token) {
            if let Ok(mut g) = state.conn.lock() {
                g.engine_spawned = true;
                g.status = "ready".to_string();
                g.stage = "Local engine ready".to_string();
                g.progress = 100;
                g.engine_error = None;
            }
            return Ok(());
        }

        if let Ok(mut guard) = state.child.lock() {
            if let Some(ref mut c) = *guard {
                if let Ok(Some(exit)) = c.try_wait() {
                    return Err(format!(
                        "Local engine exited during startup (status {})",
                        exit.code()
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "signal".to_string())
                    ));
                }
            }
        }
        thread::sleep(Duration::from_millis(250));
    }

    // Keep status as `starting` rather than falsely claiming `ready` if the healthcheck timed out.
    if let Ok(mut g) = state.conn.lock() {
        g.engine_spawned = true;
        g.status = "starting".to_string();
        g.stage = "Local engine still warming up…".to_string();
        g.progress = 92;
        g.engine_error = None;
    }
    state.push_log("Engine process is still starting; waiting for /api/factory/hardware…");
    Ok(())
}

fn start_engine_lifecycle(state: Arc<EngineState>) {
    if state.bootstrapping.swap(true, Ordering::SeqCst) {
        return;
    }

    // Allow connecting to an already-running external engine during dev (`NOTHINGUP_ENGINE_URL`)
    if let Ok(existing) = env::var("NOTHINGUP_ENGINE_URL") {
        let trimmed = existing.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            let token = env::var("NOTHINGUP_API_TOKEN").unwrap_or_default();
            if let Ok(mut g) = state.conn.lock() {
                g.api_base = trimmed;
                g.token = token;
                g.status = "ready".to_string();
                g.stage = "Connected to external engine".to_string();
                g.progress = 100;
                g.engine_spawned = false;
                g.engine_command = "external (NOTHINGUP_ENGINE_URL)".to_string();
                g.engine_error = None;
            }
            state.bootstrapping.store(false, Ordering::SeqCst);
            return;
        }
    }

    thread::spawn(move || {
        let result = (|| -> Result<(), String> {
            let path_env = enhanced_path();
            let resolved_pre = resolve_existing_engine(0, &path_env);
            if resolved_pre.is_none() {
                bootstrap_engine(&state)?;
            }

            // Allocate the ephemeral port right before spawning to eliminate TOCTOU across bootstrap.
            let port = pick_free_port()?;
            state.set_port(port);

            let refreshed_path = enhanced_path();
            let resolved = resolve_existing_engine(port, &refreshed_path).ok_or_else(|| {
                "Engine installed, but `nothingup` binary was not found on PATH.".to_string()
            })?;

            let (program, args, extra_pp) = resolved;
            spawn_resolved_engine(&state, program, args, extra_pp, port)
        })();

        if let Err(err) = result {
            state.push_log(&err);
            state.set_error("First-launch setup paused", err);
        }
        state.bootstrapping.store(false, Ordering::SeqCst);
    });
}

#[tauri::command]
fn engine_connection(state: tauri::State<'_, Arc<EngineState>>) -> EngineConnection {
    let snap = state.snapshot();
    if snap.status == "starting"
        && snap.engine_spawned
        && !state.bootstrapping.load(Ordering::SeqCst)
    {
        let port = state.current_port();
        if port > 0 && verify_engine_health(port, &state.token) {
            if let Ok(mut g) = state.conn.lock() {
                g.status = "ready".to_string();
                g.stage = "Local engine ready".to_string();
                g.progress = 100;
                g.engine_error = None;
            }
        } else if let Ok(mut guard) = state.child.lock() {
            if let Some(ref mut c) = *guard {
                if let Ok(Some(exit)) = c.try_wait() {
                    let msg = format!(
                        "Local engine exited during startup (status {})",
                        exit.code()
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "signal".to_string())
                    );
                    state.push_log(&msg);
                    state.set_error("Local engine stopped", msg);
                }
            }
        }
        return state.snapshot();
    }
    snap
}

#[tauri::command]
fn retry_engine_bootstrap(state: tauri::State<'_, Arc<EngineState>>) -> EngineConnection {
    // Only reset stage if no bootstrap/startup is currently in flight.
    if !state.bootstrapping.load(Ordering::SeqCst) {
        state.set_stage("installing", "Retrying local engine setup…", 10);
        start_engine_lifecycle(Arc::clone(state.inner()));
    }
    state.snapshot()
}

const ALLOWED_EXTERNAL_HOSTS: &[&str] = &["nothingup.org", "www.nothingup.org", "github.com"];
const ALLOWED_GITHUB_PREFIX: &str = "/Nothing-up/";
const FORBIDDEN_URL_CHARS: &[char] = &['&', '|', '^', '%', '<', '>', '"', '\'', '`', ';', '\r', '\n'];

fn validate_external_url(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err("URL must not be empty.".to_string());
    }
    if raw
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || FORBIDDEN_URL_CHARS.contains(&c))
    {
        return Err("URL contains disallowed control, whitespace, or shell characters.".to_string());
    }
    if !raw.starts_with("https://") {
        return Err("Only https:// URLs are allowed.".to_string());
    }

    let authority = raw["https://".len()..]
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    if authority.contains('@') {
        return Err("URL userinfo is not allowed.".to_string());
    }

    let parsed = url::Url::parse(raw).map_err(|_| "URL is not valid.".to_string())?;
    if parsed.scheme() != "https" {
        return Err("Only https:// URLs are allowed.".to_string());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("URL userinfo is not allowed.".to_string());
    }
    if parsed.port().is_some() {
        return Err("Non-default URL ports are not allowed.".to_string());
    }

    let host = parsed
        .host_str()
        .ok_or_else(|| "URL must include a valid host.".to_string())?
        .to_ascii_lowercase();
    if !ALLOWED_EXTERNAL_HOSTS.contains(&host.as_str()) {
        return Err("URL origin is not on the Nothing Up Desktop allowlist.".to_string());
    }

    if host == "github.com" {
        let path = parsed.path();
        if !path
            .to_ascii_lowercase()
            .starts_with(&ALLOWED_GITHUB_PREFIX.to_ascii_lowercase())
        {
            return Err("Only github.com/Nothing-up/ URLs are allowed.".to_string());
        }
    }

    Ok(parsed.to_string())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let validated = validate_external_url(&url)?;

    #[cfg(target_os = "macos")]
    let spawn_res = Command::new("/usr/bin/open").arg(&validated).spawn();

    #[cfg(target_os = "windows")]
    let spawn_res = Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", &validated])
        .spawn();

    #[cfg(all(unix, not(target_os = "macos")))]
    let spawn_res = Command::new("xdg-open").arg(&validated).spawn();

    let mut child = spawn_res.map_err(|e| format!("Failed to open URL: {e}"))?;
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let token = generate_session_token();
    let has_external_url = env::var("NOTHINGUP_ENGINE_URL")
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let initial_api_base = env::var("NOTHINGUP_ENGINE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_default();
    let initial_token = if has_external_url {
        env::var("NOTHINGUP_API_TOKEN").unwrap_or_default()
    } else {
        token
    };

    let state = Arc::new(EngineState {
        port: Mutex::new(0),
        token: initial_token.clone(),
        conn: Mutex::new(EngineConnection {
            api_base: initial_api_base.clone(),
            token: initial_token.clone(),
            platform: env::consts::OS.to_string(),
            arch: env::consts::ARCH.to_string(),
            status: "starting".to_string(),
            stage: "Checking local engine…".to_string(),
            progress: 10,
            logs: Vec::new(),
            engine_spawned: false,
            engine_command: String::new(),
            engine_error: None,
        }),
        child: Mutex::new(None),
        bootstrapping: AtomicBool::new(false),
    });

    start_engine_lifecycle(Arc::clone(&state));

    let init_script = format!(
        "window.__NOTHINGUP_DESKTOP__ = {{ apiBase: {}, token: {}, platform: {} }};",
        serde_json::to_string(&initial_api_base).unwrap_or_else(|_| "\"\"".to_string()),
        serde_json::to_string(&initial_token).unwrap_or_else(|_| "\"\"".to_string()),
        serde_json::to_string(env::consts::OS).unwrap_or_else(|_| "\"unknown\"".to_string()),
    );

    let app = tauri::Builder::default()
        .manage(Arc::clone(&state))
        .setup(move |app| {
            let win_builder = tauri::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::App("index.html".into()),
            )
            .title("Nothing Up · Factory Desktop")
            .inner_size(1400.0, 920.0)
            .min_inner_size(980.0, 680.0)
            .resizable(true)
            .initialization_script(&init_script);
            let _ = win_builder.build()?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            engine_connection,
            retry_engine_bootstrap,
            open_external_url,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Nothing Up Factory desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            if let Some(st) = app_handle.try_state::<Arc<EngineState>>() {
                if let Ok(mut guard) = st.child.lock() {
                    if let Some(c) = guard.take() {
                        terminate_child_gracefully(c);
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{
        build_serve_args, format_command_preview, is_valid_git_ref, redact_token,
        validate_external_url,
    };

    #[test]
    fn allows_valid_allowlisted_https_urls() {
        assert_eq!(
            validate_external_url("https://nothingup.org/factory"),
            Ok("https://nothingup.org/factory".to_string())
        );
        assert_eq!(
            validate_external_url("https://www.nothingup.org/"),
            Ok("https://www.nothingup.org/".to_string())
        );
        assert_eq!(
            validate_external_url("https://github.com/Nothing-up/engine"),
            Ok("https://github.com/Nothing-up/engine".to_string())
        );
        assert_eq!(
            validate_external_url("https://github.com/Nothing-up/factory/releases/latest"),
            Ok("https://github.com/Nothing-up/factory/releases/latest".to_string())
        );
    }

    #[test]
    fn rejects_spoofed_hosts_userinfo_and_non_https_schemes() {
        assert!(validate_external_url("https://nothingup.org.evil.com").is_err());
        assert!(validate_external_url("https://nothingup.org@evil.com").is_err());
        assert!(validate_external_url("https://user:pass@nothingup.org/factory").is_err());
        assert!(validate_external_url("http://nothingup.org/factory").is_err());
        assert!(validate_external_url("javascript:alert(1)").is_err());
        assert!(validate_external_url("file:///etc/passwd").is_err());
        assert!(validate_external_url("https://evil.com/nothingup.org").is_err());
        assert!(validate_external_url("https://nothingup.org:8443/factory").is_err());
        assert!(validate_external_url("https://github.com/other-org/repo").is_err());
        assert!(validate_external_url("https://github.com/").is_err());
    }

    #[test]
    fn rejects_shell_metacharacters_and_control_chars() {
        assert!(validate_external_url("https://nothingup.org/?a=1&calc.exe").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=1|whoami").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=^x").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=%PATH%").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=<script>").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=\"x\"").is_err());
        assert!(validate_external_url("https://nothingup.org/?a='x'").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=`id`").is_err());
        assert!(validate_external_url("https://nothingup.org/?a=1;id").is_err());
        assert!(validate_external_url("https://nothingup.org/\r\nX-Test: 1").is_err());
        assert!(validate_external_url("https://nothingup.org/factory ").is_err());
    }

    #[test]
    fn serve_args_omit_bearer_token_and_redaction_scrubs_secrets() {
        let token = "nup-0123456789abcdef0123456789abcdef";
        let args = build_serve_args(18787);
        assert!(!args.contains(&"--token".to_string()));
        assert!(!args.iter().any(|a| a.contains(token)));
        assert_eq!(
            args,
            vec!["serve", "--host", "127.0.0.1", "--port", "18787", "--local"]
        );

        let leaked = format!("nothingup --token {token} failed");
        assert!(!redact_token(&leaked, token).contains(token));
        assert!(redact_token(&leaked, token).contains("[REDACTED]"));

        let preview = format_command_preview("nothingup", &[format!("--token={token}")], token);
        assert!(!preview.contains(token));
        assert!(preview.contains("[REDACTED]"));
    }

    #[test]
    fn validates_git_ref_names() {
        assert!(is_valid_git_ref("main"));
        assert!(is_valid_git_ref("v0.4.0"));
        assert!(is_valid_git_ref("release/2027-01"));
        assert!(!is_valid_git_ref(""));
        assert!(!is_valid_git_ref("-evil"));
        assert!(!is_valid_git_ref("main;id"));
        assert!(!is_valid_git_ref("a..b"));
        assert!(!is_valid_git_ref("main$(whoami)"));
    }
}
