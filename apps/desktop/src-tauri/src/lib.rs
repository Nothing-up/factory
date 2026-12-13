//! Nothing Up Factory Desktop — cross-platform Tauri v2 shell (macOS Apple Silicon MLX,
//! Windows PC CUDA/PyTorch, and Linux).
//!
//! Instead of duplicating Factory UI or ML logic in Rust, this shell:
//!   1. Picks an ephemeral loopback port (`127.0.0.1:<port>`) and a per-session random bearer token.
//!   2. Launches the unified `nothingup serve --local` engine sidecar (using `NOTHINGUP_PYTHON`,
//!      a local `.venv`, `nothingup` on PATH, or `uv run`).
//!   3. Bundles the exact same `@nothingup/factory-ui` React UI used on `nothingup.org` and points
//!      it at the local engine via `window.__NOTHINGUP_DESKTOP__` and `engine_connection()`.
//!   4. Cleanly shuts down the sidecar when the app exits.

use serde::Serialize;
use std::env;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{Manager, RunEvent};

#[derive(Clone, Serialize)]
pub struct EngineConnection {
    pub api_base: String,
    pub token: String,
    pub platform: String,
    pub arch: String,
    pub engine_spawned: bool,
    pub engine_command: String,
    pub engine_error: Option<String>,
}

struct EngineState {
    conn: EngineConnection,
    child: Mutex<Option<Child>>,
}

fn pick_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18787)
}

fn generate_session_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    // Mix process id + monotonic wall time + stack address entropy into a 32-hex-char session token
    let ptr_bits = (&nanos as *const u128 as usize) as u128;
    let mixed = nanos ^ (pid.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (ptr_bits << 17);
    format!("nup-{:032x}", mixed)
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
    if extras.is_empty() {
        base
    } else if base.is_empty() {
        extras.join(sep)
    } else {
        format!("{}{sep}{base}", extras.join(sep))
    }
}

fn resolve_engine_command(port: u16, token: &str) -> (String, Vec<String>, Option<PathBuf>) {
    let port_str = port.to_string();
    let serve_args = vec![
        "serve".to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port_str.clone(),
        "--local".to_string(),
        "--token".to_string(),
        token.to_string(),
    ];

    // 1. Explicit Python interpreter override (`NOTHINGUP_PYTHON`)
    if let Ok(py) = env::var("NOTHINGUP_PYTHON") {
        let trimmed = py.trim();
        if !trimmed.is_empty() {
            let mut args = vec!["-m".to_string(), "nothingup".to_string()];
            args.extend(serve_args);
            return (trimmed.to_string(), args, None);
        }
    }

    // 2. Sibling or repo engine checkout (`.venv` inside `../nothingup-engine` or `../engine`)
    let venv_rel = if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    };
    if let Ok(cwd) = env::current_dir() {
        for base in [cwd.clone(), cwd.join(".."), cwd.join("../.."), cwd.join("../../..")] {
            for candidate_dir in ["nothingup-engine", "engine", "."] {
                let root = base.join(candidate_dir);
                let py = root.join(venv_rel);
                if py.is_file() {
                    let src = root.join("src");
                    let mut args = vec!["-m".to_string(), "nothingup".to_string()];
                    args.extend(serve_args);
                    return (
                        py.display().to_string(),
                        args,
                        if src.is_dir() { Some(src) } else { None },
                    );
                }
            }
        }
    }

    // 3. `nothingup` CLI on PATH (installed via `uv tool install nothingup` or pipx)
    let cli_name = if cfg!(windows) { "nothingup.exe" } else { "nothingup" };
    if Command::new(cli_name)
        .arg("--version")
        .env("PATH", enhanced_path())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    {
        return (cli_name.to_string(), serve_args, None);
    }

    // 4. Fallback: `python` / `python3 -m nothingup serve ...`
    let py = if cfg!(windows) { "python" } else { "python3" };
    let mut args = vec!["-m".to_string(), "nothingup".to_string()];
    args.extend(serve_args);
    (py.to_string(), args, None)
}

fn spawn_local_engine() -> (EngineConnection, Option<Child>) {
    // Allow connecting to an already-running engine during dev (`NOTHINGUP_ENGINE_URL`)
    if let Ok(existing) = env::var("NOTHINGUP_ENGINE_URL") {
        let trimmed = existing.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            let token = env::var("NOTHINGUP_API_TOKEN").unwrap_or_default();
            return (
                EngineConnection {
                    api_base: trimmed,
                    token,
                    platform: env::consts::OS.to_string(),
                    arch: env::consts::ARCH.to_string(),
                    engine_spawned: false,
                    engine_command: "external (NOTHINGUP_ENGINE_URL)".to_string(),
                    engine_error: None,
                },
                None,
            );
        }
    }

    let port = pick_free_port();
    let token = generate_session_token();
    let (program, args, extra_pythonpath) = resolve_engine_command(port, &token);
    let cmd_preview = format!("{} {}", program, args.join(" "));

    let mut cmd = Command::new(&program);
    cmd.args(&args)
        .env("PATH", enhanced_path())
        .env("NOTHINGUP_LOCAL", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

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

    match cmd.spawn() {
        Ok(child) => (
            EngineConnection {
                api_base: format!("http://127.0.0.1:{port}"),
                token,
                platform: env::consts::OS.to_string(),
                arch: env::consts::ARCH.to_string(),
                engine_spawned: true,
                engine_command: cmd_preview,
                engine_error: None,
            },
            Some(child),
        ),
        Err(err) => (
            EngineConnection {
                api_base: format!("http://127.0.0.1:{port}"),
                token,
                platform: env::consts::OS.to_string(),
                arch: env::consts::ARCH.to_string(),
                engine_spawned: false,
                engine_command: cmd_preview,
                engine_error: Some(format!("Failed to start local Nothing Up engine: {err}")),
            },
            None,
        ),
    }
}

#[tauri::command]
fn engine_connection(state: tauri::State<'_, EngineState>) -> EngineConnection {
    state.conn.clone()
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let allowed = url.starts_with("https://github.com/Nothing-up/")
        || url.starts_with("https://huggingface.co/")
        || url.starts_with("https://nothingup.org");
    if !allowed {
        return Err("URL origin is not on the Nothing Up Desktop allowlist.".to_string());
    }

    #[cfg(target_os = "macos")]
    let spawn_res = Command::new("/usr/bin/open").arg(&url).spawn();

    #[cfg(target_os = "windows")]
    let spawn_res = Command::new("cmd").args(["/C", "start", "", &url]).spawn();

    #[cfg(all(unix, not(target_os = "macos")))]
    let spawn_res = Command::new("xdg-open").arg(&url).spawn();

    spawn_res
        .map(|_| ())
        .map_err(|e| format!("Failed to open URL: {e}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let (conn, child) = spawn_local_engine();
    let init_script = format!(
        "window.__NOTHINGUP_DESKTOP__ = {{ apiBase: {}, token: {}, platform: {} }};",
        serde_json::to_string(&conn.api_base).unwrap_or_else(|_| "\"\"".to_string()),
        serde_json::to_string(&conn.token).unwrap_or_else(|_| "\"\"".to_string()),
        serde_json::to_string(&conn.platform).unwrap_or_else(|_| "\"unknown\"".to_string()),
    );

    let app = tauri::Builder::default()
        .manage(EngineState {
            conn,
            child: Mutex::new(child),
        })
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
            open_external_url,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Nothing Up Factory desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            if let Some(state) = app_handle.try_state::<EngineState>() {
                if let Ok(mut guard) = state.child.lock() {
                    if let Some(mut c) = guard.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            }
        }
    });
}
