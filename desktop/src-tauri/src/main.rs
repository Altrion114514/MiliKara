#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod runtime;
use serde::Deserialize;
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;

const RESTART_EXIT_CODE: i32 = 42;

#[derive(Clone, Debug)]
struct RuntimeLayout {
    root: PathBuf,
    python: PathBuf,
    install_mode: &'static str, // "installed" | "portable"
}

struct BackendState {
    port: AtomicU16,
    shutting_down: AtomicBool,
    force_close: AtomicBool,
    token: String,
    capability: Mutex<Option<String>>,
    child_pid: Mutex<Option<u32>>,
    #[cfg(windows)]
    job_handle: Mutex<usize>,
}

#[derive(Deserialize, Default)]
struct BusyResponse {
    #[serde(default)]
    busy: bool,
    #[serde(default)]
    tasks: Vec<String>,
}

#[derive(Deserialize, Default)]
struct VersionFile {
    #[serde(default)]
    version: String,
    #[serde(default)]
    install_mode: String,
    #[serde(default)]
    runtime_mode: String,
}

fn is_plan_a_marker(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else { return false };
    let Ok(parsed) = serde_json::from_str::<VersionFile>(&raw) else { return false };
    parsed.runtime_mode.trim().eq_ignore_ascii_case("managed")
}

fn is_plan_a_install(root: &Path) -> bool {
    root.join("runtimes.json").is_file()
        || is_plan_a_marker(&root.join("install-mode.json"))
        || is_plan_a_marker(&root.join("version.json"))
}

const INIT_EXTERNAL_LINKS_JS: &str = r#"
(function () {
  document.addEventListener('click', function (e) {
    var el = e.target && e.target.closest ? e.target.closest('a[href]') : null;
    if (!el) return;
    var target = (el.getAttribute('target') || '').toLowerCase();
    var href = el.href || '';
    if (target === '_blank' && /^https?:\/\//i.test(href) && href.indexOf(location.origin) !== 0) {
      e.preventDefault();
      window.location.href = href;
    }
  }, true);
})();
"#;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("MiliKara {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.iter().any(|a| a == "--check-runtime") {
        match locate_runtime() {
            Ok(rt) => {
                if runtime::managed(&rt) {
                    match runtime::check(&rt,args.iter().any(|a| a == "--force-cpu")) {
                        Ok(out) => print!("{out}"),
                        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
                    }
                    return;
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": true,
                        "install_mode": rt.install_mode,
                        "runtime_root": rt.root,
                        "python": rt.python,
                    })
                );
                return;
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }

    let token = generate_token();
    let state = Arc::new(BackendState {
        port: AtomicU16::new(0),
        shutting_down: AtomicBool::new(false),
        force_close: AtomicBool::new(false),
        token,
        capability: Mutex::new(None),
        child_pid: Mutex::new(None),
        #[cfg(windows)]
        job_handle: Mutex::new(0),
    });

    let setup_state = Arc::clone(&state);
    let event_state = Arc::clone(&state);

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(move |app| {
            let nav_handle = app.handle().clone();
            let nav_state = Arc::clone(&setup_state);
            let page_state = Arc::clone(&setup_state);

            let win = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("MiliKara")
                .inner_size(1360.0, 860.0)
                .min_inner_size(960.0, 640.0)
                .center()
                .initialization_script(INIT_EXTERNAL_LINKS_JS)
                .on_page_load(move |win, payload| {
                    let port = page_state.port.load(Ordering::SeqCst);
                    let u = payload.url();
                    if port != 0
                        && u.scheme() == "http"
                        && u.host_str() == Some("127.0.0.1")
                        && u.port() == Some(port)
                    {
                        if let Some(key) = page_state.capability.lock().unwrap().as_ref() {
                            let _ = win.eval(&format!(
                                "if(location.origin==='http://127.0.0.1:{port}') window.__mkRuntime='{key}'"
                            ));
                        }
                    }
                })
                .on_navigation(move |nav_url| {
                    let scheme = nav_url.scheme();
                    if matches!(scheme, "tauri" | "about" | "blob" | "data") {
                        return true;
                    }
                    let host = nav_url.host_str().unwrap_or("");
                    if host == "tauri.localhost" {
                        return true;
                    }
                    let port = nav_state.port.load(Ordering::SeqCst);
                    if scheme == "http"
                        && (host == "127.0.0.1" || host == "localhost")
                        && nav_url.port() == Some(port)
                    {
                        return true;
                    }
                    if scheme == "http" || scheme == "https" {
                        let _ = nav_handle.opener().open_url(nav_url.as_str(), None::<&str>);
                        return false;
                    }
                    false
                })
                .build()?;

            let sup_handle = app.handle().clone();
            let sup_state = Arc::clone(&setup_state);
            thread::spawn(move || supervise_backend(sup_handle, win, sup_state));
            Ok(())
        })
        .on_window_event(move |window, event| {
            if window.label() != "main" {
                return;
            }
            if let WindowEvent::CloseRequested { api, .. } = event {
                if event_state.force_close.load(Ordering::SeqCst) {
                    event_state.shutting_down.store(true, Ordering::SeqCst);
                    stop_backend(&event_state);
                    return;
                }
                let port = event_state.port.load(Ordering::SeqCst);
                if port > 0 {
                    if let Some(busy) = query_busy(port, &event_state.token) {
                        if busy.busy {
                            api.prevent_close();
                            let tasks_desc = if busy.tasks.is_empty() {
                                "后台处理任务".to_string()
                            } else {
                                busy.tasks.join("、")
                            };
                            let confirmed = window
                                .app_handle()
                                .dialog()
                                .message(format!(
                                    "当前正在执行：{tasks_desc}。\n现在关闭窗口将中止未完成的进度，确定要退出 MiliKara 吗？"
                                ))
                                .title("任务正在进行中")
                                .kind(MessageDialogKind::Warning)
                                .buttons(MessageDialogButtons::OkCancel)
                                .blocking_show();
                            if confirmed {
                                event_state.force_close.store(true, Ordering::SeqCst);
                                event_state.shutting_down.store(true, Ordering::SeqCst);
                                stop_backend(&event_state);
                                let _ = window.close();
                            }
                            return;
                        }
                    }
                }
                event_state.shutting_down.store(true, Ordering::SeqCst);
                stop_backend(&event_state);
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running MiliKara desktop application");
}

fn supervise_backend(
    _app: tauri::AppHandle,
    win: tauri::WebviewWindow,
    state: Arc<BackendState>,
) {
    if let Err(error) = supervise(&win, &state) {
        let _ = win.eval("document.getElementById('runtime-wait')?.remove()");
        show_splash_error(&win, "本地服务未能正常就绪", &error);
    }
}

fn ready_timeout() -> Duration {
    if let Ok(raw) = env::var("MILIKARA_READY_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            return Duration::from_secs(secs.clamp(3, 600));
        }
    }
    Duration::from_secs(120)
}

fn supervise(win: &tauri::WebviewWindow, state: &BackendState) -> Result<(), String> {
    let mut broker = None;
    let mut attempted = false;
    let home = kara_align_home();
    while !state.shutting_down.load(Ordering::SeqCst) {
        let mut rt = locate_runtime()?;
        if broker.is_none() && runtime::managed(&rt) {
            broker = Some(runtime::Broker::open(&rt, env::args().any(|a| a == "--force-cpu"))?);
        }
        let selection = broker.as_mut().map(|b| b.select()).transpose()?;
        if let Some(s) = &selection {
            eprintln!(
                "[MiliKara-Supervisor] event=select runtime_id={} vendor={} card={} attempted={}",
                s.runtime_id, s.vendor, s.card, attempted
            );
            if let Err(err) = s.validate_path(&rt, &home) {
                eprintln!(
                    "[MiliKara-Supervisor] event=validate_path_failed runtime_id={} attempted={}",
                    s.runtime_id, attempted
                );
                if s.recoverable(attempted) {
                    attempted = true;
                    eprintln!(
                        "[MiliKara-Supervisor] event=recover_once reason=validate_path runtime_id={}",
                        s.runtime_id
                    );
                    broker.as_mut().unwrap().send("fail")?;
                    continue;
                }
                return Err(err);
            }
            rt.python = s.python.clone();
        }
        let port = pick_free_port(8765, 8799)?;
        let log_tail = Arc::new(Mutex::new(VecDeque::with_capacity(60)));
        #[cfg(windows)]
        let current_job = {
            let h = create_kill_on_close_job();
            *state.job_handle.lock().unwrap() = h;
            h
        };
        let result = spawn_python(&rt, port, &state.token, Arc::clone(&log_tail), selection.as_ref());
        let mut child = match result {
            Ok(c) => c,
            Err(err) => {
                #[cfg(windows)]
                {
                    let h = *state.job_handle.lock().unwrap();
                    *state.job_handle.lock().unwrap() = 0;
                    close_job(h);
                }
                let rid_label = selection.as_ref().map(|s| s.runtime_id.as_str()).unwrap_or("unmanaged");
                eprintln!("[MiliKara-Supervisor] event=spawn_failed runtime_id={rid_label} attempted={attempted}");
                if let Some(s) = selection.as_ref() {
                    if let runtime::LaunchOutcome::RecoverOnce = runtime::decide_launch_outcome(false, s, attempted, &err) {
                        attempted = true;
                        eprintln!("[MiliKara-Supervisor] event=recover_once reason=spawn_failed runtime_id={rid_label}");
                        broker.as_mut().unwrap().send("fail")?;
                        continue;
                    }
                }
                return Err(err);
            }
        };
        let pid = child.id();
        #[cfg(windows)]
        if !assign_child_to_job(current_job, &child) && selection.is_some() {
            let _ = drain_backend(state, &mut child);
            return Err("无法监管进程树，已停止启动。请检查系统权限。".into());
        }
        *state.child_pid.lock().unwrap() = Some(pid);
        eprintln!(
            "[MiliKara-Supervisor] event=spawned runtime_id={} pid={pid} port={port} attempted={attempted}",
            selection.as_ref().map(|s| s.runtime_id.as_str()).unwrap_or("unmanaged")
        );
        let ready = wait_until_ready(
            &mut child,
            port,
            ready_timeout(),
            selection.as_ref(),
            Some(&state.token),
        );
        if !ready || state.shutting_down.load(Ordering::SeqCst) {
            let early_code = child.try_wait().ok().flatten().and_then(|st| st.code());
            *state.child_pid.lock().unwrap() = None;
            drain_backend(state, &mut child)?;
            if state.shutting_down.load(Ordering::SeqCst) { break; }
            let logs = collect_logs(&log_tail);
            if let Some(s) = selection.as_ref() {
                match runtime::decide_launch_outcome(false, s, attempted, &logs) {
                    runtime::LaunchOutcome::RecoverOnce => {
                        attempted = true;
                        eprintln!(
                            "[MiliKara-Supervisor] event=recover_once reason=not_ready runtime_id={} pid={pid} exit_code={early_code:?} drain_ok=true",
                            s.runtime_id
                        );
                        broker.as_mut().unwrap().send("fail")?;
                        continue;
                    }
                    runtime::LaunchOutcome::Fail(msg) => {
                        eprintln!(
                            "[MiliKara-Supervisor] event=fail_terminal runtime_id={} pid={pid} exit_code={early_code:?} attempted={attempted} drain_ok=true",
                            s.runtime_id
                        );
                        return Err(msg);
                    }
                    runtime::LaunchOutcome::Committed => {}
                }
            }
            return Err(format!("启动超时、进程提前退出或身份不符。请检查安装。\n{logs}"));
        }
        if let Some(b) = broker.as_mut() {
            if let Err(e) = b.commit() {
                drain_backend(state, &mut child)?;
                return Err(e);
            }
            eprintln!(
                "[MiliKara-Supervisor] event=committed runtime_id={} pid={pid}",
                selection.as_ref().map(|s| s.runtime_id.as_str()).unwrap_or("unmanaged")
            );
        }
        *state.capability.lock().unwrap() = selection.as_ref().map(|s| s.token.clone());
        state.port.store(port, Ordering::SeqCst);
        let _ = win.eval(&format!("window.location.replace('http://127.0.0.1:{port}/');"));
        let status = child.wait();
        state.port.store(0, Ordering::SeqCst);
        *state.capability.lock().unwrap() = None;
        *state.child_pid.lock().unwrap() = None;
        if state.shutting_down.load(Ordering::SeqCst) {
            drain_backend(state, &mut child)?;
            break;
        }
        let code = status.map_err(|e| e.to_string())?.code();
        if code != Some(RESTART_EXIT_CODE) {
            let _ = drain_backend(state, &mut child);
            break;
        }
        drain_backend(state, &mut child)?;
        if let Some(b) = broker.as_mut() {
            // The old WebUI would otherwise show an alarming disconnect banner while hashing.
            let _ = win.eval(r#"{
                const wait = document.createElement('div');
                wait.style.cssText = 'position:fixed;inset:0;display:grid;place-content:center;z-index:2147483647;background:#101321;color:#eee;font:16px system-ui';
                wait.id = 'runtime-wait';
                wait.textContent = '正在校验运行环境并重新启动，请稍候…';
                document.body.appendChild(wait);
            }"#);
            b.send("restart")?;
        }
        attempted = false;
        thread::sleep(Duration::from_millis(250));
    }
    Ok(())
}

#[cfg_attr(not(windows), allow(unused_variables))]
fn drain_backend(state: &BackendState, child: &mut Child) -> Result<(), String> {
    #[cfg(windows)]
    {
        let h = {
            let mut g = state.job_handle.lock().unwrap();
            let v = *g;
            *g = 0;
            v
        };
        if h != 0 {
            let res = drain_job_and_child(h, child);
            close_job(h);
            return res;
        }
    }
    kill_process_tree(child.id());
    let _ = child.kill();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return Ok(()),
            Ok(None) => {}
            Err(e) => return Err(e.to_string()),
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err("无法确认旧进程树已退出，请关闭 MiliKara 后再试。".into());
        }
        thread::sleep(rem.min(Duration::from_millis(50)));
    }
}

#[cfg(windows)]
fn drain_job_and_child(job_handle: usize, child: &mut Child) -> Result<(), String> {
    unsafe {
        let job = job_handle as *mut _;
        win_job::TerminateJobObject(job, 1);
        for _ in 0..100 {
            // JOBOBJECT_BASIC_ACCOUNTING_INFORMATION.ActiveProcesses
            let mut accounting = [0u32; 12];
            if win_job::QueryInformationJobObject(
                job,
                1,
                accounting.as_mut_ptr() as *mut _,
                48,
                std::ptr::null_mut(),
            ) != 0
                && accounting[10] == 0
                && matches!(child.try_wait(), Ok(Some(_)))
            {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    Err("无法确认旧进程树已退出，请关闭 MiliKara 后再试。".into())
}

#[cfg(windows)]
fn close_job(job_handle: usize) {
    if job_handle != 0 {
        unsafe {
            let _ = win_job::CloseHandle(job_handle as *mut _);
        }
    }
}

fn show_splash_error(win: &tauri::WebviewWindow, title: &str, detail: &str) {
    let t = serde_json::to_string(title).unwrap_or_else(|_| "\"启动失败\"".into());
    let d = serde_json::to_string(detail).unwrap_or_else(|_| "\"未知错误\"".into());
    let _ = win.eval(&format!(
        "if (window.__milikaraShowError) window.__milikaraShowError({t}, {d}); else {{ document.body.replaceChildren(); document.body.style.cssText='padding:36px;white-space:pre-wrap'; document.body.textContent={t}+'\\n'+{d}; }}"
    ));
}

fn collect_logs(buf: &Arc<Mutex<VecDeque<String>>>) -> String {
    let guard = buf.lock().unwrap();
    guard.iter().cloned().collect::<Vec<_>>().join("\n")
}

fn locate_runtime() -> Result<RuntimeLayout, String> {
    if let Ok(custom) = env::var("MILIKARA_RUNTIME_ROOT") {
        let root = PathBuf::from(custom);
        if let Some(py) = python_in(&root) {
            let mode = read_install_mode(&root);
            return Ok(RuntimeLayout { root, python: py, install_mode: mode });
        }
    }

    let exe = env::current_exe().map_err(|e| format!("无法获取当前程序路径：{e}"))?;
    let exe_dir = exe.parent().ok_or("无效的程序所在目录")?;

    // 1. macOS .app layout: MiliKara.app/Contents/MacOS/MiliKara -> ../Resources/runtime
    if let Some(contents) = exe_dir.parent() {
        let mac_rt = contents.join("Resources").join("runtime");
        if let Some(py) = python_in(&mac_rt) {
            return Ok(RuntimeLayout {
                root: mac_rt,
                python: py,
                install_mode: "installed",
            });
        }
    }

    // 2. Flat directory layout (Windows Setup.exe install folder or Portable folder)
    if let Some(py) = python_in(exe_dir) {
        let mode = read_install_mode(exe_dir);
        return Ok(RuntimeLayout {
            root: exe_dir.to_path_buf(),
            python: py,
            install_mode: mode,
        });
    }

    Err(format!(
        "在应用目录中未找到 Python 运行时（已检查 {}）。请确认安装包解压完整，不要直接在压缩包内双击运行。",
        exe_dir.display()
    ))
}

fn python_in(root: &Path) -> Option<PathBuf> {
    let win_py = root.join("python").join("python.exe");
    if win_py.is_file() {
        return Some(win_py);
    }
    let unix_py = root.join("python").join("bin").join("python3");
    if unix_py.is_file() {
        return Some(unix_py);
    }
    None
}

fn norm_lexical(path: &Path) -> PathBuf {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            env::current_dir().map(|d| d.join(path)).unwrap_or_else(|_| path.to_path_buf())
        }
    });
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut s = resolved.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            s = stripped.to_string();
        }
        s = s.to_lowercase();
    }
    PathBuf::from(s)
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    let na = norm_lexical(a);
    let nb = norm_lexical(b);
    na == nb || na.starts_with(&nb) || nb.starts_with(&na)
}

fn read_install_mode(root: &Path) -> &'static str {
    let marker = root.join("install-mode.json");
    match fs::read_to_string(&marker) {
        Ok(raw) => match serde_json::from_str::<VersionFile>(&raw) {
            Ok(parsed) => {
                if parsed.install_mode.eq_ignore_ascii_case("installed") {
                    "installed"
                } else if parsed.install_mode.eq_ignore_ascii_case("portable") {
                    "portable"
                } else {
                    eprintln!(
                        "[MiliKara] Warning: unrecognized install_mode {:?} in {}; treating bundled models as read-only.",
                        parsed.install_mode,
                        marker.display()
                    );
                    "installed"
                }
            }
            Err(err) => {
                eprintln!(
                    "[MiliKara] Warning: failed to parse {} ({err}); treating bundled models as read-only.",
                    marker.display()
                );
                "installed"
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => "portable",
        Err(err) => {
            eprintln!(
                "[MiliKara] Warning: failed to read {} ({err}); treating bundled models as read-only.",
                marker.display()
            );
            "installed"
        }
    }
}

fn user_home_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(p) = env::var("USERPROFILE") {
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
    }
    if let Ok(p) = env::var("HOME") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(".")
}

fn kara_align_home() -> PathBuf {
    if let Ok(h) = env::var("KARA_ALIGN_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h.trim());
        }
    }
    user_home_dir().join(".kara_align")
}

fn parse_vkey(v: &str) -> Vec<u32> {
    let base = v.split('+').next().unwrap_or(v);
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in base.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(n) = cur.parse::<u32>() {
                nums.push(n);
            }
            cur.clear();
            if nums.len() == 4 {
                break;
            }
        }
    }
    if !cur.is_empty() && nums.len() < 4 {
        if let Ok(n) = cur.parse::<u32>() {
            nums.push(n);
        }
    }
    if nums.is_empty() { vec![0] } else { nums }
}

fn read_version_json(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let parsed: VersionFile = serde_json::from_str(&raw).ok()?;
    let v = parsed.version.trim().to_string();
    if v.is_empty() { None } else { Some(v) }
}

fn active_overlay_site_packages(home: &Path, runtime_root: &Path) -> Option<PathBuf> {
    let overlay_dir = home.join("app-overlay");
    let overlay_ver = read_version_json(&overlay_dir.join("version.json"))?;
    let site = overlay_dir.join("current").join("site-packages");
    if !site.join("kara_align").is_dir() {
        return None;
    }
    let bundled_ver = read_version_json(&runtime_root.join("version.json"))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    if parse_vkey(&overlay_ver) > parse_vkey(&bundled_ver) {
        Some(site)
    } else {
        None
    }
}

fn enriched_system_path(ffmpeg_bin: &Path) -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut parts = vec![ffmpeg_bin.to_string_lossy().into_owned()];
    if let Ok(existing) = env::var("PATH") {
        if !existing.is_empty() {
            parts.push(existing);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let home = user_home_dir();
        for extra in [
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
            home.join(".local/bin"),
            home.join(".npm-global/bin"),
        ] {
            if extra.is_dir() {
                parts.push(extra.to_string_lossy().into_owned());
            }
        }
    }
    parts.join(sep)
}

fn spawn_python(
    rt: &RuntimeLayout,
    port: u16,
    token: &str,
    log_tail: Arc<Mutex<VecDeque<String>>>,
    selection: Option<&runtime::Selection>,
) -> Result<Child, String> {
    let home = kara_align_home();
    let ffmpeg_dir = rt.root.join("ffmpeg").join("bin");
    let ffmpeg_exe = ffmpeg_dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
    let fontconfig = rt.root.join("ffmpeg").join("etc").join("fonts").join("fonts.conf");

    let mut cmd = Command::new(&rt.python);
    if let Some(s) = selection {
        cmd.args(["-I", "-B", "-X", "utf8"])
            .env("PYTHONSAFEPATH", "1")
            .env("MILIKARA_BOOT", &s.boot)
            .env("MILIKARA_PACKAGE", &s.runtime_id)
            .env("MILIKARA_CAPABILITY", &s.token)
            .env("MILIKARA_SESSION", &s.session)
            .env_remove("CUDA_VISIBLE_DEVICES").env_remove("HIP_VISIBLE_DEVICES")
            .env_remove("ROCR_VISIBLE_DEVICES");
        if s.vendor != "cpu" {
            cmd.env(if s.vendor == "rocm" { "HIP_VISIBLE_DEVICES" } else { "CUDA_VISIBLE_DEVICES" }, s.card.to_string());
        }
    }
    cmd.current_dir(&rt.root)
        .args([
            "-m",
            "kara_align.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--desktop",
            "--parent-pid",
            &std::process::id().to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("PYTHONHOME")
        .env_remove("VIRTUAL_ENV")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("MILIKARA_DESKTOP", "1")
        .env("MILIKARA_DESKTOP_TOKEN", token)
        .env("MILIKARA_RUNTIME_ROOT", &rt.root)
        .env("MILIKARA_INSTALL_MODE", rt.install_mode)
        .env("KARA_ALIGN_FONTS", rt.root.join("fonts"))
        .env("KARA_ALIGN_FFMPEG", ffmpeg_exe)
        .env("FONTCONFIG_FILE", fontconfig)
        .env("PATH", enriched_system_path(&ffmpeg_dir));

    cmd.env_remove("AUDIO_SEPARATOR_MODEL_DIR");
    if rt.install_mode == "installed" {
        let bundled_models = rt.root.join("models");
        cmd.env("KARA_ALIGN_BUNDLED_MODELS", &bundled_models);
        let safe_home = if paths_overlap(&home, &rt.root) || paths_overlap(&home, &bundled_models) {
            let fallback_user = user_home_dir().join(".kara_align");
            let chosen = if paths_overlap(&fallback_user, &rt.root)
                || paths_overlap(&fallback_user, &bundled_models)
            {
                env::temp_dir().join("milikara-home")
            } else {
                fallback_user
            };
            eprintln!(
                "[MiliKara] Warning: KARA_ALIGN_HOME {} overlaps app root {} or bundled models {}; redirecting to {}.",
                home.display(),
                rt.root.display(),
                bundled_models.display(),
                chosen.display()
            );
            cmd.env("KARA_ALIGN_HOME", &chosen);
            chosen
        } else {
            home.clone()
        };
        let gpu_runtime_dir = safe_home.join("gpu-runtime");
        let pycache_dir = safe_home.join("cache").join("pycache");
        let numba_dir = safe_home.join("cache").join("numba");
        let bad_pycache = env::var_os("PYTHONPYCACHEPREFIX")
            .map(PathBuf::from)
            .map(|p| p.as_os_str().is_empty() || paths_overlap(&p, &rt.root) || paths_overlap(&p, &gpu_runtime_dir))
            .unwrap_or(true);
        if bad_pycache {
            let _ = fs::create_dir_all(&pycache_dir);
            cmd.env("PYTHONPYCACHEPREFIX", &pycache_dir);
        }
        let bad_numba = env::var_os("NUMBA_CACHE_DIR")
            .map(PathBuf::from)
            .map(|p| p.as_os_str().is_empty() || paths_overlap(&p, &rt.root) || paths_overlap(&p, &gpu_runtime_dir))
            .unwrap_or(true);
        if bad_numba {
            let _ = fs::create_dir_all(&numba_dir);
            cmd.env("NUMBA_CACHE_DIR", &numba_dir);
        }
        if selection.is_some() {
            cmd.env("PYTHONSAFEPATH", "1");
        }
        let models_override = env::var_os("KARA_ALIGN_MODELS").map(PathBuf::from);
        match models_override {
            Some(ref m) if !m.as_os_str().is_empty() && !paths_overlap(m, &bundled_models) => {}
            Some(ref m) if !m.as_os_str().is_empty() => {
                let target = safe_home.join("models");
                eprintln!(
                    "[MiliKara] Warning: KARA_ALIGN_MODELS {} overlaps bundled models {}; redirecting to {}.",
                    m.display(),
                    bundled_models.display(),
                    target.display()
                );
                cmd.env("KARA_ALIGN_MODELS", target);
            }
            _ => {
                cmd.env("KARA_ALIGN_MODELS", safe_home.join("models"));
            }
        }
        if selection.is_some() || env::args().any(|a| a == "--force-cpu") { cmd.env_remove("PYTHONPATH"); }
        else if let Some(overlay_site) = active_overlay_site_packages(&safe_home, &rt.root) {
            cmd.env("PYTHONPATH", overlay_site);
        } else {
            cmd.env_remove("PYTHONPATH");
        }
    } else {
        if env::var_os("KARA_ALIGN_MODELS").is_none() {
            cmd.env("KARA_ALIGN_MODELS", rt.root.join("models"));
        }
        cmd.env_remove("PYTHONPATH");
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法启动 {}：{e}", rt.python.display()))?;

    if let Some(out) = child.stdout.take() {
        let sink = Arc::clone(&log_tail);
        thread::spawn(move || drain_lines(out, sink));
    }
    if let Some(err) = child.stderr.take() {
        let sink = Arc::clone(&log_tail);
        thread::spawn(move || drain_lines(err, sink));
    }
    Ok(child)
}

fn drain_lines<R: Read>(reader: R, sink: Arc<Mutex<VecDeque<String>>>) {
    let br = BufReader::new(reader);
    for line in br.lines().map_while(Result::ok) {
        let mut guard = sink.lock().unwrap();
        if guard.len() >= 60 {
            guard.pop_front();
        }
        guard.push_back(line);
    }
}

fn pick_free_port(first: u16, last: u16) -> Result<u16, String> {
    for port in first..=last {
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    Err(format!("本地端口 {first}–{last} 均被占用，请关闭占用端口的程序后重试。"))
}

fn wait_until_ready(
    child: &mut Child,
    port: u16,
    timeout: Duration,
    selection: Option<&runtime::Selection>,
    token: Option<&str>,
) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return false;
        }
        let path = if selection.is_some() { "/api/desktop/identity" } else { "/api/info" };
        let hdr_tok = if selection.is_some() { token } else { None };
        let req_deadline = deadline.min(Instant::now() + Duration::from_secs(5));
        if let Some((status, body)) = http_local_request_until(port, "GET", path, hdr_tok, req_deadline) {
            if status == 200 && selection.map_or(true, |s| s.matches(child.id(), &body))
                && matches!(child.try_wait(), Ok(None)) {
                return true;
            }
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            break;
        }
        thread::sleep(rem.min(Duration::from_millis(200)));
    }
    false
}

fn http_local_request(
    port: u16,
    method: &str,
    path: &str,
    token: Option<&str>,
    timeout: Duration,
) -> Option<(u16, String)> {
    http_local_request_until(port, method, path, token, Instant::now() + timeout)
}

fn http_local_request_until(
    port: u16,
    method: &str,
    path: &str,
    token: Option<&str>,
    deadline: Instant,
) -> Option<(u16, String)> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return None;
    }
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, rem).ok()?;
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return None;
    }
    let _ = stream.set_write_timeout(Some(rem));
    let tok_hdr = token
        .map(|t| format!("X-MiliKara-Desktop-Token: {t}\r\nX-MiliKara-Desktop: 1\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\nContent-Length: 0\r\nConnection: close\r\n{tok_hdr}\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;

    const MAX_RESP_BYTES: usize = 65_536;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return None;
        }
        let _ = stream.set_read_timeout(Some(rem.min(Duration::from_millis(250))));
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len() + n > MAX_RESP_BYTES {
                    return None;
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) => {
                if Instant::now() >= deadline {
                    return None;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    let raw = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = raw.split_once("\r\n\r\n")?;
    let status_line = head.lines().next()?;
    let code: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;
    Some((code, body.to_string()))
}

fn query_busy(port: u16, token: &str) -> Option<BusyResponse> {
    let (code, body) = http_local_request(port, "GET", "/api/desktop/busy", Some(token), Duration::from_millis(1200))?;
    if code != 200 {
        return None;
    }
    // Handle chunked or plain JSON body
    let trimmed = body.trim();
    let json_slice = if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}')) {
        &trimmed[s..=e]
    } else {
        trimmed
    };
    serde_json::from_str(json_slice).ok()
}

fn stop_backend(state: &BackendState) {
    let port = state.port.load(Ordering::SeqCst);
    if port > 0 {
        let _ = http_local_request(
            port,
            "POST",
            "/api/desktop/shutdown",
            Some(&state.token),
            Duration::from_millis(1000),
        );
    }
    let pid_opt = *state.child_pid.lock().unwrap();
    if let Some(pid) = pid_opt {
        thread::sleep(Duration::from_millis(400));
        #[cfg(windows)]
        {
            let h = *state.job_handle.lock().unwrap();
            if h != 0 {
                unsafe {
                    win_job::TerminateJobObject(h as *mut _, 1);
                }
            }
        }
        kill_process_tree(pid);
    }
}

fn kill_process_tree(pid: u32) -> bool {
    #[cfg(unix)]
    unsafe {
        let rc = libc::killpg(pid as i32, libc::SIGTERM);
        return rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let Ok(mut child) = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            eprintln!("[MiliKara-Supervisor] warning=taskkill_spawn_failed pid={pid}");
            return false;
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return status.success(),
                Ok(None) => {}
                Err(_) => return false,
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let _ = child.kill();
                let _ = child.wait();
                eprintln!("[MiliKara-Supervisor] warning=taskkill_timeout pid={pid}");
                return false;
            }
            thread::sleep(rem.min(Duration::from_millis(50)));
        }
    }
}

fn generate_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let addr = (&nanos as *const u128 as usize) as u128;
    format!("{:032x}", nanos ^ (pid << 64) ^ (addr << 17))
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;

    pub const JOB_OBJECT_EXTENDED_LIMIT_CLASS: i32 = 9;
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    pub struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: u32,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: u32,
        pub affinity: usize,
        pub priority_class: u32,
        pub scheduling_class: u32,
    }

    #[repr(C)]
    pub struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    pub struct JobObjectExtendedLimitInformation {
        pub basic_limit_information: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateJobObjectW(attrs: *const c_void, name: *const u16) -> *mut c_void;
        pub fn SetInformationJobObject(
            job: *mut c_void,
            info_class: i32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        pub fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        pub fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
        pub fn QueryInformationJobObject(job: *mut c_void, class: u32, data: *mut c_void, size: u32, len: *mut u32) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
        pub fn GetLastError() -> u32;
    }
}

#[cfg(windows)]
fn create_kill_on_close_job() -> usize {
    unsafe {
        let job = win_job::CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            eprintln!(
                "[MiliKara] Warning: CreateJobObjectW failed (win32 error={})",
                win_job::GetLastError()
            );
            return 0;
        }
        let mut info: win_job::JobObjectExtendedLimitInformation = std::mem::zeroed();
        info.basic_limit_information.limit_flags = win_job::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = win_job::SetInformationJobObject(
            job,
            win_job::JOB_OBJECT_EXTENDED_LIMIT_CLASS,
            &info as *const _ as *const _,
            std::mem::size_of::<win_job::JobObjectExtendedLimitInformation>() as u32,
        );
        if ok == 0 {
            let err = win_job::GetLastError();
            let _ = win_job::CloseHandle(job);
            eprintln!("[MiliKara] Warning: SetInformationJobObject failed (win32 error={err})");
            return 0;
        }
        job as usize
    }
}

#[cfg(windows)]
fn assign_child_to_job(job_handle: usize, child: &Child) -> bool {
    use std::os::windows::io::AsRawHandle;
    if job_handle == 0 {
        return false;
    }
    unsafe {
        let ok = win_job::AssignProcessToJobObject(job_handle as *mut _, child.as_raw_handle() as *mut _);
        if ok == 0 {
            eprintln!(
                "[MiliKara] Warning: AssignProcessToJobObject failed for pid={} (win32 error={})",
                child.id(),
                win_job::GetLastError()
            );
            return false;
        }
        true
    }
}
