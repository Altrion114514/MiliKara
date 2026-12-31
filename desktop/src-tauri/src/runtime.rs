use super::*;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};

#[derive(Deserialize)]
pub(super) struct Selection {
    pub python: PathBuf,
    pub runtime_id: String,
    pub boot: String,
    pub instance: String,
    pub version: String,
    pub vendor: String,
    pub card: u8,
    pub token: String,
    pub session: String,
}

impl Selection {
    pub fn matches(&self, pid: u32, body: &str) -> bool {
        let Some((start, end)) = body.find('{').zip(body.rfind('}')) else { return false };
        let Some(json) = body.get(start..=end) else { return false };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { return false };
        v["pid"] == pid && v["boot"] == self.boot && v["instance"] == self.instance
            && v["runtime_id"] == self.runtime_id && v["version"] == self.version
            && v["python"].as_str().map(Path::new) == Some(self.python.as_path())
    }

    pub fn recoverable(&self, attempted: bool) -> bool {
        !attempted && self.runtime_id != "cpu"
    }

    pub fn validate_path(&self, rt: &RuntimeLayout, home: &Path) -> Result<(), String> {
        let meta = fs::symlink_metadata(&self.python)
            .map_err(|_| format!("所选解释器不存在：{}", self.python.display()))?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x0400 != 0 {
                return Err("所选解释器是链接或重解析点，拒绝启动。".into());
            }
        }
        if !meta.is_file() {
            return Err("所选解释器不是普通文件，拒绝启动。".into());
        }
        let expected = if self.runtime_id == "cpu" {
            rt.root.join("python").join("python.exe")
        } else {
            if !self.runtime_id.starts_with("cuda-") && !self.runtime_id.starts_with("rocm-") {
                return Err("无效的加速包标识，拒绝启动。".into());
            }
            home.join("gpu-runtime")
                .join(&self.instance)
                .join(&self.runtime_id)
                .join("python")
                .join("python.exe")
        };
        let actual_norm = norm_lexical(&self.python);
        let expected_norm = norm_lexical(&expected);
        if actual_norm != expected_norm {
            return Err(format!(
                "解释器路径与所选环境不匹配（实际 {}，预期 {}）。",
                self.python.display(),
                expected.display()
            ));
        }
        Ok(())
    }
}

pub(super) fn managed(rt: &RuntimeLayout) -> bool {
    cfg!(windows) && rt.install_mode == "installed" && is_plan_a_install(&rt.root)
}

fn base(rt: &RuntimeLayout) -> Command {
    let home = kara_align_home();
    let safe_home = if paths_overlap(&home, &rt.root) {
        let fallback = user_home_dir().join(".kara_align");
        if paths_overlap(&fallback, &rt.root) {
            env::temp_dir().join("milikara-home")
        } else {
            fallback
        }
    } else {
        home
    };
    let pycache = safe_home.join("cache").join("pycache");
    let numba = safe_home.join("cache").join("numba");
    let _ = fs::create_dir_all(&pycache);
    let _ = fs::create_dir_all(&numba);

    let mut c = Command::new(&rt.python);
    c.args(["-I", "-B", "-X", "utf8", "-m", "kara_align.runtime_a"])
        .current_dir(&rt.root)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONSAFEPATH", "1")
        .env("PYTHONPYCACHEPREFIX", pycache)
        .env("NUMBA_CACHE_DIR", numba)
        .env("KARA_ALIGN_HOME", safe_home)
        .env("KARA_ALIGN_BUNDLED_MODELS", rt.root.join("models"));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

pub(super) fn check(rt: &RuntimeLayout, force: bool) -> Result<String, String> {
    let mut cmd = base(rt);
    cmd.arg("--check-runtime");
    if force { cmd.arg("--force-cpu"); }
    let out = cmd.output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub(super) fn broker_timeout(default_secs: u64) -> Duration {
    if let Ok(raw) = env::var("MILIKARA_BROKER_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            return Duration::from_secs(secs.clamp(2, 600));
        }
    }
    Duration::from_secs(default_secs)
}

// Keep the profile lock across the 42 transition. Only the trusted CPU broker reads
// the selection file. No filesystem-supplied command or overlay participates.
pub(super) struct Broker {
    child: Child,
    rx: Receiver<Result<String, String>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}
impl Broker {
    pub fn open(rt: &RuntimeLayout, force: bool) -> Result<Self, String> {
        let mut cmd = base(rt);
        cmd.arg("broker");
        if force { cmd.arg("--force-cpu"); }
        let child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().map_err(|e| e.to_string())?;
        Ok(Self::from_child(child))
    }

    fn from_child(mut child: Child) -> Self {
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(60)));
        let err_sink = Arc::clone(&stderr_tail);
        thread::spawn(move || drain_lines(stderr, err_sink));

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e.to_string()));
                        break;
                    }
                }
            }
        });
        Self { child, rx, stderr_tail }
    }

    pub fn send(&mut self, action: &str) -> Result<(), String> {
        let stdin = self.child.stdin.as_mut().ok_or_else(|| "运行环境管理进程输入已关闭".to_string())?;
        writeln!(stdin, "{action}").map_err(|e| e.to_string())?;
        stdin.flush().map_err(|e| e.to_string())
    }

    fn wait_bounded(&mut self, grace: Duration) -> Option<std::process::ExitStatus> {
        let deadline = Instant::now() + grace;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) => {}
                Err(_) => return None,
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            thread::sleep(rem.min(Duration::from_millis(50)));
        }
    }

    fn terminate_bounded(&mut self, grace: Duration) -> bool {
        self.child.stdin.take();
        if self.wait_bounded(grace).is_some() {
            return true;
        }
        let pid = self.child.id();
        let killed = kill_process_tree(pid);
        let _ = self.child.kill();
        let reaped = self.wait_bounded(Duration::from_secs(2)).is_some();
        if !reaped {
            eprintln!("[MiliKara-Supervisor] warning=broker_terminate_unconfirmed pid={pid} taskkill_ok={killed}");
        }
        reaped
    }

    fn line_with_timeout(&mut self, timeout: Duration, stage: &str) -> Result<String, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(err)) => {
                let reaped = self.terminate_bounded(Duration::from_secs(3));
                let msg = collect_logs(&self.stderr_tail);
                let suffix = if reaped { "" } else { "（未确认旧管理进程退出）" };
                Err(format!("读取内置 CPU 管理进程输出失败（{stage}）：{err}{suffix}\n{msg}"))
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = self.wait_bounded(Duration::from_secs(3));
                let msg = collect_logs(&self.stderr_tail);
                Err(format!("内置 CPU 管理进程退出（{stage}）。请关闭其他实例或修复安装。\n{msg}"))
            }
            Err(RecvTimeoutError::Timeout) => {
                let reaped = self.terminate_bounded(Duration::from_secs(3));
                let msg = collect_logs(&self.stderr_tail);
                let suffix = if reaped { "" } else { "（未确认旧管理进程退出）" };
                Err(format!("内置 CPU 管理进程在 {stage} 阶段超时（{} 秒）{suffix}。请检查磁盘占用或关闭其他实例后重试。\n{msg}", timeout.as_secs()))
            }
        }
    }

    pub fn select(&mut self) -> Result<Selection, String> {
        let line = self.line_with_timeout(broker_timeout(180), "select")?;
        serde_json::from_str(&line).map_err(|_| "运行环境响应无效".to_string())
    }

    pub fn commit(&mut self) -> Result<(), String> {
        self.send("commit")?;
        if self.line_with_timeout(broker_timeout(15), "commit")?.trim() != "committed" {
            return Err("运行环境提交失败".into());
        }
        Ok(())
    }
}
impl Drop for Broker {
    fn drop(&mut self) {
        self.terminate_bounded(Duration::from_secs(3));
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum LaunchOutcome {
    Committed,
    RecoverOnce,
    Fail(String),
}

pub(super) fn decide_launch_outcome(
    ready: bool,
    selection: &Selection,
    attempted: bool,
    log_tail: &str,
) -> LaunchOutcome {
    if ready {
        LaunchOutcome::Committed
    } else if selection.recoverable(attempted) {
        LaunchOutcome::RecoverOnce
    } else {
        LaunchOutcome::Fail(format!("启动超时、进程提前退出或身份不符。请检查安装。\n{log_tail}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    fn sample_sel(rid: &str, python: &str, boot: &str, instance: &str) -> Selection {
        serde_json::from_value(serde_json::json!({
            "python": python,
            "runtime_id": rid,
            "boot": boot,
            "instance": instance,
            "version": "1.3.0",
            "vendor": if rid == "cpu" { "cpu" } else { "cuda" },
            "card": 0,
            "token": "k",
            "session": "s"
        }))
        .unwrap()
    }

    #[test]
    fn binds_process_and_build() {
        let mut v = serde_json::json!({"pid":31,"boot":"new","instance":"a","version":"1","runtime_id":"cuda-test",
            "python":"root/python.exe","token":"k","session":"s","vendor":"cuda","card":0});
        let s: Selection = serde_json::from_value(v.clone()).unwrap();
        assert!(s.matches(31, &v.to_string()));
        assert!(!s.matches(32, &v.to_string()));
        assert!(!s.matches(31, r#"{"version":"1"}"#));
        for key in ["boot", "instance", "version", "runtime_id", "python"] {
            let mut other = v.clone();
            other[key] = "old".into();
            assert!(!s.matches(31, &other.to_string()));
        }
        assert!(s.recoverable(false));
        assert!(!s.recoverable(true));
        v["runtime_id"] = "cpu".into();
        assert!(!serde_json::from_value::<Selection>(v).unwrap().recoverable(false));
    }

    #[test]
    fn incomplete_selection_is_not_a_command() {
        assert!(serde_json::from_str::<Selection>(r#"{"python":"other"}"#).is_err());
    }

    #[test]
    fn validates_interpreter_path_and_blocks_escape() {
        let tmp = env::temp_dir().join(format!("mk-rt-val-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("app");
        let home = tmp.join("home");
        let cpu_py = root.join("python").join("python.exe");
        let gpu_py = home.join("gpu-runtime").join("inst1").join("cuda-a2").join("python").join("python.exe");
        let evil_py = tmp.join("evil").join("python.exe");
        for p in [&cpu_py, &gpu_py, &evil_py] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"stub").unwrap();
        }
        let rt = RuntimeLayout { root: root.clone(), python: cpu_py.clone(), install_mode: "installed" };
        assert!(sample_sel("cpu", &cpu_py.to_string_lossy(), "b1", "inst1").validate_path(&rt, &home).is_ok());
        assert!(sample_sel("cuda-a2", &gpu_py.to_string_lossy(), "b1", "inst1").validate_path(&rt, &home).is_ok());
        assert!(sample_sel("cpu", &evil_py.to_string_lossy(), "b1", "inst1").validate_path(&rt, &home).is_err());
        assert!(sample_sel("cuda-a2", &evil_py.to_string_lossy(), "b1", "inst1").validate_path(&rt, &home).is_err());
        assert!(sample_sel("other-pkg", &gpu_py.to_string_lossy(), "b1", "inst1").validate_path(&rt, &home).is_err());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rejects_stale_port_200_and_mismatched_identity() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { break };
                let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                if buf.starts_with(b"QUIT") {
                    break;
                }
                let body = r#"{"pid":999999,"boot":"stale-boot","instance":"inst1","runtime_id":"cuda-a2","version":"1.3.0","python":"C:/x/python.exe"}"#;
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = s.write_all(resp.as_bytes());
            }
        });
        #[cfg(windows)]
        let mut child = Command::new("cmd").args(["/c", "ping -n 3 127.0.0.1 >nul"]).spawn().unwrap();
        #[cfg(not(windows))]
        let mut child = Command::new("sleep").arg("3").spawn().unwrap();
        let sel = sample_sel("cuda-a2", "C:/x/python.exe", "expected-boot", "inst1");
        assert!(!wait_until_ready(&mut child, port, Duration::from_millis(700), Some(&sel), Some("tok")));
        let _ = child.kill();
        let _ = child.wait();
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.write_all(b"QUIT");
        }
        let _ = server.join();
    }

    #[cfg(windows)]
    #[test]
    fn early_exit_timeout_and_double_failure_recovery_semantics() {
        // 1. Early exit of GPU child -> recoverable once; CPU second failure -> terminal Fail with stderr.
        let mut early = Command::new("cmd").args(["/c", "exit /b 1"]).spawn().unwrap();
        let gpu_sel = sample_sel("cuda-a2", "C:/x/python.exe", "b1", "inst1");
        let ready = wait_until_ready(&mut early, 1, Duration::from_millis(500), Some(&gpu_sel), Some("t"));
        assert!(!ready);
        assert_eq!(decide_launch_outcome(ready, &gpu_sel, false, "boom"), LaunchOutcome::RecoverOnce);
        let cpu_sel = sample_sel("cpu", "C:/x/python.exe", "b2", "inst1");
        assert!(matches!(
            decide_launch_outcome(false, &cpu_sel, true, "cpu stderr detail"),
            LaunchOutcome::Fail(msg) if msg.contains("cpu stderr detail")
        ));

        // 2. Hanging GPU child -> ready timeout -> Terminated and reaped cleanly via Windows Job Object.
        let job = create_kill_on_close_job();
        assert!(job != 0);
        let mut hang = Command::new("cmd").args(["/c", "ping -n 30 127.0.0.1 >nul"]).spawn().unwrap();
        assert!(assign_child_to_job(job, &hang));
        let ready_hang = wait_until_ready(&mut hang, 1, Duration::from_millis(450), Some(&gpu_sel), Some("t"));
        assert!(!ready_hang);
        assert!(drain_job_and_child(job, &mut hang).is_ok());
        close_job(job);
        assert_eq!(decide_launch_outcome(ready_hang, &gpu_sel, false, "timeout"), LaunchOutcome::RecoverOnce);
    }

    #[test]
    fn broker_times_out_and_reaps_hanging_child() {
        #[cfg(windows)]
        let child = Command::new("cmd")
            .args(["/c", "ping -n 30 127.0.0.1 >nul"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        #[cfg(not(windows))]
        let child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut broker = Broker::from_child(child);
        let started = Instant::now();
        let res = broker.line_with_timeout(Duration::from_millis(400), "select");
        assert!(res.is_err() && res.unwrap_err().contains("超时"));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(matches!(broker.child.try_wait(), Ok(Some(_))));
    }

    #[test]
    fn broker_drains_large_stderr_without_deadlock() {
        #[cfg(windows)]
        let child = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "[Console]::Error.WriteLine('E' * 80000); [Console]::Out.WriteLine('{\"ok\":true}')",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        #[cfg(not(windows))]
        let child = Command::new("sh")
            .args(["-c", "python3 -c \"import sys; sys.stderr.write('E'*80000+'\\n'); sys.stderr.flush(); print('{\\\"ok\\\":true}')\""])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut broker = Broker::from_child(child);
        let line = broker.line_with_timeout(Duration::from_secs(10), "select").unwrap();
        assert_eq!(line.trim(), "{\"ok\":true}");
    }

    #[test]
    fn http_request_enforces_total_deadline_on_slow_drip_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n");
                for _ in 0..20 {
                    if s.write_all(b"x").is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(120));
                }
            }
        });
        let started = Instant::now();
        let res = http_local_request_until(port, "GET", "/api/info", None, Instant::now() + Duration::from_millis(450));
        assert!(res.is_none());
        assert!(started.elapsed() < Duration::from_millis(1500));
        let _ = server.join();
    }

    #[test]
    fn managed_detects_plan_a_even_when_runtimes_json_missing() {
        let tmp = env::temp_dir().join(format!("mk-plan-a-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        assert!(!is_plan_a_install(&tmp));

        fs::write(tmp.join("install-mode.json"), r#"{"install_mode":"installed","variant":"cpu"}"#).unwrap();
        assert!(!is_plan_a_install(&tmp));

        fs::write(tmp.join("install-mode.json"), r#"{"install_mode":"installed","variant":"cpu","runtime_mode":"managed"}"#).unwrap();
        assert!(is_plan_a_install(&tmp));

        fs::remove_file(tmp.join("install-mode.json")).unwrap();
        fs::write(tmp.join("version.json"), r#"{"version":"1.3.0","runtime_mode":"managed"}"#).unwrap();
        assert!(is_plan_a_install(&tmp));

        let _ = fs::remove_dir_all(&tmp);
    }
}
