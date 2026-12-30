use super::*;
use std::process::ChildStdout;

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
}

pub(super) fn managed(rt: &RuntimeLayout) -> bool {
    cfg!(windows) && rt.install_mode == "installed" && rt.root.join("runtimes.json").is_file()
}

fn base(rt: &RuntimeLayout) -> Command {
    let mut c = Command::new(&rt.python);
    c.args(["-I", "-B", "-X", "utf8", "-m", "kara_align.runtime_a"])
        .current_dir(&rt.root)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env("KARA_ALIGN_HOME", kara_align_home())
        .env("KARA_ALIGN_BUNDLED_MODELS", rt.root.join("models"));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

pub(super) fn check(rt: &RuntimeLayout, force: bool) -> Result<String,String> {
    let mut cmd = base(rt);
    cmd.arg("--check-runtime");
    if force { cmd.arg("--force-cpu"); }
    let out = cmd.output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// Keep the profile lock across the 42 transition. Only the trusted CPU broker reads
// the selection file. No filesystem-supplied command or overlay participates.
pub(super) struct Broker {
    child: Child,
    output: BufReader<ChildStdout>,
}
impl Broker {
    pub fn open(rt: &RuntimeLayout, force: bool) -> Result<Self,String> {
        let mut cmd = base(rt);
        cmd.arg("broker");
        if force { cmd.arg("--force-cpu"); }
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().map_err(|e| e.to_string())?;
        let output = BufReader::new(child.stdout.take().unwrap());
        Ok(Self { child, output })
    }

    pub fn send(&mut self, action: &str) -> Result<(),String> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{action}").map_err(|e| e.to_string())
    }

    fn line(&mut self) -> Result<String,String> {
        let mut line = String::new();
        if self.output.read_line(&mut line).map_err(|e|e.to_string())? == 0 {
            let mut msg = String::new();
            let _ = self.child.stderr.as_mut().unwrap().read_to_string(&mut msg);
            return Err(format!("内置 CPU 管理进程退出。请关闭其他实例或修复安装。\n{msg}"));
        }
        Ok(line)
    }

    pub fn select(&mut self) -> Result<Selection,String> {
        serde_json::from_str(&self.line()?).map_err(|_| "运行环境响应无效".to_string())
    }

    pub fn commit(&mut self) -> Result<(),String> {
        self.send("commit")?;
        if self.line()?.trim() != "committed" { return Err("运行环境提交失败".into()); }
        Ok(())
    }
}
impl Drop for Broker {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binds_process_and_build() {
        let mut v = serde_json::json!({"pid":31,"boot":"new","instance":"a","version":"1","runtime_id":"cuda-test",
            "python":"root/python.exe","token":"k","session":"s","vendor":"cuda","card":0});
        let s: Selection = serde_json::from_value(v.clone()).unwrap();
        assert!(s.matches(31,&v.to_string()));
        assert!(!s.matches(32,&v.to_string()));
        assert!(!s.matches(31,r#"{"version":"1"}"#));
        for key in ["boot","instance","version","runtime_id","python"] {
            let mut other = v.clone();
            other[key] = "old".into();
            assert!(!s.matches(31,&other.to_string()));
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
}
