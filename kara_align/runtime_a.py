"""Trusted base interpreter owns selection and the instance lock. Never load an overlay here."""
from __future__ import annotations

import contextlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import __version__
from .project import store
from .runtime_pack import (ENTRY, ID, Rejected, assemble, digest, encode, extract, fetch, inventory,
                           mkdir, plain, require, required, sha, validate)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def read(path):
    plain(path)
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def environment(device):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "MILIKARA_DESKTOP_TOKEN",
                "MILIKARA_BOOT", "MILIKARA_SESSION", "MILIKARA_DESKTOP", "MILIKARA_PACKAGE",
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(key, None)
    if device:
        env["HIP_VISIBLE_DEVICES" if device.startswith("rocm") else "CUDA_VISIBLE_DEVICES"] = device.split(":")[1]
    return env


@contextlib.contextmanager
def lease(folder):
    import msvcrt
    path = folder / "instance.lock"
    if path.exists():
        plain(path)
    with path.open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise Rejected("另一桌面实例或命令行正在使用运行环境，请先退出再试") from e
        yield  # Close releases the lock even on interrupted launch.


def probe():
    import audio_separator
    import kara_align
    import torch
    import torchvision
    import transformers
    from transformers import Wav2Vec2ForCTC
    from importlib.metadata import version
    from audio_separator.separator import Separator

    site = Path(sys.executable).resolve().parent / "Lib/site-packages"
    paths = {p.__name__: p.__file__ for p in (kara_align, torch, torchvision, transformers, audio_separator)}
    require(all(Path(p).resolve().is_relative_to(site) for p in paths.values()), "依赖来源不一致")
    require(torchvision.ops.nms(torch.zeros(1, 4), torch.zeros(1), .5).tolist() == [0], "NMS 失败")
    vendor = sys.argv[2]
    hip, cuda = torch.version.hip, torch.version.cuda
    require((bool(hip), bool(cuda)) == (vendor == "rocm", vendor == "cuda"), "Torch 厂商错误")
    device = "cpu" if vendor == "cpu" else "cuda:0"
    x = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
    y = x @ x.T
    if vendor != "cpu":
        torch.cuda.synchronize(0)
    require(y.sum().item() == 3680, "矩阵运算失败")
    print(json.dumps(dict(pid=os.getpid(), python=platform.python_version(), executable=sys.executable,
                          paths=paths, vendor=vendor, hip=hip, cuda=cuda, app=__version__,
                          torch=torch.__version__, torchvision=torchvision.__version__,
                          transformers=transformers.__version__, separator=version("audio-separator"),
                          device=torch.cuda.get_device_name(0) if vendor != "cpu" else "CPU",
                          count=torch.cuda.device_count(), matrix=3680, nms=True)))


def preflight(exe, vendor, card, check):
    cmd = [str(exe), "-I", "-B", "-X", "utf8", "-m", "kara_align.runtime_a", "probe", vendor]
    with subprocess.Popen(cmd, cwd=exe.parent, env=environment(f"{vendor}:{card}" if vendor != "cpu" else ""),
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        deadline = time.monotonic() + 120
        try:
            while True:
                check()
                require(time.monotonic() < deadline, "预检超时，请检查显卡驱动")
                try:
                    out, err = child.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
        require(child.returncode == 0, "算子检测失败，请检查驱动与设备。" + err.decode("utf8", "replace")[-300:])
        data = json.loads(out.splitlines()[-1])
        require(data["pid"] == child.pid and Path(data["executable"]) == exe and data["app"] == __version__,
                "探测进程身份不匹配")
        return data


class Manager:
    def __init__(self, root, home=None):
        self.root = root.resolve()
        home = (home or store.home_dir()).resolve()
        require(not store._paths_overlap(home, self.root), "用户目录与应用目录交叠，请更改 KARA_ALIGN_HOME")
        config = read(self.root / "runtimes.json")
        self.build = config["build_id"]
        self.instance = sha(os.path.normcase(str(self.root)).encode())[:16]
        self.packs = {}
        for rid, pin in config["pins"].items():
            require(ID.fullmatch(rid), "无效包名")
            path = self.root / (rid + ".json")
            plain(path)
            raw = path.read_bytes()
            require(sha(raw) == pin, "内置清单损坏，请修复安装")
            m = json.loads(raw)
            validate(m, self.build, config["wheel_sha256"], __version__)
            require(rid == m["runtime_id"], "包身份错误")
            self.packs[rid] = m
        home.mkdir(parents=True, exist_ok=True)
        base = home / "gpu-runtime"
        if os.environ.get("KARA_ALIGN_MODELS"):
            require(not store._paths_overlap(base, Path(os.environ["KARA_ALIGN_MODELS"]).expanduser()),
                    "运行环境与模型目录交叠")
        self.folder = mkdir(mkdir(base) / self.instance)
        self.file = self.folder / "selection.json"
        self.overlay = (home / "app-overlay").exists()

    def state(self):
        default = dict(build=self.build, current="cpu", previous="cpu", pending=None, failed=None, card=0)
        if not self.file.exists():
            return default
        try:
            s = read(self.file)
            if (s["build"] == self.build and s["current"] in {"cpu", *self.packs}
                    and s["pending"] in {None, "cpu", *self.packs} and type(s["card"]) is int
                    and 0 <= s["card"] <= 63):
                return s
        except (ValueError, TypeError, KeyError, OSError):
            pass
        return dict(default, error="选择损坏或基座已更新，已使用内置 CPU")

    def folder_for(self, rid):
        require(rid in self.packs, "未知运行时")
        return self.folder / rid

    def verify(self, rid, check=lambda: None):
        path = self.folder_for(rid)
        require(inventory(path, check) == self.packs[rid]["files"], "加速包缺失或被改动，请重新导入")
        return path / ENTRY

    def start(self, session="", force=False, readonly=False):
        s = self.state()
        rid = s["current"]
        reason = s.get("error") or "已提交的选择"
        if force:
            reason = "强制使用内置 CPU"
            rid = "cpu"
        elif s["pending"] and not readonly:
            if session and s.get("transaction") == sha(session.encode()):
                rid, reason = s["pending"], "等待新进程确认"
            else:
                rid, reason = "cpu", "激活中断，已恢复 CPU"
        try:
            exe = self.root / ENTRY if rid == "cpu" else self.verify(rid)
        except (OSError, Rejected):
            rid, reason, exe = "cpu", "完整性检查失败，已恢复 CPU", self.root / ENTRY
        if rid == "cpu" and not readonly and (force or (s["pending"] or s["current"] != "cpu")
                                              and reason != "等待新进程确认"):
            self.fail(s["pending"] or s["current"], reason)
        card = s.get("next_card", 0) if reason == "等待新进程确认" else s["card"]
        require(type(card) is int and 0 <= card < 64, "无效设备")
        return dict(ok=True, runtime_id=rid, python=str(exe), runtime_root=str(self.root),
                    install_mode="installed", instance=self.instance, version=__version__, reason=reason,
                    inference_verified=False, overlay_skipped=self.overlay, card=card,
                    vendor="cpu" if rid == "cpu" else self.packs[rid]["vendor"])

    def fail(self, rid, reason):
        save(self.file, dict(build=self.build, current="cpu", previous="cpu", pending=None, card=0,
                             failed=rid if rid != "cpu" else None, error=reason))

    def activate(self, rid, card, session):
        require(session and type(card) is int and 0 <= card < 64, "无效会话或设备")
        if rid != "cpu":
            require(rid in self.packs and self.checked(rid, card), "请先对目标显卡执行预检")
        s = self.state()
        require(not s["pending"], "切换中，请等待")
        save(self.file, dict(s, pending=rid, transaction=sha(session.encode()), next_card=card))

    def commit(self, selection, session):
        s = self.state()
        if s["pending"]:
            require(s["pending"] == selection["runtime_id"] and s["transaction"] == sha(session.encode()),
                    "切换事务已失效")
            save(self.file, dict(build=self.build, current=s["pending"], previous=s["current"],
                                 pending=None, failed=None, card=selection["card"]))

    def checked(self, rid, card):
        try:
            record = read(self.folder / (rid + ".probe"))
            if record["sha256"] == self.packs[rid]["sha256"] and record["card"] == card:
                return record["probe"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def test(self, rid, card, check):
        m = self.packs[rid]
        result = preflight(self.verify(rid, check), m["vendor"], card, check)
        require(all(result[k] == m[k] for k in ("python", "torch", "torchvision", "transformers", "separator")),
                "依赖版本不匹配")
        check()
        save(self.folder / (rid + ".probe"), dict(card=card, sha256=m["sha256"], probe=result))
        return result

    def clear(self, rid):
        m = self.packs[rid]
        cache = mkdir(self.folder / ("cache-" + rid))
        for p in m["parts"]:
            path = cache / p["name"]
            for item in (path, path.with_suffix(".etag")):
                item.unlink(missing_ok=True)
        cache.rmdir()

    def remove(self, rid):
        s = self.state()
        require(rid not in (s["current"], s["pending"], os.getenv("MILIKARA_PACKAGE")), "请先切回 CPU")
        path = self.folder_for(rid)
        marker = self.folder / (rid + ".owner")
        owner = read(marker)
        st = plain(path, directory=True)
        require([st.st_dev, st.st_ino] == owner and not s["pending"], "目录已替换，拒绝清理")
        tomb = self.folder / ("remove-" + secrets.token_hex(8))
        path.rename(tomb)
        st = plain(tomb, directory=True)
        require([st.st_dev, st.st_ino] == owner, "目录已替换，拒绝清理")
        shutil.rmtree(tomb)
        marker.unlink()
        (self.folder / (rid + ".probe")).unlink(missing_ok=True)

    def install(self, rid, card, local, mirror, check, progress):
        m = self.packs[rid]
        path = self.folder_for(rid)
        require(not path.exists(), "包已安装，请直接预检或先卸载")
        cache = mkdir(self.folder / ("cache-" + rid))
        have = sum(min(plain(cache / p["name"]).st_size, p["bytes"]) for p in m["parts"]
                   if (cache / p["name"]).exists())
        require(shutil.disk_usage(self.folder).free >= required(m, not local, have), "用户目录所在磁盘空间不足")
        if local:
            require(digest(local, check) == sha(encode(m)), "离线清单与基础版不匹配")
            folder = local.parent
        else:
            import httpx
            urls = m["sources"]
            require(0 <= mirror < len(urls), "此版本没有该下载源，请离线导入")
            folder = cache
            with httpx.Client(timeout=15) as client:
                offset = 0
                for p in m["parts"]:
                    fetch(client, urls[mirror:] + urls[:mirror], p, cache / p["name"], check,
                          lambda n: progress("下载", offset+n, m["bytes"]))
                    offset += p["bytes"]
        with tempfile.TemporaryDirectory(dir=self.folder, prefix="install-") as tmp:
            archive = Path(tmp) / "runtime.zip"
            count = 0
            def advance(n):
                nonlocal count
                count += n
                progress(phase, count, total)
            phase, total = "校验", m["bytes"]
            assemble(folder, archive, m, check, advance)
            stage = mkdir(Path(tmp) / "stage")
            phase, total, count = "解压", m["unpacked"], 0
            extract(archive, stage, m, check, advance)
            check()
            st = stage.stat()
            save(self.folder / (rid + ".owner"), [st.st_dev, st.st_ino])
            stage.rename(path)
        self.clear(rid)
        progress("预检", 0, 0)
        return self.test(rid, card, check)


def broker(manager, force):
    session = secrets.token_hex(32)
    while True:
        item = manager.start(session, force)
        force = False
        item.update(boot=secrets.token_hex(32), token=secrets.token_hex(32), session=session)
        print(json.dumps(item), flush=True)
        command = sys.stdin.readline().strip()
        if command == "fail":
            manager.fail(item["runtime_id"], "后端未通过就绪验证，已恢复内置 CPU")
            continue
        if command != "commit":
            return
        manager.commit(item, session)
        print("committed", flush=True)
        if sys.stdin.readline().strip() != "restart":
            return


def main(args):
    if args[0] == "probe":
        probe()
        return 0
    root = Path(sys.executable).resolve().parents[1]
    os.environ.update(MILIKARA_RUNTIME_ROOT=str(root), MILIKARA_INSTALL_MODE="installed",
                      KARA_ALIGN_BUNDLED_MODELS=str(root / "models"))
    marker = read(root / "install-mode.json")
    require(marker["install_mode"] == "installed" and marker["variant"] == "cpu", "安装标记不匹配")
    manager = Manager(root)
    force = "--force-cpu" in args
    if "--check-runtime" in args:
        print(json.dumps(manager.start(force=force, readonly=True)))
        return 0
    with lease(manager.folder):
        if args[0] == "broker":
            broker(manager, force)
            return 0
        s = manager.start(force=force)
        env = environment("" if s["vendor"] == "cpu" else f'{s["vendor"]}:{s["card"]}')
        env["MILIKARA_PACKAGE"] = s["runtime_id"]
        return subprocess.call([s["python"], "-I", "-B", "-X", "utf8", "-m", "kara_align.cli",
                                *(a for a in args[1:] if a != "--force-cpu")], env=env)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Rejected as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
