"""Trusted base interpreter owns selection and the instance lock. Never load an overlay here."""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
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
                           mkdir, plain, require, required, safe_rmtree, sha, validate, win_io)

_STALE_DIR = re.compile(r"^(?:install|remove)-[0-9a-f]{16}$")
_PACK_DIR = re.compile(r"^(?:cuda|rocm)-[a-z0-9][a-z0-9_-]{0,63}$")


def save(path, data):
    io_path = win_io(path)
    with tempfile.NamedTemporaryFile(dir=win_io(path.parent), delete=False) as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(io_path)


def read(path):
    plain(path)
    return json.loads(win_io(path).read_bytes().decode("utf-8-sig"))


def _owner_of(path: Path) -> list[int]:
    st = plain(path, directory=True)
    return [st.st_dev, st.st_ino]


def _apply_cache_dirs(env: dict[str, str], *, home: Path | None = None, root: Path | None = None) -> None:
    try:
        safe_home = (home or store.home_dir()).resolve()
        protected = [safe_home / "gpu-runtime"]
        if root is not None:
            protected.append(root.resolve())
        elif env.get("MILIKARA_RUNTIME_ROOT", "").strip():
            protected.append(Path(env["MILIKARA_RUNTIME_ROOT"]).expanduser())
        for key, sub in (("NUMBA_CACHE_DIR", "numba"), ("PYTHONPYCACHEPREFIX", "pycache")):
            val = env.get(key, "").strip()
            if not val or any(store._paths_overlap(Path(val).expanduser(), p) for p in protected):
                target = safe_home / "cache" / sub
                target.mkdir(parents=True, exist_ok=True)
                env[key] = str(target)
    except OSError:
        pass


def environment(device, *, home: Path | None = None, root: Path | None = None):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "MILIKARA_DESKTOP_TOKEN",
                "MILIKARA_BOOT", "MILIKARA_SESSION", "MILIKARA_DESKTOP", "MILIKARA_PACKAGE",
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    _apply_cache_dirs(env, home=home, root=root)
    if device:
        env["HIP_VISIBLE_DEVICES" if device.startswith("rocm") else "CUDA_VISIBLE_DEVICES"] = device.split(":")[1]
    return env


@contextlib.contextmanager
def lease(folder):
    import msvcrt
    path = folder / "instance.lock"
    if win_io(path).exists():
        plain(path)
    try:
        f = win_io(path).open("a+b")
    except PermissionError as exc:
        raise Rejected("用户目录不可写，请检查目录权限") from exc
    with f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise Rejected("另一桌面实例或命令行正在使用运行环境，请先退出再试") from e
        yield  # Close releases the lock even on interrupted launch.


def _query_nvidia_driver() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        first = out.decode("utf8", "replace").strip().splitlines()
        return first[0].strip() if first else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def probe():
    import audio_separator
    import kara_align
    import torch
    import torchvision
    import transformers
    from transformers import Wav2Vec2ForCTC  # noqa: F401
    from importlib.metadata import version
    from audio_separator.separator import Separator  # noqa: F401

    site = Path(sys.executable).resolve().parent / "Lib/site-packages"
    paths = {p.__name__: p.__file__ for p in (kara_align, torch, torchvision, transformers, audio_separator)}
    require(all(Path(p).resolve().is_relative_to(site) for p in paths.values()), "依赖来源不一致")
    require(torchvision.ops.nms(torch.zeros(1, 4), torch.zeros(1), .5).tolist() == [0], "NMS 失败")
    vendor = sys.argv[2]
    hip, cuda = torch.version.hip, torch.version.cuda
    require((bool(hip), bool(cuda)) == (vendor == "rocm", vendor == "cuda"), "Torch 厂商错误")
    capability: list[int] = []
    arch = ""
    driver_version = ""
    if vendor != "cpu":
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            if vendor == "cuda":
                raise Rejected("未检测到可用的 NVIDIA 显卡或驱动过旧，请确认安装 NVIDIA 570 及以上驱动")
            raise Rejected("未检测到可用的 AMD 显卡或 ROCm 驱动不兼容，请更新 AMD 显卡驱动后重试")
        props = torch.cuda.get_device_properties(0)
        capability = list(torch.cuda.get_device_capability(0))
        if vendor == "cuda":
            require(capability[0] >= 5, f"当前 NVIDIA 显卡计算能力过低（sm_{capability[0]}{capability[1]}）")
            driver_version = _query_nvidia_driver()
        else:
            arch = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0].strip()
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
                          count=torch.cuda.device_count() if vendor != "cpu" else 0,
                          capability=capability, arch=arch, driver_version=driver_version, matrix=3680, nms=True)))


def preflight(exe, vendor, card, check, *, timeout: float = 120.0,
              home: Path | None = None, root: Path | None = None):
    from .procs import kill_tree

    cmd = [str(exe), "-I", "-B", "-X", "utf8", "-m", "kara_align.runtime_a", "probe", vendor]
    env = environment(f"{vendor}:{card}" if vendor != "cpu" else "", home=home, root=root)
    with subprocess.Popen(cmd, cwd=win_io(exe.parent), env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        deadline = time.monotonic() + timeout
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
                kill_tree(child)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
        require(child.returncode == 0, "算子检测失败，请检查驱动与设备。" + err.decode("utf8", "replace")[-300:])
        data = json.loads(out.splitlines()[-1])
        require(data["pid"] == child.pid and os.path.samefile(data["executable"], exe) and data["app"] == __version__,
                "探测进程身份不匹配")
        return data


class Manager:
    def __init__(self, root, home=None):
        self.root = root.resolve()
        self.home = (home or store.home_dir()).resolve()
        require(not store._paths_overlap(self.home, self.root), "用户目录与应用目录交叠，请更改 KARA_ALIGN_HOME")
        config = read(self.root / "runtimes.json")
        self.build = config["build_id"]
        self.instance = sha(os.path.normcase(str(self.root)).encode())[:16]
        self.packs = {}
        self.pins: dict[str, str] = {}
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
            self.pins[rid] = pin
        try:
            win_io(self.home).mkdir(parents=True, exist_ok=True)
            base = self.home / "gpu-runtime"
            if os.environ.get("KARA_ALIGN_MODELS"):
                require(not store._paths_overlap(base, Path(os.environ["KARA_ALIGN_MODELS"]).expanduser()),
                        "运行环境与模型目录交叠")
            self.base = mkdir(base)
            self.folder = mkdir(self.base / self.instance)
        except PermissionError as exc:
            raise Rejected("用户目录不可写，请检查目录权限") from exc
        self.file = self.folder / "selection.json"
        self.overlay = (self.home / "app-overlay").exists()

    def state(self):
        default = dict(build=self.build, current="cpu", previous="cpu", pending=None, failed=None, card=0)
        if not win_io(self.file).exists():
            return default
        try:
            s = read(self.file)
            if s.get("build") != self.build:
                old = s.get("build")
                return dict(default, error=f"基础安装已变更为 {self.build}（原选择属于 {old}），已切回内置 CPU；请使用匹配的新加速包。")
            if (s["current"] in {"cpu", *self.packs}
                    and s["pending"] in {None, "cpu", *self.packs} and type(s["card"]) is int
                    and 0 <= s["card"] <= 63):
                return s
        except (ValueError, TypeError, KeyError, OSError):
            pass
        return dict(default, error="选择文件损坏，已恢复内置 CPU")

    def folder_for(self, rid):
        require(rid in self.packs, "未知运行时")
        return self.folder / rid

    def _owned_dir(self, path: Path, marker: Path) -> list[int]:
        owner = read(marker)
        require(isinstance(owner, list) and len(owner) == 2 and all(type(x) is int for x in owner),
                "目录归属记录无效，拒绝操作")
        st = plain(path, directory=True)
        require([st.st_dev, st.st_ino] == owner, "目录已替换，拒绝操作")
        return owner

    def verify(self, rid, check=lambda: None):
        plain(self.base, directory=True)
        plain(self.folder, directory=True)
        path = self.folder_for(rid)
        self._owned_dir(path, self.folder / (rid + ".owner"))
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

    def last_probe(self, rid):
        try:
            record = read(self.folder / (rid + ".probe"))
            if record["sha256"] == self.packs[rid]["sha256"] and type(record.get("card")) is int:
                return record["card"], record["probe"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None, None

    def test(self, rid, card, check, *, timeout: float = 120.0):
        m = self.packs[rid]
        result = preflight(self.verify(rid, check), m["vendor"], card, check,
                           timeout=timeout, home=self.home, root=self.root)
        require(all(result[k] == m[k] for k in ("python", "torch", "torchvision", "transformers", "separator")),
                "依赖版本不匹配")
        if m["vendor"] == "rocm" and result.get("arch"):
            arch = result["arch"].lower()
            allowed = [str(a).lower() for a in m["architectures"]]
            require(any(arch == a or arch.startswith(a) for a in allowed),
                    f"当前 AMD 显卡架构 {result['arch']} 不在此加速包支持列表中")
        check()
        save(self.folder / (rid + ".probe"), dict(card=card, sha256=m["sha256"], probe=result))
        return result

    def clear(self, rid):
        m = self.packs[rid]
        cache = self.folder / ("cache-" + rid)
        if not win_io(cache).exists():
            return
        plain(cache, directory=True)
        for p in m["parts"]:
            path = cache / p["name"]
            for item in (path, path.with_suffix(".etag")):
                win_io(item).unlink(missing_ok=True)
        try:
            win_io(cache).rmdir()
        except OSError:
            pass

    def obsolete_packs(self) -> list[str]:
        """Return owned runtime directories belonging to another base build_id."""
        found: list[str] = []
        if not win_io(self.folder).exists():
            return found
        for entry in sorted(win_io(self.folder).iterdir(), key=lambda p: p.name):
            name = entry.name
            if name in self.packs or not _PACK_DIR.fullmatch(name):
                continue
            marker = self.folder / (name + ".owner")
            if not win_io(marker).exists():
                continue
            try:
                self._owned_dir(entry, marker)
                found.append(name)
            except (OSError, Rejected):
                continue
        return found

    def reclaim_stale(self) -> list[str]:
        """Safely reclaim interrupted install-* / remove-* directories verified by owner markers."""
        reclaimed: list[str] = []
        if not win_io(self.folder).exists():
            return reclaimed
        for entry in list(win_io(self.folder).iterdir()):
            name = entry.name
            if not _STALE_DIR.fullmatch(name):
                continue
            marker = self.folder / (name + ".owner")
            if not win_io(marker).exists():
                continue
            try:
                owner = read(marker)
                require(isinstance(owner, list) and len(owner) == 2 and all(type(x) is int for x in owner),
                        "无效的归属记录")
                safe_rmtree(entry, expected_owner=owner)
                win_io(marker).unlink(missing_ok=True)
                reclaimed.append(name)
            except (OSError, Rejected):
                continue
        return reclaimed

    def remove(self, rid):
        s = self.state()
        require(rid not in (s["current"], s["pending"], os.getenv("MILIKARA_PACKAGE")), "请先切回 CPU")
        require(not s["pending"], "切换中，请等待")
        if rid in self.packs:
            path = self.folder / rid
        elif _PACK_DIR.fullmatch(rid) and rid in self.obsolete_packs():
            path = self.folder / rid
        else:
            raise Rejected("未知运行时")
        marker = self.folder / (rid + ".owner")
        owner = self._owned_dir(path, marker)
        tomb_name = "remove-" + secrets.token_hex(8)
        tomb = self.folder / tomb_name
        tomb_marker = self.folder / (tomb_name + ".owner")
        save(tomb_marker, owner)
        try:
            win_io(path).rename(win_io(tomb))
        except OSError as exc:
            win_io(tomb_marker).unlink(missing_ok=True)
            raise Rejected("加速包文件正被占用，请关闭相关进程后重试") from exc
        try:
            st = plain(tomb, directory=True)
            require([st.st_dev, st.st_ino] == owner, "目录已替换，拒绝清理")
        except Exception:
            raise
        win_io(marker).unlink(missing_ok=True)
        win_io(self.folder / (rid + ".probe")).unlink(missing_ok=True)
        try:
            safe_rmtree(tomb, expected_owner=owner)
            win_io(tomb_marker).unlink(missing_ok=True)
        except PermissionError as exc:
            raise Rejected("部分加速包文件正被占用，已隔离待下次启动自动回收") from exc
        except OSError as exc:
            raise Rejected("清理加速包失败，已隔离待下次启动自动回收") from exc

    def install(self, rid, card, local, mirror, check, progress):
        m = self.packs[rid]
        path = self.folder_for(rid)
        require(not win_io(path).exists(), "包已安装，请直接预检或先卸载")
        self.reclaim_stale()
        try:
            cache = mkdir(self.folder / ("cache-" + rid))
        except PermissionError as exc:
            raise Rejected("用户目录不可写，请检查目录权限") from exc
        have = sum(min(plain(cache / p["name"]).st_size, p["bytes"]) for p in m["parts"]
                   if win_io(cache / p["name"]).exists())
        require(shutil.disk_usage(win_io(self.folder)).free >= required(m, not local, have), "用户目录所在磁盘空间不足")
        if local:
            require(win_io(local).is_file(), f"所选文件夹中未找到清单文件 {rid}.json")
            plain(local)
            require(digest(local, check) == self.pins[rid], "离线清单与基础版不匹配")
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
                          lambda n: progress("下载", offset + n, m["bytes"]))
                    offset += p["bytes"]
        tmp_name = "install-" + secrets.token_hex(8)
        tmp = self.folder / tmp_name
        tmp_marker = self.folder / (tmp_name + ".owner")
        tmp_owner = None
        try:
            mkdir(tmp)
            tmp_owner = _owner_of(tmp)
            save(tmp_marker, tmp_owner)
            archive = tmp / "runtime.zip"
            count = 0

            def advance(n):
                nonlocal count
                count += n
                progress(phase, count, total)

            phase, total = "校验", m["bytes"]
            assemble(folder, archive, m, check, advance)
            stage = mkdir(tmp / "stage")
            phase, total, count = "解压", m["unpacked"], 0
            extract(archive, stage, m, check, advance)
            check()
            stage_owner = _owner_of(stage)
            rid_marker = self.folder / (rid + ".owner")
            save(rid_marker, stage_owner)
            try:
                win_io(stage).rename(win_io(path))
            except Exception:
                if not win_io(path).exists():
                    win_io(rid_marker).unlink(missing_ok=True)
                raise
        except InterruptedError:
            raise
        except PermissionError as exc:
            raise Rejected("用户目录不可写或文件被占用，请检查权限后重试") from exc
        finally:
            if tmp_owner is not None and win_io(tmp).exists():
                try:
                    safe_rmtree(tmp, expected_owner=tmp_owner)
                    win_io(tmp_marker).unlink(missing_ok=True)
                except (OSError, Rejected):
                    pass
            elif not win_io(tmp).exists():
                win_io(tmp_marker).unlink(missing_ok=True)
        self.clear(rid)
        progress("预检", 0, 0)
        return self.test(rid, card, check)


def broker(manager, force):
    manager.reclaim_stale()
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
        manager.reclaim_stale()
        s = manager.start(force=force)
        env = environment("" if s["vendor"] == "cpu" else f'{s["vendor"]}:{s["card"]}',
                          home=manager.home, root=root)
        env["MILIKARA_PACKAGE"] = s["runtime_id"]
        return subprocess.call([s["python"], "-I", "-B", "-X", "utf8", "-m", "kara_align.cli",
                                *(a for a in args[1:] if a != "--force-cpu")], env=env)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Rejected as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
