"""Trusted base interpreter owns selection and the instance lock. Never load an overlay here."""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import secrets
import shutil
import stat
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
    def __init__(self, root, home=None, *, strict_manifests: bool = True):
        self.root = root.resolve()
        self.home = (home or store.home_dir()).resolve()
        require(not store._paths_overlap(self.home, self.root), "用户目录与应用目录交叠，请更改 KARA_ALIGN_HOME")
        self.instance = sha(os.path.normcase(str(self.root)).encode())[:16]
        self.packs: dict[str, dict] = {}
        self.pins: dict[str, str] = {}
        self.manifest_errors: dict[str, str] = {}
        self.reclaim_warnings: list[str] = []
        self._revoked_rids: set[str] = set()
        self.build = "degraded"
        try:
            config = read(self.root / "runtimes.json")
            require(
                isinstance(config, dict)
                and isinstance(config.get("build_id"), str) and bool(config["build_id"])
                and isinstance(config.get("wheel_sha256"), str)
                and isinstance(config.get("pins"), dict),
                "内置运行时索引无效，请修复安装",
            )
            self.build = config["build_id"]
            wheel_sha = config["wheel_sha256"]
            raw_pins = config["pins"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if strict_manifests:
                raise
            raw_pins = {}
            wheel_sha = ""
            self.manifest_errors["runtimes.json"] = "内置运行时索引缺失或损坏，已禁用加速包并恢复内置 CPU，请修复安装"

        for rid, pin in raw_pins.items():
            try:
                require(isinstance(rid, str) and bool(ID.fullmatch(rid)) and isinstance(pin, str), "无效包名")
                path = self.root / (rid + ".json")
                plain(path)
                raw = path.read_bytes()
                require(sha(raw) == pin, "内置清单损坏，请修复安装")
                m = json.loads(raw.decode("utf-8-sig"))
                require(isinstance(m, dict), "内置清单格式无效")
                validate(m, self.build, wheel_sha, __version__)
                require(rid == m["runtime_id"], "包身份错误")
                self.packs[rid] = m
                self.pins[rid] = pin
            except (OSError, ValueError, TypeError, KeyError) as exc:
                if strict_manifests:
                    raise
                self.manifest_errors[str(rid)] = f"内置清单损坏（{exc}），已禁用该加速包"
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

    def _manifest_error_summary(self) -> str:
        if not self.manifest_errors:
            return ""
        return "已禁用损坏清单：" + "、".join(sorted(self.manifest_errors))

    def _clean_cpu_state(self, *, failed: str | None = None, failed_epoch: str | None = None,
                         error: str | None = None) -> dict:
        data = dict(build=self.build, current="cpu", previous="cpu", pending=None,
                    failed=failed if failed != "cpu" else None, card=0)
        if failed_epoch and data["failed"]:
            data["failed_epoch"] = failed_epoch
        if error:
            data["error"] = error
        return data

    def state(self):
        default = self._clean_cpu_state()
        if self.build == "degraded":
            return dict(default, error=self.manifest_errors.get(
                "runtimes.json", "内置运行时索引损坏，已恢复内置 CPU"), _corrupt=True)
        if not win_io(self.file).exists():
            return default
        try:
            s = read(self.file)
            if not isinstance(s, dict):
                return dict(default, error="选择文件损坏，已恢复内置 CPU", _corrupt=True)
            if s.get("build") != self.build:
                old = s.get("build")
                return dict(default, error=f"基础安装已变更为 {self.build}（原选择属于 {old}），已切回内置 CPU；请使用匹配的新加速包。")
            for key in ("current", "pending"):
                val = s.get(key)
                if isinstance(val, str) and val in self.manifest_errors:
                    return dict(default, error=f"内置清单损坏，已禁用 {val} 并恢复内置 CPU，请修复安装", _corrupt=True)
            current = s.get("current")
            pending = s.get("pending")
            card = s.get("card")
            next_card = s.get("next_card", 0)
            valid_pending = pending in {None, "cpu", *self.packs}
            pending_tx_ok = (pending is None) or (
                isinstance(s.get("transaction"), str) and type(next_card) is int and 0 <= next_card <= 63
            )
            if current in {"cpu", *self.packs} and valid_pending and type(card) is int and 0 <= card <= 63 and pending_tx_ok:
                normalized = dict(
                    build=self.build,
                    current=current,
                    previous=s.get("previous") if isinstance(s.get("previous"), str) else "cpu",
                    pending=pending,
                    failed=s.get("failed") if isinstance(s.get("failed"), str) else None,
                    card=card,
                )
                if isinstance(s.get("failed_epoch"), str):
                    normalized["failed_epoch"] = s["failed_epoch"]
                revoked = s.get("revoked_probes")
                if isinstance(revoked, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in revoked.items()):
                    normalized["revoked_probes"] = dict(revoked)
                if pending is not None:
                    normalized["transaction"] = s["transaction"]
                    normalized["next_card"] = next_card
                if isinstance(s.get("error"), str):
                    normalized["error"] = s["error"]
                return normalized
        except (ValueError, TypeError, KeyError, OSError, Rejected):
            pass
        return dict(default, error="选择文件损坏，已恢复内置 CPU", _corrupt=True)

    def _revoke_probe_in_state(self, rid: str) -> str | None:
        self._revoked_rids.add(rid)
        if self.build == "degraded":
            return None
        epoch = secrets.token_hex(8)
        try:
            s = self.state()
            clean = {k: v for k, v in s.items() if k != "_corrupt"}
            revoked = dict(clean.get("revoked_probes") or {})
            revoked[rid] = epoch
            clean["revoked_probes"] = revoked
            save(self.file, clean)
            return epoch
        except (OSError, ValueError, TypeError, Rejected):
            return None

    def invalidate_probe(self, rid: str, *, strict: bool = False) -> bool:
        if not rid or rid == "cpu":
            return True
        path = self.folder / (rid + ".probe")
        io_path = win_io(path)
        if not io_path.exists():
            return True
        try:
            try:
                os.chmod(io_path, stat.S_IWRITE)
            except OSError:
                pass
            io_path.unlink(missing_ok=True)
            if not io_path.exists():
                return True
        except OSError:
            pass
        try:
            save(path, dict(status="invalidated", sha256="", card=-1, probe={}))
            check_rec = read(path)
            if isinstance(check_rec, dict) and check_rec.get("status") == "invalidated":
                return True
        except (OSError, ValueError, TypeError, Rejected):
            pass
        self._revoke_probe_in_state(rid)
        if strict:
            raise Rejected("无法清除旧预检记录（文件可能被占用或无写入权限），已拒绝继续预检与启用")
        return False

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
        if force:
            reason = "强制使用内置 CPU"
            summary = self._manifest_error_summary()
            if summary:
                reason = f"{reason}（{summary}）"
            persisted = False
            ephemeral_cpu = False
            if not readonly and self.build != "degraded":
                try:
                    save(self.file, self._clean_cpu_state(error=reason))
                    persisted = True
                except OSError as exc:
                    ephemeral_cpu = True
                    reason = f"{reason}（状态文件写入失败：{exc}，已以隔离内置 CPU 启动）"
            return dict(ok=True, runtime_id="cpu", python=str(self.root / ENTRY), runtime_root=str(self.root),
                        install_mode="installed", instance=self.instance, version=__version__, reason=reason,
                        inference_verified=False, overlay_skipped=self.overlay, card=0, vendor="cpu",
                        forced=True, persisted=persisted, ephemeral_cpu=ephemeral_cpu,
                        manifest_errors=dict(self.manifest_errors),
                        reclaim_warnings=list(self.reclaim_warnings))
        s = self.state()
        rid = s["current"]
        reason = s.get("error") or "已提交的选择"
        ephemeral_cpu = False
        if s["pending"] and not readonly:
            if session and s.get("transaction") == sha(session.encode()):
                rid, reason = s["pending"], "等待新进程确认"
            else:
                rid, reason = "cpu", "激活中断，已恢复 CPU"
        try:
            exe = self.root / ENTRY if rid == "cpu" else self.verify(rid)
        except (OSError, Rejected):
            rid, reason, exe = "cpu", "完整性检查失败，已恢复 CPU", self.root / ENTRY
        if rid == "cpu" and not readonly and self.build != "degraded":
            if (s["pending"] or s["current"] != "cpu") and reason != "等待新进程确认":
                if not self.fail(s["pending"] or s["current"], reason):
                    ephemeral_cpu = True
                    reason = f"{reason}（状态文件写入失败，已以隔离内置 CPU 启动）"
            elif s.get("_corrupt"):
                try:
                    save(self.file, self._clean_cpu_state(error=reason))
                except OSError:
                    ephemeral_cpu = True
                    reason = f"{reason}（状态文件写入失败，已以隔离内置 CPU 启动）"
        if self.manifest_errors and reason == "已提交的选择":
            reason = self._manifest_error_summary()
        card = s.get("next_card", 0) if reason == "等待新进程确认" else s["card"]
        require(type(card) is int and 0 <= card < 64, "无效设备")
        return dict(ok=True, runtime_id=rid, python=str(exe), runtime_root=str(self.root),
                    install_mode="installed", instance=self.instance, version=__version__, reason=reason,
                    inference_verified=False, overlay_skipped=self.overlay, card=card,
                    vendor="cpu" if rid == "cpu" else self.packs[rid]["vendor"],
                    ephemeral_cpu=ephemeral_cpu, manifest_errors=dict(self.manifest_errors),
                    reclaim_warnings=list(self.reclaim_warnings))

    def fail(self, rid, reason) -> bool:
        failed_epoch = None
        if rid and rid != "cpu":
            failed_epoch = secrets.token_hex(8)
            self.invalidate_probe(rid, strict=False)
        if self.build != "degraded":
            try:
                save(self.file, self._clean_cpu_state(failed=rid, failed_epoch=failed_epoch, error=reason))
                return True
            except OSError:
                return False
        return True

    def activate(self, rid, card, session):
        require(session and type(card) is int and 0 <= card < 64, "无效会话或设备")
        if rid != "cpu":
            require(rid in self.packs and self.checked(rid, card), "请先对目标显卡执行预检")
        s = self.state()
        require(not s["pending"], "切换中，请等待")
        clean = {k: v for k, v in s.items() if k != "_corrupt"}
        save(self.file, dict(clean, pending=rid, transaction=sha(session.encode()), next_card=card))

    def commit(self, selection, session):
        # Forced or ephemeral CPU rescues must never commit a stale pending transaction.
        if selection.get("forced") or selection.get("ephemeral_cpu"):
            return
        s = self.state()
        if s["pending"]:
            require(s["pending"] == selection["runtime_id"] and s["transaction"] == sha(session.encode()),
                    "切换事务已失效")
            save(self.file, dict(build=self.build, current=s["pending"], previous=s["current"],
                                 pending=None, failed=None, card=selection["card"]))

    def _valid_probe_record(self, rid: str, record) -> tuple[int, dict] | tuple[None, None]:
        if rid in self._revoked_rids or rid not in self.packs:
            return None, None
        if not isinstance(record, dict) or record.get("status", "ok") != "ok":
            return None, None
        if record.get("sha256") != self.packs[rid]["sha256"]:
            return None, None
        card = record.get("card")
        probe = record.get("probe")
        if type(card) is not int or not (0 <= card < 64) or not isinstance(probe, dict):
            return None, None
        device = probe.get("device")
        if (not isinstance(device, str) or not device.strip()
                or probe.get("vendor") != self.packs[rid]["vendor"]
                or probe.get("matrix") != 3680
                or probe.get("nms") is not True):
            return None, None
        s = self.state()
        if s.get("failed") == rid and record.get("cleared_failed") != s.get("failed_epoch"):
            return None, None
        revoked_epoch = (s.get("revoked_probes") or {}).get(rid)
        if revoked_epoch and record.get("probe_epoch") != revoked_epoch:
            return None, None
        return card, probe

    def checked(self, rid, card):
        if rid not in self.packs:
            return None
        try:
            record = read(self.folder / (rid + ".probe"))
            pcard, probe = self._valid_probe_record(rid, record)
            if pcard == card and probe is not None:
                return probe
        except (OSError, ValueError, KeyError, TypeError, Rejected):
            pass
        return None

    def last_probe(self, rid):
        if rid not in self.packs:
            return None, None
        try:
            record = read(self.folder / (rid + ".probe"))
            return self._valid_probe_record(rid, record)
        except (OSError, ValueError, KeyError, TypeError, Rejected):
            pass
        return None, None

    def test(self, rid, card, check, *, timeout: float = 120.0):
        require(rid in self.packs and type(card) is int and 0 <= card < 64, "未知运行时或无效设备")
        m = self.packs[rid]
        # Persist invalidation before running the new probe; fail closed if old record cannot be cleared.
        self.invalidate_probe(rid, strict=True)
        result = preflight(self.verify(rid, check), m["vendor"], card, check,
                           timeout=timeout, home=self.home, root=self.root)
        require(all(result[k] == m[k] for k in ("python", "torch", "torchvision", "transformers", "separator")),
                "依赖版本不匹配")
        require(isinstance(result.get("device"), str) and bool(result["device"].strip())
                and result.get("vendor") == m["vendor"]
                and result.get("matrix") == 3680
                and result.get("nms") is True,
                "预检结果字段不完整")
        if m["vendor"] == "rocm" and result.get("arch"):
            arch = result["arch"].lower()
            allowed = [str(a).lower() for a in m["architectures"]]
            require(any(arch == a or arch.startswith(a) for a in allowed),
                    f"当前 AMD 显卡架构 {result['arch']} 不在此加速包支持列表中")
        check()
        s = self.state()
        record = dict(card=card, sha256=m["sha256"], probe=result, status="ok")
        if s.get("failed") == rid and isinstance(s.get("failed_epoch"), str):
            record["cleared_failed"] = s["failed_epoch"]
        revoked_epoch = (s.get("revoked_probes") or {}).get(rid)
        if revoked_epoch:
            record["probe_epoch"] = revoked_epoch
        save(self.folder / (rid + ".probe"), record)
        self._revoked_rids.discard(rid)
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
        try:
            entries = sorted(win_io(self.folder).iterdir(), key=lambda p: p.name)
        except OSError:
            return found
        for entry in entries:
            name = entry.name
            if name in self.packs or not _PACK_DIR.fullmatch(name):
                continue
            marker = self.folder / (name + ".owner")
            if not win_io(marker).exists():
                continue
            try:
                self._owned_dir(entry, marker)
                found.append(name)
            except (OSError, ValueError, TypeError, Rejected):
                continue
        return found

    def reclaim_stale(self) -> list[str]:
        """Safely reclaim interrupted install-* / remove-* directories verified by owner markers."""
        reclaimed: list[str] = []
        if not win_io(self.folder).exists():
            return reclaimed
        try:
            entries = list(win_io(self.folder).iterdir())
        except OSError as exc:
            self.reclaim_warnings.append(f"无法遍历临时目录：{exc}")
            return reclaimed
        for entry in entries:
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
            except (OSError, ValueError, TypeError, Rejected) as exc:
                self.reclaim_warnings.append(f"跳过归属不明目录 {name}：{exc}")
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
            self.invalidate_probe(rid)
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
    if not force:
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
    require(isinstance(marker, dict) and marker.get("install_mode") == "installed" and marker.get("variant") == "cpu",
            "安装标记不匹配")
    manager = Manager(root, strict_manifests=False)
    force = "--force-cpu" in args
    if "--check-runtime" in args:
        print(json.dumps(manager.start(force=force, readonly=True)))
        return 0
    with lease(manager.folder):
        if args[0] == "broker":
            broker(manager, force)
            return 0
        if not force:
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
