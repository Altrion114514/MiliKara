"""Local desktop capability. No URLs, filenames, shell arguments or paths accepted from JS."""
from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import shutil
import sys
import threading
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.background import BackgroundTask

from .. import __version__
from ..runtime_a import Manager
from ..runtime_pack import ENTRY, Rejected, required, win_io


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    op: Literal["import", "download", "test", "activate", "remove", "cancel", "clear"]
    runtime: str
    card: int = 0
    mirror: int = 0
    operation: str = ""


def adapters():
    import ctypes
    from ctypes import wintypes as w

    class Display(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("name", w.WCHAR * 32), ("label", w.WCHAR * 128),
                    ("flags", w.DWORD), ("id", w.WCHAR * 128), ("key", w.WCHAR * 128)]

    found = []
    d = Display()
    d.cb = ctypes.sizeof(d)
    for i in range(64):
        if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
            break
        if d.label and d.label not in found:
            found.append(d.label)
    return found


def register(app, busy):
    env = os.environ
    if not (sys.platform == "win32" and app.state.desktop and env.get("MILIKARA_INSTALL_MODE") == "installed"
            and all(env.get(k) for k in ("MILIKARA_RUNTIME_ROOT", "MILIKARA_BOOT", "MILIKARA_SESSION",
                                         "MILIKARA_DESKTOP_TOKEN", "MILIKARA_PACKAGE", "MILIKARA_CAPABILITY"))):
        return False
    manager = Manager(Path(env["MILIKARA_RUNTIME_ROOT"]), strict_manifests=False)
    current = env["MILIKARA_PACKAGE"]
    desktop_token = env["MILIKARA_DESKTOP_TOKEN"]
    session = env.pop("MILIKARA_SESSION")
    capability = env.pop("MILIKARA_CAPABILITY")
    boot = env.pop("MILIKARA_BOOT")
    expected = manager.root if current == "cpu" else manager.folder_for(current)
    expected_exe = expected / ENTRY
    try:
        same = os.path.samefile(win_io(Path(sys.executable)), win_io(expected_exe))
    except OSError as exc:
        raise RuntimeError("运行时身份不一致") from exc
    if not same:
        raise RuntimeError("运行时身份不一致")
    if current != "cpu":
        manager._owned_dir(expected, manager.folder / (current + ".owner"))
    devices = adapters()
    op_lock = threading.Lock()
    operation: dict = {}
    cancel = threading.Event()
    guard = asyncio.Lock()
    changing = 0
    restarting = False

    def _op_snapshot() -> dict:
        with op_lock:
            return operation.copy()

    def _op_update(**kw) -> None:
        with op_lock:
            operation.update(**kw)

    def _runtime_busy_tasks() -> list[str]:
        snap = _op_snapshot()
        if restarting:
            return ["切换运行环境"]
        if snap.get("running"):
            phase = snap.get("phase") or "操作中"
            return [f"运行环境：{phase}"]
        return []

    app.state.runtime_busy_tasks = _runtime_busy_tasks

    def auth(request: Request):
        host = request.headers.get("host")
        if (not request.client or request.client.host != "127.0.0.1"
                or host != f"127.0.0.1:{request.scope['server'][1]}"
                or request.headers.get("origin") != "http://" + host
                or not hmac.compare_digest(request.headers.get("x-runtime-key", "").encode(), capability.encode())):
            raise HTTPException(403, "请从当前桌面窗口操作")

    def auth_host(request: Request):
        if (not request.client or request.client.host != "127.0.0.1"
                or not hmac.compare_digest(request.headers.get("x-milikara-desktop-token", "").encode(),
                                           desktop_token.encode())):
            raise HTTPException(403, "桌面宿主令牌无效")

    @app.middleware("http")
    async def gate(request, call_next):
        nonlocal changing
        path = request.url.path
        if request.method in ("GET", "HEAD", "OPTIONS") or path == "/api/desktop/runtime":
            return await call_next(request)
        if path.rstrip("/") in ("/api/desktop/update", "/api/desktop/rollback"):
            return JSONResponse({"detail": "此基座绑定应用与加速包，请使用匹配的完整安装包更新。"}, 409)
        async with guard:
            if restarting or (path == "/api/desktop/restart" and _op_snapshot().get("running")):
                return JSONResponse({"detail": "正在切换运行环境"}, 409)
            changing += 1
        try:
            return await call_next(request)
        finally:
            async with guard:
                changing -= 1

    @app.get("/api/desktop/identity")
    def identity(request: Request):
        auth_host(request)
        return dict(boot=boot, pid=os.getpid(), runtime_id=current, version=__version__,
                    python=sys.executable, instance=manager.instance)

    def progress(phase, received, total):
        _op_update(phase=phase, received=received, total=total)

    def check():
        if cancel.is_set():
            raise InterruptedError()

    def work(a):
        rid = a.runtime
        try:
            if a.op in ("import", "download"):
                local = None
                if a.op == "import":
                    from .dialogs import pick_directory
                    folder = pick_directory("选择包含清单和全部分卷的文件夹", strict=True)
                    if not folder:
                        raise InterruptedError()
                    local = Path(folder) / (rid + ".json")
                check()
                manager.install(rid, a.card, local, a.mirror, check, progress)
            elif a.op == "test":
                manager.test(rid, a.card, check)
            elif a.op == "remove":
                manager.remove(rid)
            elif a.op == "clear":
                manager.clear(rid)
            _op_update(phase="已完成", code="ok")
        except InterruptedError:
            _op_update(phase="已取消", code="cancelled")
        except PermissionError:
            _op_update(phase="失败", code="permission",
                       error="目录或文件无写入权限（或正被占用），请检查权限后重试。")
        except Exception as exc:
            _op_update(phase="失败", code="invalid" if isinstance(exc, Rejected) else "io",
                       error=str(exc) if isinstance(exc, Rejected) else
                       "请检查可用空间、文件权限和分卷是否完整，然后重试。")
        finally:
            _op_update(running=False)

    @app.post("/api/desktop/runtime")
    async def runtime(request: Request, action: Action | None = None):
        nonlocal restarting
        auth(request)
        async with guard:
            s = manager.state()
            if action is None:
                packs = []
                for rid, m in manager.packs.items():
                    probe_card, test = manager.last_probe(rid)
                    packs.append(dict(id=rid, vendor=m["vendor"], size=m["bytes"], space=required(m, True),
                                      offline_space=required(m, False), sources=m["sources"], driver=m["driver"],
                                      installed=win_io(manager.folder_for(rid)).exists(), torch=m["torch"],
                                      detected=test.get("device", "") if isinstance(test, dict) else "", probe_card=probe_card,
                                      probe_valid=bool(test)))
                err = s.get("error")
                extras = []
                if manager.manifest_errors:
                    extras.append(manager._manifest_error_summary())
                if manager.reclaim_warnings:
                    extras.append("；".join(manager.reclaim_warnings))
                if extras:
                    detail = "；".join(extras)
                    err = f"{err}；{detail}" if err else detail
                return dict(current=current, previous=s.get("previous"), pending=s.get("pending"),
                            failed=s.get("failed"), error=err, devices=devices, card=s["card"],
                            overlay=manager.overlay, free=shutil.disk_usage(win_io(manager.folder)).free,
                            packs=packs, obsolete=manager.obsolete_packs(),
                            manifest_errors=dict(manager.manifest_errors),
                            reclaim_warnings=list(manager.reclaim_warnings), operation=_op_snapshot())
            a = action
            snap = _op_snapshot()
            if a.op == "cancel":
                if (snap.get("running") and snap.get("id") == a.operation
                        and snap.get("runtime") == a.runtime and snap.get("cancellable")):
                    cancel.set()
                    return {"ok": True}
                raise HTTPException(409, "操作已结束或无法取消")
            obsolete = manager.obsolete_packs()
            if (a.runtime not in manager.packs
                    and (a.runtime, a.op) != ("cpu", "activate")
                    and not (a.op == "remove" and a.runtime in obsolete)
                    or not 0 <= a.card <= 63):
                raise HTTPException(400, "未知加速包或显卡")
            active = busy(request)["tasks"]
            if changing or restarting or snap.get("running") or active:
                raise HTTPException(409, "请等待当前操作结束：" + "、".join(active or ["运行环境或项目正在使用中"]))
            if a.op == "activate":
                if not callable(app.state.request_exit):
                    raise HTTPException(409, "当前宿主不能重启")
                try:
                    manager.activate(a.runtime, a.card, session)
                except Rejected as exc:
                    raise HTTPException(409, str(exc)) from exc
                restarting = True
                return JSONResponse({"ok": True}, background=BackgroundTask(app.state.request_exit, 42))
            cancel.clear()
            with op_lock:
                operation.clear()
                operation.update(id=secrets.token_hex(12), runtime=a.runtime, running=True,
                                 cancellable=a.op in ("test", "import", "download"), phase="准备", received=0, total=0)
                reply = operation.copy()
            threading.Thread(target=work, args=(a,), daemon=True).start()
            return reply
    return True
