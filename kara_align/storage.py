"""Disk space: what the projects, the cache and leftovers take, and cleaning them up.

A project's folder holds its media (the song's audio, the video), the separated stems, a background,
the exported files and the project file.  Anything else is a leftover and never needed again:

- files in ``assets/`` no project entry points to (audio replaced, stems separated again);
- a task's staged upload once the task has imported it (the project keeps its own copy);
- project folders without a project file (a deletion that could not finish, a crash);
- ``.deleted-*`` folders (a deletion that could not remove everything).

The cache (decoded playback audio, waveforms, the model's per-frame output, separation work) is made
again when needed.  Deleting a project also drops the cache files of its audio no other project uses.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import Iterable, Optional

from .project import store

# files younger than this are left alone: an upload or import may still be putting them in place
SETTLE_S = 600
STEMS = ("vocals", "instrumental")
CACHE_KINDS = ("playback", "peaks", "emissions", "separation")


def size_of(path: Path) -> int:
    """Bytes of a file, or of everything under a folder (links are not followed)."""
    try:
        if path.is_symlink():
            return 0
        if path.is_file():
            return path.stat().st_size
    except OSError:
        return 0
    total = 0
    for root, dirs, files in os.walk(path, onerror=lambda e: None):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _old(path: Path, now: float) -> bool:
    try:
        return now - path.stat().st_mtime > SETTLE_S
    except OSError:
        return False


def _remove(path: Path) -> int:
    """Delete a file or folder; the bytes freed (a file in use, e.g. on Windows, stays)."""
    n = size_of(path)
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    except OSError:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    return n - (size_of(path) if path.exists() else 0)


# --------------------------------------------------------------------------- projects


def referenced(project) -> set[str]:
    """The files of a project's folder that its entries point to (relative paths)."""
    refs = {a.path for a in project.audio if a.path}
    for extra in (project.video, getattr(project, "background", None)):
        if extra is not None and extra.path:
            refs.add(extra.path)
    return refs


def unused_assets(h, now: Optional[float] = None) -> list[Path]:
    now = time.time() if now is None else now
    d = h.dir / "assets"
    if not d.is_dir():
        return []
    refs = referenced(h.project)
    return [f for f in d.iterdir() if f"assets/{f.name}" not in refs and _old(f, now)]


def _stem_signature(a) -> tuple:
    src = a.source
    try:
        preset = str((src.config or {}).get("preset", ""))
    except AttributeError:
        preset = ""
    return (src.kind, src.model, src.model_version, src.parent_sha256, preset)


def stem_sets(h) -> list[dict]:
    """The vocal / instrumental stem pairs kept for a project, newest / active first."""
    p = h.project
    stems = [a for a in p.audio if a.role in STEMS]
    used: set[str] = set()
    groups: list[tuple[int, list]] = []

    def pair(a, b) -> None:
        used.update({a.id, b.id})
        groups.append((min(stems.index(a), stems.index(b)), [a, b]))

    # a separation run appends its vocals and instrumental one after the other
    for i, a in enumerate(stems[:-1]):
        b = stems[i + 1]
        if a.id in used or b.id in used:
            continue
        if {a.role, b.role} == {"vocals", "instrumental"} and _stem_signature(a) == _stem_signature(b):
            pair(a, b)
    # imported / reordered singles: pair remaining vocals with a matching instrumental
    left_v = [a for a in stems if a.id not in used and a.role == "vocals"]
    for v in left_v:
        if v.id in used:
            continue
        match = next((a for a in stems if a.id not in used and a.role == "instrumental"
                      and _stem_signature(a) == _stem_signature(v)), None)
        if match is not None:
            pair(v, match)
    for a in stems:
        if a.id not in used:
            used.add(a.id)
            groups.append((stems.index(a), [a]))

    out = []
    for order, assets in groups:
        paths = [h.dir / a.path for a in assets if a.path]
        unique = list(dict.fromkeys(paths))
        src = assets[0].source
        preset = next((str(a.source.config.get("preset")) for a in assets
                       if isinstance(a.source.config, dict) and a.source.config.get("preset")), None)
        out.append({
            "id": "+".join(a.id for a in assets),
            "asset_ids": [a.id for a in assets],
            "roles": [a.role for a in assets],
            "size": sum(size_of(path) for path in unique),
            "active": any(a.active for a in assets),
            "kind": src.kind,
            "preset": preset,
            "model": src.model,
            "_order": order,
        })
    out.sort(key=lambda s: (not s["active"], -s["_order"]))
    for s in out:
        s.pop("_order", None)
    return out


def project_usage(h) -> dict:
    """The parts of one project's folder, in bytes."""
    p = h.project
    part = {"media": 0, "stems": 0, "background": 0, "exports": 0, "unused": 0, "other": 0}
    counted: set[str] = set()

    def add(key: str, rel: Optional[str]) -> None:
        if rel and rel not in counted:
            counted.add(rel)
            part[key] += size_of(h.dir / rel)

    for a in p.audio:
        add("stems" if a.role in STEMS else "media", a.path)
    if p.video is not None:
        add("media", p.video.path)
    if getattr(p, "background", None) is not None:
        add("background", p.background.path)
    exports = []
    from .service import exports_dir  # late: service imports this module at load time

    ex = exports_dir(h)
    # only a folder inside the project belongs to it; the shared MiliKara/Video folder
    # (or a custom one) is not counted under every project
    if store.inside(h.dir, ex) and ex.is_dir():
        for f in ex.iterdir():
            if f.is_file() and not f.name.startswith("."):
                exports.append({"filename": f.name, "size": f.stat().st_size, "modified": f.stat().st_mtime})
        part["exports"] = size_of(ex)
    part["unused"] = sum(size_of(f) for f in unused_assets(h))
    total = size_of(h.dir)
    part["other"] = max(0, total - sum(part.values()))
    exports.sort(key=lambda e: e["modified"], reverse=True)
    sets = stem_sets(h)
    return {"size": total, "parts": part, "exports": exports,
            "stems": bool(sets), "stem_sets": sets}


def drop_stems(h, asset_ids: Optional[Iterable[str]] = None) -> int:
    """Remove all separated stems, or only the given asset ids; the caller holds no lock."""
    wanted = None if asset_ids is None else {str(x) for x in asset_ids}
    with h.lock:
        gone = [a for a in h.project.audio
                if a.role in STEMS and (wanted is None or a.id in wanted)]
        if not gone:
            return 0
        ids = {a.id for a in gone}
        h.project.audio = [a for a in h.project.audio if a.id not in ids]
        h.save()
        keep = referenced(h.project)
    return sum(_remove(h.dir / a.path) for a in gone if a.path and a.path not in keep and (h.dir / a.path).exists())


def drop_exports(h, names: Optional[Iterable[str]] = None) -> int:
    """Remove exported files (all of them, or the ones named)."""
    from .service import exports_dir  # late: service imports this module at load time

    ex = exports_dir(h)
    if not ex.is_dir():
        return 0
    if not store.inside(h.dir, ex) and names is None:
        return 0  # the shared MiliKara/Video folder is never wiped from one project's page
    wanted = None if names is None else {Path(n).name for n in names}
    freed = 0
    for f in list(ex.iterdir()):
        if f.is_file() and not f.name.startswith(".") and (wanted is None or f.name in wanted):
            freed += _remove(f)
    return freed


def drop_replaced(h, old_paths: Iterable[Optional[str]]) -> None:
    """Files an entry pointed to before it was replaced, when nothing points to them any more."""
    keep = referenced(h.project)
    for rel in {p for p in old_paths if p}:
        if rel not in keep:
            try:
                path = store.asset_abspath(h.dir, rel)
                if path is not None and path.is_file():
                    path.unlink()
            except (OSError, store.ProjectError):
                pass


# --------------------------------------------------------------------------- cache


def cache_usage() -> dict:
    root = store.cache_dir()
    parts = {k: size_of(root / k) for k in CACHE_KINDS}
    total = size_of(root)
    parts["other"] = max(0, total - sum(parts.values()))
    return {"size": total, "parts": parts}


def clear_cache() -> int:
    root = store.cache_dir()
    freed = 0
    for child in list(root.iterdir()):
        freed += _remove(child)
    return freed


def drop_cache_of(shas: Iterable[str], still_used: set[str]) -> int:
    """Cache files named after audio no project uses any more (after a project was deleted)."""
    freed = 0
    for sha in set(shas) - still_used:
        if not store.is_sha256(sha):
            continue
        for kind in ("playback", "peaks"):
            for f in store.cache_dir(kind).glob(f"{sha}*"):
                freed += _remove(f)
    return freed


# --------------------------------------------------------------------------- leftovers


def leftovers(ws, tq, busy: set[str], now: Optional[float] = None) -> list[dict]:
    """What can go without losing anything: [{kind, path, size, project_id?}]."""
    now = time.time() if now is None else now
    out: list[dict] = []
    root = Path(ws.root)
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if d.name.startswith(".deleted-") and d.is_dir():
            out.append({"kind": "deleted", "path": d})
        elif store.is_project_id(d.name) and d.is_dir():
            if not (d / store.PROJECT_FILE).exists() and not (d / f"{store.PROJECT_FILE}.bak").exists():
                if _old(d, now) and d.name not in busy:
                    out.append({"kind": "folder", "path": d})
            elif d.name not in busy:
                try:
                    h = ws.get(d.name)
                except Exception:
                    continue
                out += [{"kind": "asset", "path": f, "project_id": d.name} for f in unused_assets(h, now)]
    if not getattr(tq, "passive", False) and tq.dir.is_dir():
        tasks = {t.id: t for t in tq.snapshot()}
        for d in sorted(tq.dir.iterdir()):
            if not d.is_dir():
                continue
            t = tasks.get(d.name)
            imported = t is not None and any(s.key == "import" and s.status == "done" for s in t.stages)
            if (t is None and _old(d, now)) or imported:
                out.append({"kind": "upload", "path": d})
    for item in out:
        item["size"] = size_of(item["path"])
    return out


def clean_leftovers(items: list[dict]) -> int:
    return sum(_remove(i["path"]) for i in items if i["path"].exists())


# --------------------------------------------------------------------------- summary


_MODEL_CATEGORIES = {"separation": 0, "asr": 1, "alignment": 2, "other": 3}
_SEPARATION_LABELS = {
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": "MelBand RoFormer（melband-roformer / melband-roformer-hi）",
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt":
        "卡拉OK RoFormer（karaoke-roformer / karaoke-roformer-hi / karaoke-roformer-keepchorus）",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "BS-RoFormer（bs-roformer）",
    "UVR-MDX-NET-Inst_HQ_3.onnx": "MDX-Net 快速模型（mdx-fast）",
    "MDX23C-8KFFT-InstVoc_HQ.ckpt": "MDX23C（mdx23c-instvoc / 高音二次清理）",
    "Kim_Vocal_2.onnx": "Kim Vocal 2（kim-vocal-2）",
    "melband_roformer_instvox_duality_v2.ckpt": "InstVoc Duality V2（instvoc-duality-v2）",
}
_SEPARATION_COMPANIONS = {
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": ["model_mel_band_roformer_ep_3005_sdr_11.4360.yaml"],
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt":
        ["mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml"],
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": ["model_bs_roformer_ep_317_sdr_12.9755.yaml"],
    "melband_roformer_instvox_duality_v2.ckpt": ["config_melbandroformer_instvoc_duality.yaml"],
    "MDX23C-8KFFT-InstVoc_HQ.ckpt": ["model_2_stem_full_band_8k.yaml"],
}
_ALIGNMENT_LABELS = {
    "models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn":
        "默认对齐模型（mms-ja，也用于听音注音的词典声学打分）",
}
_SEPARATION_INDEX_FILES = {"download_checks.json", "vr_model_data.json", "mdx_model_data.json"}
_MODEL_WEIGHT_SUFFIXES = (".ckpt", ".onnx", ".th", ".pth", ".pt", ".bin", ".safetensors")


def _model_entry(entry_id: str, category: str, label: str, paths: list[Path], *, deletable: bool = True) -> dict:
    existing = [p for p in paths if p.exists() or p.is_symlink()]
    return {"id": entry_id, "category": category, "label": label,
            "path": str(existing[0]) if existing else str(paths[0]), "paths": existing,
            "size": sum(size_of(p) for p in existing), "deletable": deletable}


def _separation_model_entries(sep_dir: Path, *, deletable: bool = True,
                              id_prefix: str = "", label_suffix: str = "") -> list[dict]:
    out: list[dict] = []
    claimed: set[str] = set()

    def add(entry_id: str, label: str, names: Iterable[str]) -> None:
        paths: list[Path] = []
        for name in names:
            for candidate in (sep_dir / name, sep_dir / (name + ".size")):
                if candidate.exists():
                    paths.append(candidate)
                    claimed.add(candidate.name)
        if paths:
            out.append(_model_entry(f"{id_prefix}{entry_id}", "separation", f"{label}{label_suffix}",
                                    paths, deletable=deletable))

    for name, label in _SEPARATION_LABELS.items():
        if (sep_dir / name).exists():
            add(f"separation/{name}", label, [name, *_SEPARATION_COMPANIONS.get(name, [])])

    demucs_yaml = sep_dir / "htdemucs_ft.yaml"
    if demucs_yaml.exists():
        names = ["htdemucs_ft.yaml"]
        try:
            ids = re.findall(r"[0-9a-f]{8}", demucs_yaml.read_text(encoding="utf-8"))
            names += [p.name for p in sep_dir.glob("*.th") if any(p.name.startswith(i) for i in ids)]
        except OSError:
            pass
        add("separation/demucs-htdemucs", "Demucs v4（demucs-htdemucs）", names)

    partials = sorted({p.name[:-5] if p.name.endswith(".part") else p.name[:-10]
                       for p in sep_dir.iterdir()
                       if p.is_file() and (p.name.endswith(".part") or p.name.endswith(".part.json"))})
    for base in partials:
        names = [n for n in (base + ".part", base + ".part.json") if (sep_dir / n).exists()]
        add(f"separation/partial/{base}", f"{base}（未完成的下载，断点续传用）", names)

    rest = [p for p in sep_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.name not in claimed]
    if rest:
        rest.sort(key=lambda p: p.name)
        index_names = _SEPARATION_INDEX_FILES | {name + ".size" for name in _SEPARATION_INDEX_FILES}
        index = [p for p in rest if p.name in index_names]
        if index:
            idx_label = ("分离模型索引与配置文件（可删，会自动重新下载）"
                         if deletable else f"分离模型索引与配置文件{label_suffix}")
            out.append(_model_entry(f"{id_prefix}separation/index", "separation",
                                    idx_label, index, deletable=deletable))
        for p in rest:
            if p.name in index_names:
                continue
            label = (f"{p.name}（不在内置预设中，删除后不会自动重新下载）"
                     if p.name.lower().endswith(_MODEL_WEIGHT_SUFFIXES)
                     else f"{p.name}（未识别的文件；内置预设需要时会自动重新下载）")
            out.append(_model_entry(f"{id_prefix}separation/custom/{p.name}", "separation",
                                    f"{label}{label_suffix}", [p], deletable=deletable))
    return out


def _asr_model_entries(asr_dir: Path, *, deletable: bool = True,
                       id_prefix: str = "", label_suffix: str = "") -> list[dict]:
    labels: dict[str, str] = {}
    try:
        from .reading import asr
        for p in asr.ASR_PRESETS:
            if not p.requires_download:
                continue
            model_id = p.model_id
            if "/" in model_id and not Path(model_id).is_absolute():
                labels["models--" + model_id.replace("/", "--")] = f"{p.label}（{p.name}）"
            labels[p.name] = f"{p.label}（{p.name}）"
    except Exception:
        pass
    out = []
    if asr_dir.is_dir():
        for d in sorted(asr_dir.iterdir(), key=lambda p: p.name):
            if d.name.startswith(".") or not d.is_dir():
                continue
            out.append(_model_entry(f"{id_prefix}asr/{d.name}", "asr",
                                    f"{labels.get(d.name, d.name)}{label_suffix}", [d], deletable=deletable))
    return out


def _alignment_model_entries(align_dir: Path, *, deletable: bool = True,
                             id_prefix: str = "", label_suffix: str = "") -> list[dict]:
    out = []
    if align_dir.is_dir():
        for d in sorted(align_dir.iterdir(), key=lambda p: p.name):
            if d.name.startswith(".") or not d.is_dir():
                continue
            out.append(_model_entry(f"{id_prefix}alignment/{d.name}", "alignment",
                                    f"{_ALIGNMENT_LABELS.get(d.name, d.name)}{label_suffix}", [d],
                                    deletable=deletable))
    return out


def _collect_models_under(root: Path, *, deletable: bool = True,
                          id_prefix: str = "", label_suffix: str = "") -> list[dict]:
    entries: list[dict] = []
    if not root.is_dir():
        return entries
    for sub in ("separation", "asr", "alignment"):
        d = root / sub
        if not d.is_dir():
            continue
        if sub == "separation":
            entries += _separation_model_entries(d, deletable=deletable, id_prefix=id_prefix, label_suffix=label_suffix)
        elif sub == "asr":
            entries += _asr_model_entries(d, deletable=deletable, id_prefix=id_prefix, label_suffix=label_suffix)
        else:
            entries += _alignment_model_entries(d, deletable=deletable, id_prefix=id_prefix, label_suffix=label_suffix)
    known = {"separation", "asr", "alignment"}
    for p in sorted(root.iterdir(), key=lambda x: x.name):
        if p.name in known or p.name.startswith("."):
            continue
        entries.append(_model_entry(f"{id_prefix}other/{p.name}", "other",
                                    f"{p.name}{label_suffix}", [p], deletable=deletable))
    return entries


def model_entries() -> list[dict]:
    root = store.models_dir()
    entries = _collect_models_under(root, deletable=True)
    bundled = store.bundled_models_dir()
    if bundled is not None:
        entries += _collect_models_under(bundled, deletable=False,
                                         id_prefix="bundled/", label_suffix=" · 应用内置基础模型")
    entries.sort(key=lambda e: (_MODEL_CATEGORIES.get(e["category"], 9), -e["size"], e["label"]))
    return entries


def delete_models(ids: Iterable[str]) -> int:
    wanted = set(ids)
    if not wanted:
        return 0
    root = store.models_dir()
    freed = 0
    for entry in model_entries():
        if entry["id"] not in wanted or not entry["deletable"]:
            continue
        for path in entry["paths"]:
            if not store.inside(root, path):
                continue
            freed += _remove(path)
    return freed


def models_usage() -> dict:
    try:
        root = store.models_dir()
    except OSError:
        return {"size": 0, "path": None, "items": []}
    bundled = store.bundled_models_dir()
    entries = model_entries()
    items = [{k: e[k] for k in ("id", "category", "label", "path", "size", "deletable")} for e in entries]
    total = size_of(root) + (size_of(bundled) if bundled is not None else 0)
    return {"size": total, "path": str(root), "items": items}


def disk() -> dict:
    try:
        u = shutil.disk_usage(store.home_dir() if store.home_dir().exists() else Path.home())
        return {"total": u.total, "free": u.free}
    except OSError:
        return {"total": None, "free": None}
