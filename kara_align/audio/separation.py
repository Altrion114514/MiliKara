"""Optional vocal separation through ``python-audio-separator``.

The package (and its model weights) are optional.  Separation runs in a child
process so a job can be cancelled by terminating it.  Failures raise
:class:`SeparationError`; there is never a silent fallback to the original.

Timeline rule: separated stems must stay on the original timeline.  Output
length mismatches are corrected only by :func:`fix_stem_length` – drop a
*known* leading padding (declared per preset, 0 for the bundled presets) and
then trim / zero-pad at the END.  Nothing is stretched.  The residual lag
against the original is measured by cross-correlation and recorded.

High-pitch voices (soprano, enka / min'yō-style high register, heavy vibrato)
fall outside most models' training distribution and leak into the
instrumental.  Two preset-level adaptations fight that:

* ``pitch_down_semitones``: the separator input is slowed down / lowered via
  a resample-rate change, separated, and both stems are shifted back with the
  exact inverse integer ratio (the timeline is preserved, nothing is
  stretched);
* ``cleanup_model_filename``: the instrumental of the first pass is
  separated again with a high-frequency model (MDX23C); whatever it catches
  is added to the vocals stem, its instrumental becomes the final one.
"""

from __future__ import annotations

import ctypes
import json
import hashlib
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..align.backends.rocm_process import (
    ManagedWorker,
    ProcessReapResult,
    WorkerAdmissionBlocked,
    WorkerJobUnavailable,
    WorkerSpawnCleanupError,
    spawn_worker,
    terminate_and_reap,
)
from .io import file_sha256, load_audio, write_stem, write_wav
from .resample import resample, to_stereo
from .sync import check_stem_sync


class SeparationError(Exception):
    pass


class SeparationProvenanceError(SeparationError):
    """A model snapshot, worker receipt or produced artifact failed verification."""


class SeparationCleanupError(SeparationError):
    """The worker process tree could not be proven empty.

    This is deliberately distinct from generic separation failures: callers
    must not treat it as a normal optional-component error or report success.
    The shared process registry has already been told about the unreaped pid.
    """

    def __init__(self, message: str, *, worker: Optional[ManagedWorker] = None,
                 reap: Optional[ProcessReapResult] = None, role: str = "") -> None:
        super().__init__(message)
        self.worker = worker
        self.reap = reap
        self.role = role
        # Shared pipeline guard contract: cleanup was not proven, so an
        # optional-stage error handler must re-raise instead of degrading.
        self.cleanup = True
        self.reason_code = "cleanup_unconfirmed"


@dataclass(frozen=True)
class SeparationPreset:
    name: str
    model_filename: str
    architecture: str
    notes: str
    license_note: str = "Weights come from the audio-separator model registry; check upstream licence before redistribution."
    # samples of known leading padding introduced by the model at 44.1 kHz (0 = none known)
    leading_padding_samples: int = 0
    # RoFormer overlap-add window from the bundled model config; shorter inputs fail in audio-separator 0.30.2.
    minimum_input_samples: int = 0
    # high-pitch adaptation: lower the separator input by this many semitones (a resample-rate
    # change), then shift the stems back with the exact inverse ratio.  High voices land in the
    # range the models were mostly trained on; vibrato also slows down and gets tracked better.
    pitch_down_semitones: int = 0
    # optional second pass: separate the first pass's instrumental again with this model and add
    # whatever vocals it catches to the vocals stem (its instrumental becomes the final one)
    cleanup_model_filename: Optional[str] = None
    # residual instrumental: replace the model's instrumental with ``original - vocals``.  Whatever
    # the vocal model left behind (harmonies, backing vocals) stays on the untouched original
    # waveform – no separation artifacts, no pitch/timbre damage – at the cost of also keeping any
    # lead vocal the model missed.
    residual_instrumental: bool = False


# High-frequency / high-voice cleanup model shared by the "-hi" presets.
_CLEANUP_MDX23C = "MDX23C-8KFFT-InstVoc_HQ.ckpt"

# Speeds measured on Apple Silicon (MPS) with audio-separator 0.30.2, per
# minute of audio; the first run also downloads the weights.
PRESETS: list[SeparationPreset] = [
    SeparationPreset(
        "melband-roformer", "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", "MelBand RoFormer",
        "提取全部人声（含和声）；分离干净，速度与质量平衡（Apple 芯片 GPU 约 1 分钟处理 1 分钟音频）。",
        minimum_input_samples=352800),
    SeparationPreset(
        "karaoke-roformer", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "MelBand RoFormer",
        "默认：卡拉OK 模型（Aufr33-Viperx），只剥主唱，和声留在伴奏里；二胡、萨克斯等器乐也更不容易"
        "被误当人声去掉。要提取全部人声时改用 melband-roformer。",
        minimum_input_samples=352800),
    SeparationPreset(
        "bs-roformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "BS-RoFormer",
        "质量最高但最慢（约为 MelBand 的 1.5–2 倍耗时）；建议使用 GPU / MPS。"),
    SeparationPreset(
        "mdx-fast", "UVR-MDX-NET-Inst_HQ_3.onnx", "MDX-Net",
        "最快（约 0.4 分钟处理 1 分钟音频），分离质量较低，适合快速试听。"),
    SeparationPreset(
        "demucs-htdemucs", "htdemucs_ft.yaml", "Demucs v4",
        "Demucs 四分轨；人声以外（鼓 + 贝斯 + 其他）合并为伴奏。",
        license_note="Demucs weights are MIT (facebookresearch/demucs); verify upstream."),
    # --- 高音人声：针对性模型 -------------------------------------------------
    SeparationPreset(
        "mdx23c-instvoc", _CLEANUP_MDX23C, "MDX23C",
        "MDX23C 8KFFT：FFT 窗口短，高频时间分辨率好，女高音、演歌 / 岛呗式高音区、大颤音的"
        "残留明显少于 RoFormer；也用作 -hi 预设的二次清理模型。"),
    SeparationPreset(
        "kim-vocal-2", "Kim_Vocal_2.onnx", "MDX-Net",
        "Kim Vocal 2：高音域人声干净；注意会把和声也一并剥掉。"),
    SeparationPreset(
        "instvoc-duality-v2", "melband_roformer_instvox_duality_v2.ckpt", "MelBand RoFormer",
        "unwa InstVoc Duality V2：训练集偏日系 / anisong，日式高音女声更稳。",
        minimum_input_samples=352800),
    # --- 高音增强：降调分离 + 二次清理 -----------------------------------------
    SeparationPreset(
        "melband-roformer-hi", "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", "MelBand RoFormer",
        "高音增强：先降 3 个半音分离再还原（高音落入模型熟悉的音域），再用 MDX23C 对伴奏做"
        "二次清理抠出残留高音。适合高音 / 大颤音歌手；耗时约为 melband-roformer 的 3 倍。",
        minimum_input_samples=352800,
        pitch_down_semitones=3, cleanup_model_filename=_CLEANUP_MDX23C),
    SeparationPreset(
        "karaoke-roformer-hi", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "MelBand RoFormer",
        "保留和声 + 高音增强：降 3 个半音分离再还原。不做二次清理（清理模型会把和声也剥掉）。",
        minimum_input_samples=352800,
        pitch_down_semitones=3),
    SeparationPreset(
        "karaoke-roformer-keepchorus", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "MelBand RoFormer",
        "完整保留合唱 / 和声：伴奏取 原曲−人声 残差而非模型输出，模型没抓走的和声、伴唱保持原始波形"
        "（无分离伪影、音高音色不变）；代价是主唱没抓干净的部分也会留在伴奏里。适合男女合唱等"
        "和声重要的歌。",
        minimum_input_samples=352800,
        residual_instrumental=True),
]


PRESET_NAMES = tuple(p.name for p in PRESETS)


def is_known_preset(name: object) -> bool:
    return isinstance(name, str) and name in PRESET_NAMES


def get_preset(name: str) -> SeparationPreset:
    """Only the presets above: the name reaches the separator's model loader and cache paths, so
    arbitrary text (a file path, "..") is never accepted."""
    for p in PRESETS:
        if name in (p.name, p.model_filename):
            return p
    raise SeparationError(f"未知的分离预设：{name}（可选 {', '.join(PRESET_NAMES)}）")


@dataclass
class SeparationOutput:
    vocals_path: Path
    instrumental_path: Path
    report: dict = field(default_factory=dict)


def audio_separator_version() -> Optional[str]:
    try:
        from importlib.metadata import version

        return version("audio-separator")
    except Exception:
        return None


def ensure_available() -> str:
    """Return the installed audio-separator version or raise a clear error."""
    try:
        import audio_separator  # noqa: F401
    except Exception as exc:  # ImportError or broken install
        raise SeparationError(
            "人声分离需要可选依赖 audio-separator"
            "（pip install 'milikara[separation]'）；导入失败：" + str(exc)) from exc
    return audio_separator_version() or "unknown"


def fix_stem_length(stem: np.ndarray, original_len: int, leading_padding: int = 0,
                    max_mismatch: Optional[int] = None) -> tuple[np.ndarray, dict]:
    """Bring a stem back onto the original timeline without stretching.

    1. remove ``leading_padding`` samples (a *known*, documented model delay);
    2. trim or zero-pad at the END to ``original_len``.

    ``max_mismatch`` (samples) rejects outputs whose remaining length
    difference is too large to be explained by block padding.
    """
    x = np.asarray(stem, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    action = {"input_len": int(x.shape[1]), "original_len": int(original_len),
              "leading_padding_removed": 0, "end_trimmed": 0, "end_padded": 0, "stretched": False}
    if leading_padding:
        if leading_padding < 0 or leading_padding > x.shape[1]:
            raise SeparationError(f"无效的开头填充 {leading_padding}")
        x = x[:, leading_padding:]
        action["leading_padding_removed"] = int(leading_padding)
    diff = x.shape[1] - original_len
    if max_mismatch is not None and abs(diff) > max_mismatch:
        raise SeparationError(
            f"分离出的分轨长度与原曲相差 {diff} 个样本（> {max_mismatch}）；"
            "延迟未知，拒绝拉伸或猜测")
    if diff > 0:
        x = x[:, :original_len]
        action["end_trimmed"] = int(diff)
    elif diff < 0:
        x = np.pad(x, [(0, 0), (0, -diff)])
        action["end_padded"] = int(-diff)
    action["output_len"] = int(x.shape[1])
    return x, action


# where separation models were kept before (the separator's own default is a temporary folder)
_OLD_MODEL_DIRS = [Path("/tmp/audio-separator-models")]


def bundled_separation_dir() -> Optional[Path]:
    from ..project.store import bundled_models_dir

    return bundled_models_dir("separation")


def _model_present_in(d: Path, name: Optional[str]) -> bool:
    if not name:
        return True
    try:
        _snapshot_file_candidates(Path(d), name)
        return True
    except SeparationProvenanceError:
        return False


def _index_file_valid(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        _parse_index_json(path)
        return True
    except SeparationProvenanceError:
        return False


def models_dir() -> Path:
    """The separation models: ``<models>/separation`` (store.models_dir), passed to the separator
    explicitly.  A model is downloaded there the first time it is used; models found in the old
    places (the separator's temporary folder, ``<home>/models/separation``) are moved here, so
    nothing is downloaded twice."""
    from ..project import store

    d = store.models_dir("separation")
    if store.is_bundled_models_path(d):
        return d
    bundled_root = store._bundled_models_root_raw()
    bundled = bundled_separation_dir()
    for old in [*_OLD_MODEL_DIRS, store.home_dir() / "models" / "separation"]:
        try:
            if old.is_symlink() or not old.is_dir():
                continue
            if store.is_bundled_models_path(old):
                continue
            if bundled_root is not None and store._paths_overlap(old, bundled_root):
                continue
            if store._paths_overlap(old, d):
                continue
            if bundled is not None and store._paths_overlap(old, bundled):
                continue
            files = [f for f in old.iterdir() if not f.is_symlink() and f.is_file()]
        except OSError:
            continue
        for f in files:
            try:
                if store.is_bundled_models_path(f):
                    continue
                if bundled_root is not None and store._paths_overlap(f, bundled_root):
                    continue
                dest = d / f.name
                tmp = dest.with_name(dest.name + ".part")
                if dest.exists() or dest.is_symlink() or tmp.is_symlink():
                    continue
                if store.is_bundled_models_path(dest) or store.is_bundled_models_path(tmp):
                    continue
                shutil.move(str(f), str(tmp))
                os.replace(tmp, dest)
            except (OSError, RuntimeError):
                pass  # left where it is: downloaded again when needed
    return d


def _seed_valid_indexes_from_bundled(bundled: Path, dest: Path) -> None:
    from ..project import store

    if store.is_bundled_models_path(dest):
        return
    try:
        store.assert_not_bundled_write_target(dest, what="分离模型索引目录")
    except (OSError, RuntimeError):
        return
    for idx_name in ("download_checks.json", "vr_model_data.json", "mdx_model_data.json"):
        src, dst = bundled / idx_name, dest / idx_name
        if src.is_file() and not src.is_symlink() and _index_file_valid(src):
            needs_copy = dst.is_symlink() or not dst.exists() or not _index_file_valid(dst)
            if needs_copy:
                tmp = dest / f".{idx_name}.{secrets.token_hex(6)}.tmp"
                try:
                    store.assert_not_bundled_write_target(dst.parent, what="分离模型索引目录")
                    store.assert_not_bundled_write_target(tmp, what="分离模型索引临时文件")
                    if dst.is_symlink():
                        dst.unlink()
                    else:
                        store.assert_not_bundled_write_target(dst, what="分离模型索引文件")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                except (OSError, RuntimeError):
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass


def model_dir_for(model_filename: Optional[str]) -> Path:
    """Directory passed to ``Separator(model_file_dir=...)`` for ``model_filename``: the writable
    models directory when present there or needing download, or the read-only bundled models
    directory of an installed desktop app when the weight is shipped inside the bundle."""
    d = models_dir()
    if model_filename and _model_present_in(d, model_filename):
        return d
    bundled = bundled_separation_dir()
    if (bundled is not None and model_filename and _model_present_in(bundled, model_filename)):
        return bundled
    if bundled is not None:
        _seed_valid_indexes_from_bundled(bundled, d)
    return d


# tqdm progress lines of the separator, e.g. " 45%|████      | 12/27"
_PCT_RE = re.compile(r"(\d{1,3})%\|")
# model weight download lines from kara_align.audio.model_download, e.g. "下载 model.ckpt: 42% (400 MB/1.72 GB)"
_DL_RE = re.compile(r"下载 .*?:\s*(\d{1,3})%\s*\(([^)]*)\)")

_DEFAULT_CHILD_SCRIPT = (Path(__file__).with_name("separation_child.py")).read_text(encoding="utf-8")
_CHILD_SCRIPT = _DEFAULT_CHILD_SCRIPT

_SNAPSHOT_SCHEMA = 1
_MODEL_CONFIG_SUFFIXES = frozenset({".json", ".yaml", ".yml"})

_MDX_VR_MODEL_DATA_URLS: tuple[tuple[str, str], ...] = (
    ("vr_model_data.json",
     "https://raw.githubusercontent.com/TRvlvr/application_data/main/vr_model_data/model_data_new.json"),
    ("mdx_model_data.json",
     "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data_new.json"),
)
_MDX_VR_INDEX_FILES: tuple[str, ...] = (
    "download_checks.json",
    "vr_model_data.json",
    "mdx_model_data.json",
)
_MODEL_REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": (
        "download_checks.json",
        "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
    ),
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": (
        "download_checks.json",
        "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
    ),
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": (
        "download_checks.json",
        "model_bs_roformer_ep_317_sdr_12.9755.yaml",
    ),
    "melband_roformer_instvox_duality_v2.ckpt": (
        "download_checks.json",
        "config_melbandroformer_instvoc_duality.yaml",
    ),
    "MDX23C-8KFFT-InstVoc_HQ.ckpt": (
        "download_checks.json",
        "model_2_stem_full_band_8k.yaml",
    ),
    "UVR-MDX-NET-Inst_HQ_3.onnx": _MDX_VR_INDEX_FILES,
    "Kim_Vocal_2.onnx": _MDX_VR_INDEX_FILES,
    "htdemucs_ft.yaml": ("download_checks.json",),
}


def required_model_files(model_filename: str, source_dir: Optional[Path] = None) -> tuple[str, ...]:
    """Return the mandatory companion/index files required for ``model_filename``."""
    if model_filename in _MODEL_REQUIRED_FILES:
        return _MODEL_REQUIRED_FILES[model_filename]
    low = model_filename.lower()
    if low.endswith((".onnx", ".pth")):
        return _MDX_VR_INDEX_FILES
    req: list[str] = ["download_checks.json"]
    if source_dir is not None:
        checks = Path(source_dir) / "download_checks.json"
        if checks.is_file() and not checks.is_symlink():
            try:
                data = json.loads(checks.read_text(encoding="utf-8"))
                for list_key in ("mdx23c_download_list", "roformer_download_list"):
                    mapping = data.get(list_key)
                    if not isinstance(mapping, dict):
                        continue
                    for entry in mapping.values():
                        if isinstance(entry, dict) and model_filename in entry:
                            for k in entry:
                                if str(k).lower().endswith((".yaml", ".yml")):
                                    base = Path(str(k)).name
                                    if base not in req:
                                        req.append(base)
            except (OSError, ValueError, TypeError):
                pass
    return tuple(req)


def snapshot_cache_dir() -> Path:
    """Writable cache root for immutable separation model snapshots.

    Never writes inside bundled/read-only model directories or ``app/models``.
    """
    from ..project import store

    return store._cache_root("separation") / "snapshots"


@dataclass(frozen=True)
class ModelSnapshot:
    """A content-addressed, read-only copy of every model/config file for one filename."""

    digest: str
    model_filename: str
    model_dir: str
    manifest: dict[str, Any]


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")


def _path_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_regular_contained(source_dir: Path, real_source: str, filename: str) -> Path:
    if not filename or Path(filename).name != filename:
        raise SeparationProvenanceError(f"分离模型文件名无效：{filename!r}")
    path = source_dir / filename
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            raise SeparationProvenanceError(f"分离模型缺少必需文件或文件为空：{filename}")
        real_parent = os.path.normcase(os.path.dirname(os.path.realpath(path)))
        if real_parent != real_source:
            raise SeparationProvenanceError(f"分离模型文件超出模型目录范围：{filename}")
    except SeparationProvenanceError:
        raise
    except OSError as exc:
        raise SeparationProvenanceError(f"无法核验分离模型文件：{filename}") from exc
    return path


_REQUIRED_DOWNLOAD_CHECKS_SECTIONS: tuple[str, ...] = (
    "demucs_download_list",
    "vr_download_list",
    "mdx_download_list",
    "mdx_download_vip_list",
    "mdx23c_download_list",
    "mdx23c_download_vip_list",
    "roformer_download_list",
)
_BUILTIN_AUDIO_SEPARATOR_MODELS_FALLBACK: frozenset[str] = frozenset({
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
})
_REQUIRED_MDX_ENTRY_KEYS: frozenset[str] = frozenset({
    "compensate",
    "mdx_dim_f_set",
    "mdx_dim_t_set",
    "mdx_n_fft_scale_set",
})
_UVR_HASH_TAIL_BYTES = 10000 * 1024
_PROVENANCE_ERROR_MARKER = "@@SEPARATION_PROVENANCE_ERROR@@"


def _strip_extended_prefix(raw: str) -> str:
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


class _WinFileReadHandle:
    """Windows share-mode handle blocking concurrent writes (and optionally deletes)."""

    def __init__(
        self,
        path: Path,
        *,
        expected_size: Optional[int] = None,
        expected_sha256: Optional[str] = None,
        expected_parent: Optional[Path] = None,
        share_delete: bool = False,
        label: str = "",
    ) -> None:
        self.path = Path(path)
        self.label = label or self.path.name
        self.handle: Optional[int] = None
        self.os_locked = False
        self.size: Optional[int] = None
        self.sha256: Optional[str] = None
        if os.name != "nt":
            if self.path.is_symlink() or not self.path.is_file():
                raise SeparationProvenanceError(f"分离文件不存在或为链接：{self.label}")
            actual_size = self.path.stat().st_size
            self.size = actual_size
            if expected_size is not None and actual_size != expected_size:
                raise SeparationProvenanceError(
                    f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                    else f"分离模型快照内容已变化：{self.label}"
                )
            if expected_sha256 is not None:
                self.sha256 = _path_sha256(self.path)
                if self.sha256 != expected_sha256:
                    raise SeparationProvenanceError(
                        f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                        else f"分离模型快照内容已变化：{self.label}"
                    )
            return
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_DELETE = 0x00000004
        OPEN_EXISTING = 3
        FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
        FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        FILE_TYPE_DISK = 1
        FILE_ATTRIBUTE_DIRECTORY = 0x10
        FILE_ATTRIBUTE_REPARSE_POINT = 0x400

        class BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("dwFileAttributes", wintypes.DWORD),
                ("ftCreationTime", wintypes.FILETIME),
                ("ftLastAccessTime", wintypes.FILETIME),
                ("ftLastWriteTime", wintypes.FILETIME),
                ("dwVolumeSerialNumber", wintypes.DWORD),
                ("nFileSizeHigh", wintypes.DWORD),
                ("nFileSizeLow", wintypes.DWORD),
                ("nNumberOfLinks", wintypes.DWORD),
                ("nFileIndexHigh", wintypes.DWORD),
                ("nFileIndexLow", wintypes.DWORD),
            ]

        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
        k32.GetDriveTypeW.restype = wintypes.UINT
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        k32.GetFileType.restype = wintypes.DWORD
        k32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(BY_HANDLE_FILE_INFORMATION)]
        k32.GetFileInformationByHandle.restype = wintypes.BOOL
        k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        k32.ReadFile.argtypes = [
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
        ]
        k32.ReadFile.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        self._k32 = k32
        share = FILE_SHARE_READ | (FILE_SHARE_DELETE if share_delete else 0)
        h = k32.CreateFileW(
            str(self.path), GENERIC_READ, share, None,
            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
        if not h or h == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            drive = os.path.splitdrive(os.path.abspath(str(self.path)))[0]
            drive_root = (drive + "\\") if drive else ""
            synthetic_drive = bool(drive_root) and int(k32.GetDriveTypeW(drive_root)) <= 1
            patched_isfile = getattr(os.path.isfile, "__module__", "") != "genericpath"
            if err in (3, 15, 21) and (synthetic_drive or patched_isfile) and self.path.is_file():
                if self.path.is_symlink():
                    raise SeparationProvenanceError(f"分离文件经链接或重解析点越界：{self.label}")
                actual_size = self.path.stat().st_size
                self.size = actual_size
                if expected_size is not None and actual_size != expected_size:
                    raise SeparationProvenanceError(
                        f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                        else f"分离模型快照内容已变化：{self.label}"
                    )
                if expected_sha256 is not None:
                    self.sha256 = _path_sha256(self.path)
                    if self.sha256 != expected_sha256:
                        raise SeparationProvenanceError(
                            f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                            else f"分离模型快照内容已变化：{self.label}"
                        )
                self.os_locked = False
                return
            raise SeparationProvenanceError(
                f"无法以只读共享锁打开分离文件 {self.label} (WinError {err})"
            )
        self.handle = h
        try:
            if k32.GetFileType(h) != FILE_TYPE_DISK:
                raise SeparationProvenanceError(f"分离文件不是常规磁盘文件：{self.label}")
            info = BY_HANDLE_FILE_INFORMATION()
            if not k32.GetFileInformationByHandle(h, ctypes.byref(info)):
                err = ctypes.get_last_error()
                raise SeparationProvenanceError(
                    f"无法读取分离文件句柄信息 {self.label} (WinError {err})"
                )
            attrs = int(info.dwFileAttributes)
            if attrs & FILE_ATTRIBUTE_DIRECTORY or attrs & FILE_ATTRIBUTE_REPARSE_POINT:
                raise SeparationProvenanceError(f"分离文件不得为目录或重解析点：{self.label}")
            actual_size = (int(info.nFileSizeHigh) << 32) | int(info.nFileSizeLow)
            self.size = actual_size
            if expected_size is not None and actual_size != expected_size:
                raise SeparationProvenanceError(
                    f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                    else f"分离模型快照内容已变化：{self.label}"
                )
            final_path = self.final_path()
            expected_real = _strip_extended_prefix(os.path.realpath(str(self.path)))
            if os.path.normcase(final_path) != os.path.normcase(expected_real):
                raise SeparationProvenanceError(f"分离文件经链接或重解析点越界：{self.label}")
            if expected_parent is not None:
                exp_parent_real = _strip_extended_prefix(os.path.realpath(str(expected_parent)))
                if os.path.normcase(os.path.dirname(final_path)) != os.path.normcase(exp_parent_real):
                    raise SeparationProvenanceError(f"分离文件超出预期目录：{self.label}")
            if expected_sha256 is not None:
                digest = hashlib.sha256()
                chunk_size = 1024 * 1024
                buf = ctypes.create_string_buffer(chunk_size)
                nread = wintypes.DWORD(0)
                while True:
                    if not k32.ReadFile(h, buf, chunk_size, ctypes.byref(nread), None):
                        err = ctypes.get_last_error()
                        raise SeparationProvenanceError(
                            f"无法从锁定句柄读取分离文件 {self.label} (WinError {err})"
                        )
                    n = int(nread.value)
                    if n == 0:
                        break
                    digest.update(buf.raw[:n])
                self.sha256 = digest.hexdigest()
                if self.sha256 != expected_sha256:
                    raise SeparationProvenanceError(
                        f"发布产物与原始回执摘要不一致：{self.label}" if share_delete
                        else f"分离模型快照内容已变化：{self.label}"
                    )
            self.os_locked = True
        except BaseException:
            self.close()
            raise

    def final_path(self) -> str:
        if self.handle is None:
            return ""
        buf_len = 1024
        buf = ctypes.create_unicode_buffer(buf_len)
        got = self._k32.GetFinalPathNameByHandleW(self.handle, buf, buf_len, 0)
        if got >= buf_len:
            buf_len = got + 2
            buf = ctypes.create_unicode_buffer(buf_len)
            got = self._k32.GetFinalPathNameByHandleW(self.handle, buf, buf_len, 0)
        if got == 0:
            err = ctypes.get_last_error()
            raise SeparationProvenanceError(
                f"无法核验分离文件最终路径 {self.label} (WinError {err})"
            )
        return _strip_extended_prefix(buf.value)

    def close(self) -> None:
        h = self.handle
        self.handle = None
        if h is not None:
            try:
                self._k32.CloseHandle(h)
            except Exception:
                pass


def _parse_index_json(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise SeparationProvenanceError(f"分离模型索引文件为空：{path.name}")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except SeparationProvenanceError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise SeparationProvenanceError(
            f"分离模型索引文件损坏或 JSON 无效：{path.name}（{type(exc).__name__}）"
        ) from exc
    if not isinstance(data, dict):
        raise SeparationProvenanceError(f"分离模型索引文件结构无效（非 JSON 对象）：{path.name}")
    name = path.name.lower()
    if name == "download_checks.json":
        missing = [sec for sec in _REQUIRED_DOWNLOAD_CHECKS_SECTIONS if not isinstance(data.get(sec), dict)]
        if missing:
            raise SeparationProvenanceError(
                f"分离模型注册表缺少必需结构节：{', '.join(missing)}"
            )
    elif name in ("vr_model_data.json", "mdx_model_data.json"):
        for k, v in data.items():
            if not isinstance(k, str) or not k or not isinstance(v, dict):
                raise SeparationProvenanceError(
                    f"分离模型索引条目结构无效：{path.name}"
                )
    return data


def _load_builtin_audio_separator_resource(filename: str) -> Optional[dict[str, Any]]:
    try:
        import audio_separator
        pkg_dir = Path(audio_separator.__file__).resolve().parent
        target = pkg_dir / filename
        if target.is_file():
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def _download_checks_contains_model(data: dict[str, Any], model_filename: str) -> bool:
    for sec in _REQUIRED_DOWNLOAD_CHECKS_SECTIONS:
        mapping = data.get(sec)
        if not isinstance(mapping, dict):
            continue
        for entry in mapping.values():
            if entry == model_filename:
                return True
            if isinstance(entry, dict) and model_filename in entry:
                return True
            if isinstance(entry, list) and model_filename in entry:
                return True
    return False


def _builtin_models_json_contains(model_filename: str) -> bool:
    if model_filename in _BUILTIN_AUDIO_SEPARATOR_MODELS_FALLBACK:
        return True
    builtin = _load_builtin_audio_separator_resource("models.json")
    if not isinstance(builtin, dict):
        return False
    for section in builtin.values():
        if not isinstance(section, dict):
            continue
        for entry in section.values():
            if isinstance(entry, dict) and entry.get("filename") == model_filename:
                return True
    return False


def _uvr_model_hash(model_path: Path) -> str:
    try:
        size = model_path.stat().st_size
        h = hashlib.md5()
        with model_path.open("rb") as f:
            if size >= _UVR_HASH_TAIL_BYTES:
                f.seek(-_UVR_HASH_TAIL_BYTES, os.SEEK_END)
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as exc:
        raise SeparationProvenanceError(f"无法计算模型哈希：{model_path.name}") from exc


def _validate_required_index_files(
    source_dir: Path, model_filename: str, chosen: dict[str, Path],
) -> None:
    checks_path = chosen.get("download_checks.json")
    if checks_path is not None:
        checks_data = _parse_index_json(checks_path)
        if (not _download_checks_contains_model(checks_data, model_filename)
                and not _builtin_models_json_contains(model_filename)):
            raise SeparationProvenanceError(
                f"分离模型未在 download_checks.json 或内置注册表中登记：{model_filename}"
            )
    low = model_filename.lower()
    if low.endswith((".yaml", ".yml")):
        return
    if low.endswith((".onnx", ".pth")):
        vr_path = chosen.get("vr_model_data.json")
        mdx_path = chosen.get("mdx_model_data.json")
        if vr_path is None or mdx_path is None:
            raise SeparationProvenanceError(f"MDX/VR 模型缺少必需索引文件：{model_filename}")
        vr_data = _parse_index_json(vr_path)
        mdx_data = _parse_index_json(mdx_path)
        builtin_data = _load_builtin_audio_separator_resource("model-data.json") or {}
        merged_mdx: dict[str, Any] = {}
        if isinstance(builtin_data.get("mdx_model_data"), dict):
            merged_mdx.update(builtin_data["mdx_model_data"])
        merged_mdx.update(mdx_data)
        merged_vr: dict[str, Any] = {}
        if isinstance(builtin_data.get("vr_model_data"), dict):
            merged_vr.update(builtin_data["vr_model_data"])
        merged_vr.update(vr_data)
        model_path = chosen.get(model_filename)
        if model_path is None:
            raise SeparationProvenanceError(f"分离模型文件缺失：{model_filename}")
        model_hash = _uvr_model_hash(model_path)
        mdx_entry = merged_mdx.get(model_hash)
        vr_entry = merged_vr.get(model_hash)
        mdx_ok = isinstance(mdx_entry, dict) and _REQUIRED_MDX_ENTRY_KEYS.issubset(mdx_entry)
        vr_ok = isinstance(vr_entry, dict) and ("vr_model_param" in vr_entry)
        if not (mdx_ok or vr_ok):
            raise SeparationProvenanceError(
                f"MDX/VR 模型索引缺少必需哈希映射（{model_hash}）：{model_filename}"
            )
    else:
        for req_name in required_model_files(model_filename, source_dir):
            if req_name.lower().endswith((".yaml", ".yml")) and req_name in chosen:
                try:
                    yaml_text = chosen[req_name].read_text(encoding="utf-8")
                    if not yaml_text.strip():
                        raise SeparationProvenanceError(f"分离模型配置文件为空：{req_name}")
                except SeparationProvenanceError:
                    raise
                except (OSError, UnicodeDecodeError) as exc:
                    raise SeparationProvenanceError(f"分离模型配置文件无效：{req_name}") from exc


def _snapshot_file_candidates(source_dir: Path, model_filename: str) -> list[Path]:
    """Return the concrete model closure (weights, YAML/shard set and local config/index files)."""
    source_dir = Path(source_dir)
    if not model_filename or Path(model_filename).name != model_filename:
        raise SeparationProvenanceError("分离模型文件名无效")
    try:
        if source_dir.is_symlink() or not source_dir.is_dir():
            raise SeparationProvenanceError(f"分离模型目录不存在或为符号链接：{source_dir}")
        real_source = os.path.normcase(os.path.realpath(source_dir))
    except SeparationProvenanceError:
        raise
    except OSError as exc:
        raise SeparationProvenanceError(f"无法读取分离模型目录：{source_dir}") from exc
    chosen: dict[str, Path] = {}
    if model_filename.lower().endswith((".yaml", ".yml")):
        model_path = _validate_regular_contained(source_dir, real_source, model_filename)
        try:
            text = model_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SeparationProvenanceError(f"分离模型配置不存在或不完整：{model_filename}") from exc
        ids = sorted(set(re.findall(r"[0-9a-f]{8}", text)))
        if not ids:
            raise SeparationProvenanceError(f"分离模型配置没有可核验的分片声明：{model_filename}")
        chosen[model_filename] = model_path
        for ident in ids:
            matches = sorted(
                p for p in source_dir.glob(f"{ident}*.th")
                if p.is_file() and not p.is_symlink() and p.stat().st_size > 0
                and os.path.normcase(os.path.dirname(os.path.realpath(p))) == real_source
            )
            if not matches:
                raise SeparationProvenanceError(f"分离模型分片不存在：{ident}*.th")
            for shard in matches:
                chosen[shard.name] = shard
    else:
        chosen[model_filename] = _validate_regular_contained(source_dir, real_source, model_filename)
    for req_name in required_model_files(model_filename, source_dir):
        if req_name not in chosen:
            chosen[req_name] = _validate_regular_contained(source_dir, real_source, req_name)
    _validate_required_index_files(source_dir, model_filename, chosen)
    # audio-separator keeps its model registry/download checks and per-model YAML
    # configs beside the weights. Bind all of those small files as well.
    try:
        entries = list(source_dir.iterdir())
    except OSError as exc:
        raise SeparationProvenanceError(f"无法读取分离模型目录：{source_dir}") from exc
    for entry in entries:
        if entry.name in chosen:
            continue
        if (entry.suffix.lower() in _MODEL_CONFIG_SUFFIXES and not entry.is_symlink()
                and entry.is_file()):
            try:
                if os.path.normcase(os.path.dirname(os.path.realpath(entry))) == real_source:
                    chosen[entry.name] = entry
            except OSError:
                continue
    return [chosen[name] for name in sorted(chosen)]


def snapshot_model_layout(model_dir: str | Path, model_filename: str) -> dict[str, Any]:
    """Build the deterministic manifest for an already materialised model directory.

    This is the testable layout/digest helper: callers can compare it before and
    after a load, or create a snapshot and verify its manifest independently.
    """
    directory = Path(model_dir)
    files: list[dict[str, Any]] = []
    for path in _snapshot_file_candidates(directory, model_filename):
        try:
            size = path.stat().st_size
            digest = _path_sha256(path)
        except OSError as exc:
            raise SeparationProvenanceError(f"无法读取分离模型文件：{path.name}") from exc
        files.append({"path": path.name, "size": int(size), "sha256": digest})
    return {"schema": _SNAPSHOT_SCHEMA, "model_filename": model_filename, "files": files}


def _snapshot_manifest_digest(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(manifest)).hexdigest()


def _set_readonly(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    except OSError:
        pass


def _remove_tree(path: Path) -> None:
    def _onerror(func, target, _exc):
        try:
            os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
            func(target)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_onerror)


def verify_model_snapshot(snapshot: ModelSnapshot) -> dict[str, Any]:
    """Re-hash the actual snapshot directory and reject any layout/content drift."""
    directory = Path(snapshot.model_dir)
    try:
        if directory.is_symlink() or not directory.is_dir() or directory.parent.name != snapshot.digest:
            raise SeparationProvenanceError("分离模型快照路径身份不匹配")
        actual = snapshot_model_layout(directory, snapshot.model_filename)
    except SeparationProvenanceError:
        raise
    except OSError as exc:
        raise SeparationProvenanceError(f"分离模型快照不可读取：{exc}") from exc
    if actual != snapshot.manifest:
        raise SeparationProvenanceError("分离模型快照内容与已绑定清单不一致")
    if _snapshot_manifest_digest(actual) != snapshot.digest:
        raise SeparationProvenanceError("分离模型快照摘要不一致")
    return actual


_DOWNLOAD_SCRIPT = r"""
import json, os, sys
args = json.loads(sys.argv[1])
os.environ.pop("AUDIO_SEPARATOR_MODEL_DIR", None)
from audio_separator.separator import Separator
from kara_align.audio.model_download import download_file_resumable
Separator.download_file_if_not_exists = lambda self, url, output_path: download_file_resumable(url, output_path)
sep = Separator(model_file_dir=args["model_dir"], output_dir=args["output_dir"], info_only=True)
if hasattr(sep, "model_file_dir"):
    if os.path.normcase(os.path.abspath(str(sep.model_file_dir))) != os.path.normcase(os.path.abspath(args["model_dir"])):
        raise RuntimeError("download Separator model_file_dir mismatch")
res = sep.download_model_files(args["model_filename"])
needs_hash_data = False
if isinstance(res, tuple) and len(res) >= 5:
    _, model_type, _, model_path, yaml_cfg = res[:5]
    needs_hash_data = (
        (yaml_cfg is None and not str(model_path or "").lower().endswith((".yaml", ".yml")))
        or model_type in ("MDX", "VR")
    )
elif str(args["model_filename"]).lower().endswith((".onnx", ".pth")) and hasattr(sep, "load_model_data_using_hash"):
    needs_hash_data = True
if needs_hash_data:
    target_dir = getattr(sep, "model_file_dir", args["model_dir"])
    for idx_name, idx_url in args.get("extra_index_downloads", []):
        sep.download_file_if_not_exists(idx_url, os.path.join(str(target_dir), idx_name))
print("@@DOWNLOAD_MODEL_DONE@@", flush=True)
"""


def _read_log_tail(path: Path, limit: int = 8 * 1024 * 1024) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _copy_and_sha256(src: Path, dst: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with src.open("rb") as fin, dst.open("wb") as fout:
        for chunk in iter(lambda: fin.read(1024 * 1024), b""):
            fout.write(chunk)
            h.update(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def _resolve_separation_python() -> Path:
    from ..align.backends.rocm_fallback import _resolve_python

    try:
        return _resolve_python()
    except Exception:
        return Path(sys.executable)


def _download_model_files_managed(
    source_dir: Path,
    model_filename: str,
    *,
    cancel=None,
    progress: Optional[Callable[[float, str], None]] = None,
    stall_s: Optional[float] = None,
    python: Optional[str] = None,
    frac_base: float = 0.05,
    frac_span: float = 0.85,
    job: Optional["_SeparationFallback"] = None,
) -> None:
    """Run the optional downloader in a shared-managed worker before taking a snapshot."""
    from ..align.backends.rocm_process import _assert_spawn_admitted, _set_unreaped
    from ..interfaces import Cancelled
    from ..project import store

    try:
        store.assert_not_bundled_write_target(source_dir, what="分离模型目录")
    except RuntimeError as exc:
        raise SeparationProvenanceError(f"拒绝向只读内置模型目录下载文件：{source_dir}（{exc}）") from exc
    _raise_if_cancelled(cancel)
    _assert_spawn_admitted()
    source_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="milikara-separation-download-"))
    stdout_path, stderr_path = work / "stdout.log", work / "stderr.log"
    output_dir = work / "output"
    worker: Optional[ManagedWorker] = None
    pending: Optional[BaseException] = None
    try:
        try:
            payload = {
                "model_dir": str(source_dir),
                "model_filename": model_filename,
                "output_dir": str(output_dir),
                "extra_index_downloads": list(_MDX_VR_MODEL_DATA_URLS),
            }
            exe = python or str(_resolve_separation_python())
            argv = [exe, "-c", _DOWNLOAD_SCRIPT,
                    json.dumps(payload, ensure_ascii=True, separators=(",", ":"))]
            try:
                worker = spawn_worker(
                    argv, env=_child_env(cpu_only=True), stdout_path=stdout_path,
                    stderr_path=stderr_path, handshake=True, handshake_timeout_s=20.0,
                )
            except WorkerSpawnCleanupError as exc:
                if job is not None:
                    job.record_spawn_cleanup_error(exc, role="model_download")
                raise
            except (WorkerAdmissionBlocked, WorkerJobUnavailable):
                raise
            except OSError as exc:
                raise SeparationError(f"分离模型下载进程无法启动：{type(exc).__name__}: {exc}") from exc
            stderr_offset = 0
            stdout_size = 0
            buf = ""
            last_activity = time.monotonic()
            last_dl: dict[str, Any] = {"value": None, "detail": ""}

            def consume_dl() -> None:
                nonlocal stderr_offset, stdout_size, buf, last_activity
                try:
                    with stderr_path.open("rb") as handle:
                        handle.seek(stderr_offset)
                        data = handle.read(256 * 1024)
                        stderr_offset = handle.tell()
                    if data:
                        last_activity = time.monotonic()
                        buf = (buf + data.decode("utf-8", errors="replace"))[-8192:]
                    try:
                        size = stdout_path.stat().st_size
                    except OSError:
                        size = stdout_size
                    if size != stdout_size:
                        stdout_size = size
                        last_activity = time.monotonic()
                except OSError:
                    return
                if data and progress is not None:
                    dl_hits = list(_DL_RE.finditer(buf[-4096:]))
                    if dl_hits:
                        value = int(dl_hits[-1].group(1))
                        detail = dl_hits[-1].group(2)
                        if last_dl["value"] != value or last_dl["detail"] != detail:
                            last_dl["value"], last_dl["detail"] = value, detail
                            detail_text = f"（{detail}）" if detail else ""
                            progress(frac_base + frac_span * (0.02 + 0.08 * value / 100.0),
                                     f"下载分离模型 {value}%{detail_text}")

            while worker.proc.poll() is None:
                consume_dl()
                _raise_if_cancelled(cancel)
                if stall_s and time.monotonic() - last_activity > stall_s:
                    raise SeparationError(
                        f"下载分离模型已经 {max(1, int(stall_s // 60))} 分钟没有任何进展，已停止")
                time.sleep(0.05)
            consume_dl()
            _raise_if_cancelled(cancel)
        except BaseException as exc:
            pending = exc
            if isinstance(exc, Cancelled) and job is not None:
                job.cancel_requested = True
        finally:
            if worker is not None:
                reap = None
                reap_error: Optional[BaseException] = None
                try:
                    reap = terminate_and_reap(worker, timeout_s=15.0)
                except BaseException as exc:
                    reap_error = exc
                confirmed = bool(
                    reap is not None
                    and getattr(reap, "complete", False) is True
                    and getattr(worker, "cleanup_confirmed", False) is True
                )
                if not confirmed:
                    dl_pid = getattr(worker, "pid", None)
                    if reap_error is not None and isinstance(dl_pid, int) and dl_pid > 0:
                        _set_unreaped(dl_pid, f"download reap raised {type(reap_error).__name__}: {reap_error}")
                    if job is not None:
                        job.record_cleanup(dl_pid, "model_download", False, stage="download")
                        job.failure_reason = "worker_cleanup_unconfirmed"
                    raw_err = getattr(reap, "error", None) if reap is not None else None
                    detail = raw_err if isinstance(raw_err, str) and raw_err else (
                        str(reap_error) if reap_error is not None else "cleanup unconfirmed"
                    )
                    raise SeparationCleanupError(
                        f"分离模型下载 worker 进程树未确认回收：{detail}",
                        worker=worker, reap=reap, role="model_download",
                    ) from (pending or reap_error)
        if pending is not None:
            raise pending
        assert worker is not None
        rc = worker.proc.poll()
        if rc is None:
            rc = getattr(worker, "last_returncode", None)
        if rc is None:
            try:
                rc = worker.proc.wait(timeout=1.0)
            except Exception:
                rc = None
        if rc != 0:
            detail = " ".join(_read_log_tail(stderr_path, 4096).split())[-300:]
            raise SeparationError(f"分离模型下载失败（退出码 {rc}）：{detail}")
    finally:
        if worker is None or getattr(worker, "cleanup_confirmed", False) is True:
            _remove_tree(work)


def _prune_stale_snapshot_temps(root: Path, max_age_s: float = 3600.0) -> None:
    try:
        now = time.time()
        for entry in root.iterdir():
            if not (entry.is_dir() and entry.name.startswith(".") and entry.name.endswith(".tmp")):
                continue
            try:
                if now - entry.stat().st_mtime > max_age_s:
                    _remove_tree(entry)
            except OSError:
                pass
    except OSError:
        pass


def snapshot_model_files(source_dir: str | Path, model_filename: str, *,
                         downloader: Optional[Callable[[Path, str], None]] = None,
                         cancel=None,
                         progress: Optional[Callable[[float, str], None]] = None,
                         stall_s: Optional[float] = None,
                         python: Optional[str] = None,
                         snapshot_root: Optional[str | Path] = None,
                         job: Optional["_SeparationFallback"] = None) -> ModelSnapshot:
    """Download if necessary, copy the model closure read-only and return its identity.

    Snapshots live in the writable cache (:func:`snapshot_cache_dir`), never
    inside ``source_dir`` (which may be a read-only bundled install directory).
    """
    from ..project import store

    source = Path(source_dir).expanduser()
    try:
        _snapshot_file_candidates(source, model_filename)
    except SeparationProvenanceError as first_err:
        bundled_source = source if store.is_bundled_models_path(source) else None
        if bundled_source is not None:
            source = models_dir()
            store.assert_not_bundled_write_target(source, what="可写分离模型目录")
            _seed_valid_indexes_from_bundled(bundled_source, source)
            # Copy valid non-index files from bundled so we only re-download broken/missing items.
            for entry_name in (model_filename, *required_model_files(model_filename, bundled_source)):
                if entry_name.lower().endswith(".json"):
                    continue
                b_file = bundled_source / entry_name
                w_file = source / entry_name
                if b_file.is_file() and not b_file.is_symlink() and not w_file.exists():
                    try:
                        store.assert_not_bundled_write_target(w_file, what="可写分离模型文件")
                        shutil.copy2(b_file, w_file)
                    except (OSError, RuntimeError):
                        pass
            try:
                _snapshot_file_candidates(source, model_filename)
            except SeparationProvenanceError:
                for idx_name in ("download_checks.json", "vr_model_data.json", "mdx_model_data.json"):
                    idx_path = source / idx_name
                    if idx_path.is_file() and not _index_file_valid(idx_path):
                        store.assert_not_bundled_write_target(idx_path, what="损坏的分离模型索引")
                        try:
                            idx_path.unlink()
                            idx_path.with_name(idx_name + ".size").unlink(missing_ok=True)
                        except OSError:
                            pass
                if downloader is not None:
                    downloader(source, model_filename)
                else:
                    _download_model_files_managed(
                        source, model_filename, cancel=cancel,
                        progress=progress, stall_s=stall_s, python=python, job=job,
                    )
        else:
            store.assert_not_bundled_write_target(source, what="分离模型目录")
            if not source.exists():
                source.mkdir(parents=True, exist_ok=True)
            for idx_name in ("download_checks.json", "vr_model_data.json", "mdx_model_data.json"):
                idx_path = source / idx_name
                if idx_path.is_file() and not _index_file_valid(idx_path):
                    store.assert_not_bundled_write_target(idx_path, what="损坏的分离模型索引")
                    try:
                        idx_path.unlink()
                        idx_path.with_name(idx_name + ".size").unlink(missing_ok=True)
                    except OSError:
                        pass
            if downloader is not None:
                downloader(source, model_filename)
            else:
                _download_model_files_managed(
                    source, model_filename, cancel=cancel,
                    progress=progress, stall_s=stall_s, python=python, job=job,
                )
    manifest = snapshot_model_layout(source, model_filename)
    digest = _snapshot_manifest_digest(manifest)
    root = Path(snapshot_root) if snapshot_root is not None else snapshot_cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    _prune_stale_snapshot_temps(root)
    target = root / digest
    files_dir = target / "files"
    if target.exists():
        snap = ModelSnapshot(digest=digest, model_filename=model_filename,
                             model_dir=str(files_dir), manifest=manifest)
        verify_model_snapshot(snap)
        return snap
    staging = root / f".{secrets.token_hex(6)}.tmp"
    staging_files = staging / "files"
    try:
        staging_files.mkdir(parents=True, exist_ok=False)
        for record in manifest["files"]:
            src = source / record["path"]
            dst = staging_files / record["path"]
            copied_size, copied_sha = _copy_and_sha256(src, dst)
            if copied_size != record["size"] or copied_sha != record["sha256"]:
                raise SeparationProvenanceError(f"分离模型快照复制校验失败：{record['path']}")
            _set_readonly(dst)
        manifest_path = staging / "manifest.json"
        manifest_path.write_bytes(_canonical_json_bytes(manifest))
        _set_readonly(manifest_path)
        try:
            os.rename(staging, target)
        except OSError:
            if not target.exists():
                raise
            _remove_tree(staging)
    except BaseException:
        if staging.exists():
            _remove_tree(staging)
        raise
    return ModelSnapshot(digest=digest, model_filename=model_filename,
                         model_dir=str(files_dir), manifest=manifest)


def _classify_outputs(files: list[str], out_dir: Path) -> tuple[Path, Optional[Path], list[Path]]:
    paths = [Path(f) if os.path.isabs(f) else out_dir / f for f in files]
    vocals = [p for p in paths if "(vocals)" in p.name.lower()]
    inst = [p for p in paths if any(k in p.name.lower() for k in ("(instrumental)", "(no vocals)", "(no_vocals)"))]
    others = [p for p in paths if p not in vocals and p not in inst]
    if not vocals:
        raise SeparationError(f"分离器没有输出人声分轨：{[p.name for p in paths]}")
    return vocals[0], inst[0] if inst else None, others


def _merge_stems(others: list[Path], sr: int, out_path: Path) -> Path:
    """Sum a multi-stem model's non-vocal stems (e.g. Demucs Drums + Bass + Other) into the
    instrumental.  These are the model's own outputs on the same timeline – not a subtraction."""
    merged: Optional[np.ndarray] = None
    for o in others:
        x, xsr = load_audio(o)
        if xsr != sr:
            raise SeparationError(f"分轨 {o.name} 采样率 {xsr} != 原曲 {sr}；拒绝重采样")
        merged = x if merged is None else merged + x
    write_wav(out_path, merged, sr, subtype="FLOAT")
    return out_path


_ROCM_FAILURE_PROTOCOL = "milikara.separation.rocm-failure/1"
_ROCM_FAILURE_MARKER = "@@SEPARATION_STATUS@@"
_ROCM_FAILURE_EXIT = 86
_CHILD_PROTOCOL_KEY = "_milikara_separation_protocol"
_ROCM_FAILURE_STAGES = frozenset({
    "gpu_availability", "gpu_device_probe", "gpu_device_select", "gpu_model_load", "gpu_forward",
})
_ROCM_FAILURE_KINDS = frozenset({"rocm_device_probe_failed", "rocm_hip_runtime_failure"})
_ROCM_CAUSE_KINDS = frozenset({
    "transient_launch", "out_of_memory", "context_corruption", "gpu_incompatible",
    "gpu_execution_failure", "rocm_device_probe_failed",
})
_ROCM_ROOT_REASONS = {
    "rocm_device_probe_failed": "rocm_gpu_device_probe_failed",
    "rocm_hip_runtime_failure": "rocm_hip_runtime_failure",
}


def _no_duplicate_json_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _reject_json_constant(value: str):
    raise ValueError(f"invalid JSON constant: {value}")


def _parse_rocm_failure(stdout: str, returncode: Optional[int], request_id: str,
                        pid: Any) -> Optional[dict[str, Any]]:
    """Accept only a bounded, versioned, per-attempt ROCm failure record.

    The child's stderr / exception text is never parsed as control.  A record
    from another attempt, an extra signed-looking message, a duplicate key, or
    any non-enum value is rejected and leaves an ordinary nonzero failure.
    """
    if type(returncode) is not int or returncode != _ROCM_FAILURE_EXIT:
        return None
    if type(pid) is not int or pid <= 0:
        return None
    hits = [line[len(_ROCM_FAILURE_MARKER):] for line in stdout.splitlines()
            if line.startswith(_ROCM_FAILURE_MARKER)]
    if len(hits) != 1 or len(hits[0]) > 2048:
        return None
    try:
        raw = json.loads(hits[0], object_pairs_hook=_no_duplicate_json_keys,
                         parse_constant=_reject_json_constant)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or set(raw) != {
        "protocol", "request_id", "kind", "stage", "cause_kind", "pid",
    }:
        return None
    if raw["protocol"] != _ROCM_FAILURE_PROTOCOL:
        return None
    reported_request = raw["request_id"]
    if (type(reported_request) is not str or len(reported_request) != 32
            or any(ch not in "0123456789abcdef" for ch in reported_request)):
        return None
    if not secrets.compare_digest(reported_request, request_id):
        return None
    # With the shared identity handshake, ``pid`` is the verified execution PID
    # of the child interpreter itself; reject any mismatched PID claim.
    if type(raw["pid"]) is not int or raw["pid"] != pid:
        return None
    kind, stage, cause = raw["kind"], raw["stage"], raw["cause_kind"]
    if type(kind) is not str or kind not in _ROCM_FAILURE_KINDS:
        return None
    if type(stage) is not str or stage not in _ROCM_FAILURE_STAGES:
        return None
    if type(cause) is not str or cause not in _ROCM_CAUSE_KINDS:
        return None
    if kind == "rocm_device_probe_failed" and (
            stage != "gpu_device_probe" or cause != "rocm_device_probe_failed"):
        return None
    return {"kind": kind, "stage": stage, "cause_kind": cause,
            "reported_pid": raw["pid"], "parent_worker_pid": pid}


class _SeparationFallback:
    """One logical separation job's single ROCm→CPU fallback notice/evidence."""

    def __init__(self, preset: str):
        self.preset = preset
        self.notice_id: Optional[str] = None
        self.used = False
        self.terminal = False
        self.cpu_only = False
        self.active_published = False
        self.root_reason = ""
        self.trigger_kind = ""
        self.trigger_stage = ""
        self.cause_kind = ""
        self.cancel_requested = False
        self.failed_pid: Optional[int] = None
        self.failed_reported_pid: Optional[int] = None
        self.stage = ""
        self.cpu_pids: list[int] = []
        self.cpu_in_flight = False
        self.in_flight_pid: Optional[int] = None
        self.cleanup_records: list[dict[str, Any]] = []
        self._recorded_spawn_cleanup_errors: set[int] = set()
        self.failure_reason: Optional[str] = None
        self.snapshots: dict[tuple[str, str], ModelSnapshot] = {}

    def _cleanup_confirmed(self) -> bool:
        if self.cpu_in_flight or not self.cleanup_records:
            return False
        return all(bool(record["confirmed"]) for record in self.cleanup_records)

    def _meta(self) -> dict[str, Any]:
        return {
            "component": "separation",
            "preset": self.preset,
            "requested_device": "auto",
            "effective_device": "cpu",
            "fallback_attempted": True,
            "isolated_cpu_process": bool(self.cpu_pids),
            "reused_failed_process": False,
            "trigger_kind": self.trigger_kind,
            "trigger_stage": self.trigger_stage,
            "cause_kind": self.cause_kind,
            "failed_worker_pid": self.failed_pid,
            "failed_worker_reported_pid": self.failed_reported_pid,
            "cpu_worker_pid": self.in_flight_pid or (self.cpu_pids[-1] if self.cpu_pids else None),
            "cpu_worker_pids": list(self.cpu_pids),
            "cleanup_confirmed": self._cleanup_confirmed(),
            "worker_cleanups": [dict(record) for record in self.cleanup_records],
        }

    def _emit(self, state: str, *, stage: str, reason: str, message: str,
              extra: Optional[dict[str, Any]] = None) -> None:
        if self.notice_id is None:
            return
        from ..runtime_notices import publish_runtime_notice

        meta = self._meta()
        if extra:
            meta.update(extra)
        publish_runtime_notice(
            "rocm_cpu_fallback", notice_id=self.notice_id, stage=stage,
            reason=reason, message=message, state=state, meta=meta,
        )

    def record_rocm_failure(self, failure: dict[str, Any], pid: int, label: str) -> None:
        if self.terminal:
            return
        first = not self.used
        self.used = True
        self.cpu_only = True
        self.stage = failure["stage"]
        if not first:
            return
        from ..runtime_notices import new_notice_id

        self.notice_id = new_notice_id("separation-rocm-fallback")
        self.trigger_kind = failure["kind"]
        self.trigger_stage = failure["stage"]
        self.cause_kind = failure["cause_kind"]
        self.failed_pid = pid
        self.failed_reported_pid = failure["reported_pid"]
        self.root_reason = _ROCM_ROOT_REASONS[failure["kind"]]
        stage_text = {
            "gpu_availability": "ROCm 可用性探测失败",
            "gpu_device_probe": "ROCm 自动试卡"
            if failure["stage"] == "gpu_device_probe" and failure["cause_kind"] == "rocm_device_probe_failed"
            else "ROCm 设备探测失败",
            "gpu_device_select": "ROCm 设备切换失败",
            "gpu_model_load": "ROCm 模型加载失败",
            "gpu_forward": "ROCm 分离推理失败",
        }.get(failure["stage"], "ROCm 尝试失败")
        self._emit(
            "pending", stage=self.stage, reason=self.root_reason,
            message=f"{label}：{stage_text}，准备启动全新的独立 CPU 子进程重算",
            extra={"cpu_worker_started": False, "result_validated": False},
        )

    def record_cpu_spawn(self, pid: Optional[int], label: str) -> None:
        if not self.used or self.terminal:
            return
        self.in_flight_pid = pid if type(pid) is int and pid > 0 else None
        if self.in_flight_pid is not None:
            self.cpu_pids.append(self.in_flight_pid)
        self.cpu_in_flight = True
        self.stage = "cpu_worker"
        if not self.active_published:
            self.active_published = True
            where = f"（PID {self.in_flight_pid}）" if self.in_flight_pid is not None else ""
            self._emit(
                "active", stage="cpu_worker", reason=self.root_reason,
                message=f"{label}：已在全新的独立 CPU 子进程{where}中重算",
                extra={"cpu_worker_started": True, "result_validated": False},
            )

    def record_cleanup(self, pid: Optional[int], role: str, confirmed: bool, *,
                       stage: Optional[str] = None, detail: Optional[str] = None,
                       unreaped: Optional[dict[int, str]] = None) -> None:
        record: dict[str, Any] = {"pid": pid, "role": role, "confirmed": bool(confirmed)}
        if stage:
            record["stage"] = stage
        if detail:
            record["detail"] = detail
        if unreaped:
            record["unreaped"] = dict(unreaped)
        self.cleanup_records.append(record)
        if role == "cpu_fallback" and self.cpu_in_flight:
            if self.in_flight_pid is None or pid is None or pid == self.in_flight_pid:
                self.cpu_in_flight = False
                self.in_flight_pid = None

    def record_spawn_cleanup_error(self, exc: WorkerSpawnCleanupError, *, role: str) -> None:
        if id(exc) in self._recorded_spawn_cleanup_errors:
            return
        self._recorded_spawn_cleanup_errors.add(id(exc))
        raw_unreaped = getattr(exc, "unreaped", None)
        unreaped = {int(k): str(v) for k, v in raw_unreaped.items()} if isinstance(raw_unreaped, dict) and raw_unreaped else None
        raw_pid = getattr(exc, "pid", None)
        if isinstance(raw_pid, int) and raw_pid > 0:
            pid: Optional[int] = raw_pid
        elif unreaped:
            pid = min(unreaped)
        else:
            pid = None
        detail = " ".join(str(getattr(exc, "detail", "") or exc).split())[:240]
        self.record_cleanup(pid, role, False, stage="spawn", detail=detail, unreaped=unreaped)
        self.failure_reason = "worker_cleanup_unconfirmed"

    def evidence(self) -> dict[str, Any]:
        return {
            "notice_id": self.notice_id,
            "trigger_kind": self.trigger_kind,
            "trigger_stage": self.trigger_stage,
            "cause_kind": self.cause_kind,
            "failed_worker_pid": self.failed_pid,
            "failed_worker_reported_pid": self.failed_reported_pid,
            "cpu_worker_pids": list(self.cpu_pids),
            "isolated_cpu_process": bool(self.cpu_pids),
            "reused_failed_process": False,
            "cleanup_confirmed": self._cleanup_confirmed(),
            "worker_cleanups": [dict(record) for record in self.cleanup_records],
        }

    def finish(self, error: Optional[BaseException] = None) -> None:
        if not self.used or self.terminal:
            return
        if isinstance(error, WorkerSpawnCleanupError):
            self.record_spawn_cleanup_error(error, role=self.stage or "cpu_fallback")
        self.terminal = True
        cleanup = self._cleanup_confirmed()
        if (isinstance(error, (WorkerSpawnCleanupError, SeparationCleanupError))
                or getattr(error, "reason_code", None) == "cleanup_unconfirmed"):
            cleanup = False
        cancelled = False
        error_type = ""
        error_summary = ""
        if error is not None:
            try:
                from ..interfaces import Cancelled

                cancelled = isinstance(error, Cancelled) or self.cancel_requested
            except Exception:
                cancelled = False
            error_type = type(error).__name__
            error_summary = " ".join(str(error).split())[:240]
        common: dict[str, Any] = {
            "result_validated": False,
            "cleanup_confirmed": cleanup,
            "isolated_cpu_process": bool(self.cpu_pids),
            "reused_failed_process": False,
        }
        if error is not None:
            common.update({"error_type": error_type, "error_summary": error_summary})
        if error is None and cleanup:
            self._emit(
                "resolved", stage="cpu_worker", reason=self.root_reason,
                message="ROCm 自动分离失败后，已由独立 CPU 子进程完成重算并通过结果校验",
                extra={**common, "terminal_reason": "resolved", "result_validated": True,
                       "outcome": "fallback_succeeded"},
            )
            return
        if not cleanup:
            self._emit(
                "failed", stage=self.stage or self.trigger_stage,
                reason="rocm_cpu_fallback_cleanup_unconfirmed",
                message="ROCm CPU 回退未能确认子进程回收，不将其视为成功",
                extra={**common, "terminal_reason": "worker_cleanup_unconfirmed",
                       "cancel_requested": cancelled},
            )
            return
        if cancelled:
            self._emit(
                "cancelled", stage=self.stage or self.trigger_stage, reason=self.root_reason,
                message="ROCm CPU 回退重算已取消，未产出可确认的结果",
                extra={**common, "terminal_reason": "cancelled"},
            )
            return
        terminal_reason = self.failure_reason or "cpu_fallback_postprocess_failed"
        self._emit(
            "failed", stage=self.stage or self.trigger_stage, reason="rocm_cpu_fallback_failed",
            message=f"ROCm CPU 回退重算失败（{terminal_reason}），未产出可确认的结果",
            extra={**common, "terminal_reason": terminal_reason},
        )


_RESULT_MARKER = "@@SEPARATION_RESULT@@"
_RESULT_PROTOCOL = "milikara.separation.result/2"
_BINDING_PROTOCOL = "milikara.separation.binding/1"
_MANAGED_ERROR_MARKER = "@@SEPARATION_MANAGED_ERROR@@"
_MANAGED_ERROR_EXIT = 87
_MPS_LOAD_OOM_MARKER = "@@SEPARATION_MPS_LOAD_OOM@@"
_CUDA_LOAD_ERROR_MARKER = "@@CUDA_LOAD_ERROR@@"
_BINDING_KEY = "_milikara_separation_binding"
_ATTEMPT_DIR_KEY = "_milikara_attempt_dir"


def _is_cuda_load_error_detail(detail: str) -> bool:
    return detail.startswith("CUDA error: ") or bool(re.match(r"^CUDA out of memory\b", detail))


@dataclass
class _ChildRun:
    execution_pid: int
    launcher_pid: int
    returncode: Optional[int]
    stdout: str
    stderr: str
    role: str
    cleanup_confirmed: bool = True


def _norm_path(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _raise_if_cancelled(cancel) -> None:
    if cancel is None:
        return
    check = getattr(cancel, "check", None)
    if callable(check):
        check()
    elif getattr(cancel, "cancelled", False):
        from ..interfaces import Cancelled

        raise Cancelled()


def _same_path(left: str | Path, right: str | Path) -> bool:
    return _norm_path(left) == _norm_path(right)


def _snapshot_for_job(
    job: _SeparationFallback,
    args: dict,
    cancel=None,
    *,
    progress: Optional[Callable[[float, str], None]] = None,
    stall_s: Optional[float] = None,
    python: Optional[str] = None,
) -> ModelSnapshot:
    source = Path(str(args.get("model_dir") or model_dir_for(args.get("model_filename"))))
    model_filename = str(args["model_filename"])
    key = (_norm_path(source), model_filename)
    cached = job.snapshots.get(key)
    if cached is not None:
        verify_model_snapshot(cached)
        return cached
    snapshot = snapshot_model_files(
        source, model_filename, cancel=cancel,
        progress=progress, stall_s=stall_s, python=python, job=job,
    )
    job.snapshots[key] = snapshot
    return snapshot


def _make_binding(snapshot: ModelSnapshot, *, request_id: str, device: str,
                  input_sha256: str, input_path: str, out_dir: str) -> dict[str, Any]:
    return {
        "protocol": _BINDING_PROTOCOL,
        "request_id": request_id,
        "device": device,
        "input_path": os.path.abspath(input_path),
        "input_sha256": input_sha256,
        "model_filename": snapshot.model_filename,
        "model_dir": os.path.abspath(snapshot.model_dir),
        "model_digest": snapshot.digest,
        "model_manifest": snapshot.manifest,
        "out_dir": os.path.abspath(out_dir),
    }


def _supervise_child(args: dict, cancel, progress: Optional[Callable[[float, str], None]],
                     stall_s: Optional[float], python: Optional[str], label: str,
                     frac_base: float, frac_span: float, *, role: str,
                     job: _SeparationFallback,
                     on_spawn: Optional[Callable[[Optional[int]], None]] = None
                     ) -> _ChildRun:
    """Run one attempt in the shared managed-worker tree and confirm cleanup first.

    stdout/stderr are files (not pipes) so a dead launcher/root cannot hide live
    descendants.  ``terminate_and_reap`` is called even for rc=0 and its verdict
    overrides cancellation, timeout, callback exceptions and parse failures.
    """
    from ..interfaces import Cancelled

    attempt_dir = Path(args[_ATTEMPT_DIR_KEY])
    stdout_path, stderr_path = attempt_dir / "stdout.log", attempt_dir / "stderr.log"
    request_path = attempt_dir / "request.json"
    worker: Optional[ManagedWorker] = None
    pending: Optional[BaseException] = None
    execution_pid: Optional[int] = None
    wrote_request = False
    wrote_override = False
    prepared_attempt = False
    out_dir_arg = args.get("out_dir")
    override_script_path = attempt_dir / "child_override.py"
    base_attempts_existed = attempt_dir.parent.exists()
    try:
        from ..align.backends.rocm_process import _assert_spawn_admitted

        _assert_spawn_admitted()
        request_payload: Optional[str] = None
        override_payload: Optional[str] = None
        if _CHILD_SCRIPT == _DEFAULT_CHILD_SCRIPT:
            request_payload = json.dumps(args, ensure_ascii=True, separators=(",", ":"))
            exe = python or str(_resolve_separation_python())
            child_script_path = str(Path(__file__).with_name("separation_child.py"))
            bootstrap_code = (
                "import runpy, sys; "
                f"sys.argv = [{child_script_path!r}, sys.argv[1]]; "
                f"runpy.run_path({child_script_path!r}, run_name='__main__')"
            )
            argv = [exe, "-c", bootstrap_code, "@" + str(request_path)]
        elif len(_CHILD_SCRIPT) > 8000:
            # Windows CreateProcess caps the command line at 32,767 chars; dispatch
            # large custom/injected child scripts via a private temp file instead.
            request_payload = json.dumps(args, ensure_ascii=True, separators=(",", ":"))
            override_payload = _CHILD_SCRIPT
            exe = python or str(_resolve_separation_python())
            child_script_path = str(override_script_path)
            bootstrap_code = (
                "import runpy, sys; "
                f"sys.argv = [{child_script_path!r}, sys.argv[1]]; "
                f"runpy.run_path({child_script_path!r}, run_name='__main__')"
            )
            argv = [exe, "-c", bootstrap_code, "@" + str(request_path)]
        else:
            argv = [python or sys.executable, "-c", _CHILD_SCRIPT,
                    json.dumps(args, ensure_ascii=True, separators=(",", ":"))]

        def _prepare_attempt_files() -> None:
            nonlocal wrote_request, wrote_override, prepared_attempt
            prepared_attempt = True
            attempt_dir.mkdir(parents=True, exist_ok=True)
            if out_dir_arg:
                Path(out_dir_arg).mkdir(parents=True, exist_ok=True)
            if override_payload is not None:
                override_script_path.write_text(override_payload, encoding="utf-8")
                wrote_override = True
            if request_payload is not None:
                request_path.write_text(request_payload, encoding="utf-8")
                wrote_request = True

        def _cleanup_prepared_attempt() -> None:
            if not prepared_attempt:
                return
            for p, should in (
                (request_path, wrote_request),
                (override_script_path, wrote_override),
                (stdout_path, True),
                (stderr_path, True),
            ):
                if should:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            for d in (
                Path(out_dir_arg) if out_dir_arg else None,
                attempt_dir,
                attempt_dir.parent if not base_attempts_existed else None,
            ):
                if d is not None:
                    try:
                        d.rmdir()
                    except OSError:
                        pass

        try:
            worker = spawn_worker(
                argv,
                env=_child_env(cpu_only=(role in ("cpu_fallback", "cpu_direct") or args.get("device") == "cpu")),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                handshake=True,
                handshake_timeout_s=20.0,
                before_launch=_prepare_attempt_files,
            )
        except WorkerSpawnCleanupError as exc:
            job.record_spawn_cleanup_error(exc, role=role)
            _cleanup_prepared_attempt()
            raise
        except (WorkerAdmissionBlocked, WorkerJobUnavailable):
            _cleanup_prepared_attempt()
            raise
        except OSError as exc:
            _cleanup_prepared_attempt()
            if role == "cpu_fallback" and job.used:
                job.failure_reason = "cpu_worker_spawn_failed"
                raise SeparationError(
                    f"{label}的独立 CPU 子进程无法启动（{type(exc).__name__}）：{exc}") from exc
            raise
        execution_pid = int(worker.execution_pid or worker.pid)
        if not worker.identity_verified:
            raise SeparationCleanupError("worker execution PID 身份尚未验证")
        if on_spawn is not None:
            on_spawn(execution_pid)

        pct: dict[str, Any] = {"value": None, "dl": None, "detail": "", "idle": None}
        buf = ""
        stderr_offset = 0
        stdout_size = 0
        last_activity = time.monotonic()
        started = time.monotonic()

        def consume() -> None:
            nonlocal stderr_offset, stdout_size, buf, last_activity
            try:
                with stderr_path.open("rb") as handle:
                    handle.seek(stderr_offset)
                    data = handle.read(256 * 1024)
                    stderr_offset = handle.tell()
                if data:
                    last_activity = time.monotonic()
                    buf = (buf + data.decode("utf-8", errors="replace"))[-8192:]
                try:
                    size = stdout_path.stat().st_size
                except OSError:
                    size = stdout_size
                if size != stdout_size:
                    stdout_size = size
                    last_activity = time.monotonic()
            except OSError:
                return
            if data and progress is not None:
                tail = buf[-4096:]
                pct_hits = list(_PCT_RE.finditer(tail))
                dl_hits = list(_DL_RE.finditer(tail))
                pct_end = pct_hits[-1].end() if pct_hits else -1
                dl_end = dl_hits[-1].end() if dl_hits else -1
                if pct_end > dl_end:
                    value = int(pct_hits[-1].group(1))
                    dl_hits = []
                    if pct["value"] != value:
                        pct["value"], pct["dl"] = value, None
                        progress(frac_base + frac_span * (0.1 + 0.8 * value / 100.0),
                                 f"{label}中 {value}%")
                elif dl_end > -1:
                    value = int(dl_hits[-1].group(1))
                    detail = dl_hits[-1].group(2)
                    if pct["dl"] != value or pct["detail"] != detail:
                        pct["value"], pct["dl"], pct["detail"] = None, value, detail
                        detail_text = f"（{detail}）" if detail else ""
                        progress(frac_base + frac_span * (0.02 + 0.08 * value / 100.0),
                                 f"下载分离模型 {value}%{detail_text}")
            if progress is not None and time.monotonic() - last_activity > 1.0:
                bucket = int(time.monotonic() - started)
                if bucket != pct["idle"]:
                    pct["idle"] = bucket
                    elapsed = f"{bucket // 60}:{bucket % 60:02d}"
                    progress(frac_base + frac_span * 0.05, f"{label}中（已用 {elapsed}）")

        while worker.proc.poll() is None:
            consume()
            _raise_if_cancelled(cancel)
            if stall_s and time.monotonic() - last_activity > stall_s:
                if job.used:
                    job.failure_reason = "cpu_worker_stalled"
                raise SeparationError(
                    f"{label}已经 {max(1, int(stall_s // 60))} 分钟没有任何进展，已停止"
                    "（可以把分离设备改为 CPU 后重试）")
            time.sleep(0.04)
        consume()
    except BaseException as exc:
        pending = exc
        try:
            from ..interfaces import Cancelled

            if isinstance(exc, Cancelled):
                job.cancel_requested = True
        except Exception:
            pass
    finally:
        if worker is not None:
            reap: Optional[ProcessReapResult] = None
            reap_error: Optional[BaseException] = None
            try:
                reap = terminate_and_reap(worker, timeout_s=15.0)
            except BaseException as exc:
                reap_error = exc
            confirmed = bool(reap is not None and reap.complete and worker.cleanup_confirmed)
            if not confirmed:
                job.record_cleanup(execution_pid, role, False)
                job.failure_reason = "worker_cleanup_unconfirmed"
                detail = ""
                if reap is not None:
                    detail = reap.error or reap.state.value
                elif reap_error is not None:
                    detail = str(reap_error)
                raise SeparationCleanupError(
                    f"{label}子进程树未确认回收，拒绝发布结果或继续启动新进程：{detail}",
                    worker=worker, reap=reap, role=role,
                ) from (pending or reap_error)
            job.record_cleanup(execution_pid, role, True)
    if pending is not None:
        raise pending
    assert worker is not None and execution_pid is not None
    returncode = worker.proc.poll()
    if returncode is None:
        returncode = worker.proc.wait(timeout=1.0)
    return _ChildRun(
        execution_pid=execution_pid, launcher_pid=int(worker.launcher_pid),
        returncode=returncode, stdout=_read_log_tail(stdout_path),
        stderr=_read_log_tail(stderr_path, 4096), role=role,
        cleanup_confirmed=True,
    )


def _parse_managed_error(stdout: str, returncode: Optional[int]) -> Optional[BaseException]:
    if returncode != _MANAGED_ERROR_EXIT:
        return None
    hits = [line[len(_MANAGED_ERROR_MARKER):] for line in stdout.splitlines()
            if line.startswith(_MANAGED_ERROR_MARKER)]
    if len(hits) != 1:
        return None
    try:
        raw = json.loads(hits[0])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    detail = str(raw.get("detail") or "受管子进程基础设施故障")
    kind = str(raw.get("type") or "")
    stage = str(raw.get("stage") or "assign")
    if kind == "WorkerAdmissionBlocked":
        return WorkerAdmissionBlocked({0: detail})
    if kind == "WorkerSpawnCleanupError":
        return WorkerSpawnCleanupError(RuntimeError(detail), detail=detail)
    return WorkerJobUnavailable(detail, stage=stage)


def _parse_provenance_error(stdout: str, stderr: str) -> Optional[str]:
    for text in (stdout, stderr):
        for line in text.splitlines():
            if line.startswith(_PROVENANCE_ERROR_MARKER):
                raw_json = line[len(_PROVENANCE_ERROR_MARKER):]
                try:
                    payload = json.loads(raw_json)
                    if isinstance(payload, dict):
                        stage = str(payload.get("stage") or "unknown")
                        detail = str(payload.get("detail") or "快照或输入完整性校验失败")
                        return f"{stage}: {detail}"
                except (TypeError, ValueError, json.JSONDecodeError):
                    return raw_json[:240]
    return None


def _parse_child_result(job: _SeparationFallback, label: str, run: _ChildRun, *,
                        binding: dict[str, Any], snapshot: ModelSnapshot,
                        attempt_out: Path) -> list[str]:
    """Validate the success receipt against this attempt and the real files on disk."""
    reason = "cpu_worker" if job.used else "worker"
    managed_error = _parse_managed_error(run.stdout, run.returncode)
    if managed_error is not None:
        raise managed_error
    prov_detail = _parse_provenance_error(run.stdout, run.stderr)
    if prov_detail is not None:
        job.failure_reason = f"{reason}_result_provenance_mismatch"
        raise SeparationProvenanceError(f"{label}结果回执来源校验失败：{prov_detail}")
    if run.returncode != 0:
        # Re-hash the bound model snapshot on nonzero exit so post-load /
        # post-forward integrity failure surfaces as SeparationProvenanceError.
        try:
            current = verify_model_snapshot(snapshot)
        except SeparationProvenanceError as exc:
            job.failure_reason = f"{reason}_result_provenance_mismatch"
            raise SeparationProvenanceError(f"{label}结果回执来源校验失败：{exc}") from exc
        if current != snapshot.manifest or _snapshot_manifest_digest(current) != binding["model_digest"]:
            job.failure_reason = f"{reason}_result_provenance_mismatch"
            raise SeparationProvenanceError(f"{label}结果回执来源校验失败：模型快照摘要已变化")
        job.failure_reason = f"{reason}_failed"
        req_id = binding.get("request_id")
        if sys.platform == "darwin":
            if run.returncode == 1 and binding.get("device") == "auto" and isinstance(req_id, str) and req_id:
                marker = f"{_MPS_LOAD_OOM_MARKER}{req_id}:{run.execution_pid}"
                if run.stdout.splitlines().count(marker) == 1:
                    raise SeparationError(f"{label}加载模型时 MPS 内存不足。")
        elif run.returncode == 1 and binding.get("device") == "auto" and isinstance(req_id, str) and req_id:
            prefix = f"{_CUDA_LOAD_ERROR_MARKER}{req_id}:{run.execution_pid} "
            errors = [line[len(prefix):] for line in run.stdout.splitlines() if line.startswith(prefix)]
            if len(errors) == 1:
                detail = errors[0].strip()
                if _is_cuda_load_error_detail(detail):
                    raise SeparationError(f"{label}加载模型到 NVIDIA 显卡时失败（退出码 1）：{detail[:180]}")
        tail = " ".join(run.stderr.split())[-240:]
        raise SeparationError(
            f"{label}子进程失败（退出码 {run.returncode}）" + (f"：{tail}" if tail else ""))
    try:
        hits = [line[len(_RESULT_MARKER):] for line in run.stdout.splitlines()
                if line.startswith(_RESULT_MARKER)]
        if len(hits) != 1 or len(hits[0]) > 16 * 1024 * 1024:
            raise ValueError("missing or duplicate result receipt")
        raw = json.loads(hits[0], object_pairs_hook=_no_duplicate_json_keys,
                         parse_constant=_reject_json_constant)
        required = {
            "protocol", "request_id", "execution_pid", "device", "input_sha256",
            "model_digest", "model_files", "out_dir", "files",
        }
        if not isinstance(raw, dict) or set(raw) != required:
            raise ValueError("receipt fields do not match the protocol")
        if raw["protocol"] != _RESULT_PROTOCOL:
            raise ValueError("result protocol mismatch")
        if not isinstance(raw["request_id"], str) or not secrets.compare_digest(
                raw["request_id"], binding["request_id"]):
            raise ValueError("result request nonce mismatch")
        if type(raw["execution_pid"]) is not int or raw["execution_pid"] != run.execution_pid:
            raise ValueError("result execution PID mismatch")
        expected_dev = binding["device"]
        actual_dev = raw["device"]
        if expected_dev == "auto":
            if actual_dev not in ("cuda", "mps", "cpu"):
                raise ValueError("result device is invalid")
        elif actual_dev != expected_dev:
            raise ValueError("result device mismatch")
        if raw["input_sha256"] != binding["input_sha256"]:
            raise ValueError("result input digest mismatch")
        if raw["model_digest"] != snapshot.digest or raw["model_files"] != snapshot.manifest["files"]:
            raise ValueError("result model provenance mismatch")
        if not isinstance(raw["out_dir"], str) or not _same_path(raw["out_dir"], attempt_out):
            raise ValueError("result output directory mismatch")
        records = raw["files"]
        if not isinstance(records, list) or not records:
            raise ValueError("result has no artifacts")
        out_root = Path(os.path.realpath(attempt_out))
        verified: list[str] = []
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict) or set(record) != {"path", "relative", "size", "sha256"}:
                raise ValueError("invalid artifact record")
            rel = record["relative"]
            if (not isinstance(rel, str) or not rel or rel.startswith("/")
                    or "\\" in rel or any(part in ("", ".", "..") for part in rel.split("/"))):
                raise ValueError("invalid artifact relative path")
            if rel in seen:
                raise ValueError("duplicate artifact path")
            seen.add(rel)
            raw_path = record["path"]
            if not isinstance(raw_path, str):
                raise ValueError("invalid artifact path")
            candidate = Path(raw_path)
            real = Path(os.path.realpath(candidate))
            try:
                within = os.path.commonpath([_norm_path(out_root), _norm_path(real)]) == _norm_path(out_root)
            except ValueError:
                within = False
            if not within or real != out_root / rel or candidate.is_symlink() or not candidate.is_file():
                raise ValueError("artifact escaped its attempt output directory")
            size = record["size"]
            digest = record["sha256"]
            if type(size) is not int or size <= 0 or not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("invalid artifact size/hash")
            if candidate.stat().st_size != size or _path_sha256(candidate) != digest:
                raise ValueError("artifact content changed after worker receipt")
            verified.append(_VerifiedArtifact(
                str(candidate),
                relative=rel,
                size=size,
                sha256=digest,
                request_id=str(binding.get("request_id") or ""),
                model_digest=snapshot.digest,
            ))
        # Single final snapshot content check after artifact verification.
        final_model = verify_model_snapshot(snapshot)
        if final_model != snapshot.manifest or _snapshot_manifest_digest(final_model) != binding["model_digest"]:
            raise SeparationProvenanceError("模型快照摘要已变化")
        return verified
    except SeparationProvenanceError as exc:
        job.failure_reason = f"{reason}_result_provenance_mismatch"
        raise SeparationProvenanceError(f"{label}结果来源校验失败：{exc}") from exc
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError) as exc:
        job.failure_reason = f"{reason}_result_invalid"
        raise SeparationProvenanceError(f"{label}结果回执或产物校验失败：{type(exc).__name__}: {exc}") from exc


class _VerifiedArtifact(str):
    """Verified artifact path carrying immutable worker-receipt provenance."""

    relative: str
    size: int
    sha256: str
    request_id: str
    model_digest: str

    def __new__(cls, path: str, *, relative: str, size: int, sha256: str,
                request_id: str = "", model_digest: str = "") -> "_VerifiedArtifact":
        obj = super().__new__(cls, path)
        obj.relative = relative
        obj.size = int(size)
        obj.sha256 = sha256
        obj.request_id = request_id
        obj.model_digest = model_digest
        return obj


def _publish_outputs(
    files: list[str],
    dest_dir: Path,
    *,
    expected_digests: Optional[dict[str, tuple[int, str]]] = None,
) -> list[str]:
    """Transactionally publish verified artifacts into ``dest_dir`` with Win32 locking and rollback."""
    from ..project import store

    store.assert_not_bundled_write_target(dest_dir, what="分离产物发布目录")
    dest_dir.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(6)
    stage_dir = dest_dir / f".publish-stage-{tok}"
    backup_dir = dest_dir / f".publish-backup-{tok}"
    stage_created = False
    backup_created = False
    retained_backups: set[Path] = set()
    # Each entry: (temp, destination, expected_size, expected_sha, lock_handle, backup_path)
    staged: list[tuple[Path, Path, int, str, Optional[_WinFileReadHandle], Optional[Path]]] = []
    committed: list[tuple[Path, Optional[Path]]] = []
    handles: list[_WinFileReadHandle] = []
    names: set[str] = set()

    def _safe_unlink(p: Path) -> None:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass

    def _safe_rmdir(p: Path) -> None:
        try:
            p.rmdir()
        except OSError:
            pass

    def _replace_with_retry(src: Path, dst: Path) -> None:
        for attempt in range(5):
            try:
                os.replace(src, dst)
                return
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.02)

    try:
        # Phase 0: Validate inputs & create private staging directory.
        items_meta: list[tuple[Path, Path, int, str]] = []
        for item in files:
            source = Path(item)
            if not source.name or Path(source.name).name != source.name or source.name in (".", ".."):
                raise SeparationProvenanceError(f"分离产物文件名无效：{source.name!r}")
            if source.name in names:
                raise SeparationProvenanceError("分离产物文件名冲突")
            names.add(source.name)
            expected: Optional[tuple[int, str]] = None
            if isinstance(item, _VerifiedArtifact):
                expected = (item.size, item.sha256)
            elif expected_digests is not None:
                expected = expected_digests.get(str(item)) or expected_digests.get(source.name)
            if (expected is None or type(expected[0]) is not int or expected[0] <= 0
                    or not isinstance(expected[1], str) or len(expected[1]) != 64):
                raise SeparationProvenanceError(f"缺少待发布产物的已核验回执摘要：{source.name}")
            if source.is_symlink() or not source.is_file():
                raise SeparationProvenanceError(f"待发布产物不是常规文件：{source.name}")
            destination = dest_dir / source.name
            if destination.is_symlink():
                raise SeparationProvenanceError(f"发布目标不得为符号链接：{source.name}")
            items_meta.append((source, destination, expected[0], expected[1]))

        stage_dir.mkdir(parents=True, exist_ok=False)
        stage_created = True

        # Phase 1: Stage, acquire Win32 no-write handle, and verify against receipt digest.
        for source, destination, expected_size, expected_sha in items_meta:
            temp = stage_dir / f".{source.name}.{tok}.part"
            shutil.copyfile(source, temp)
            lock = _WinFileReadHandle(
                temp,
                expected_size=expected_size,
                expected_sha256=expected_sha,
                share_delete=True,
                label=source.name,
            )
            handles.append(lock)
            if not lock.os_locked:
                if temp.stat().st_size != expected_size or _path_sha256(temp) != expected_sha:
                    raise SeparationProvenanceError(f"发布产物与原始回执摘要不一致：{source.name}")
            staged.append((temp, destination, expected_size, expected_sha, lock, None))

        # Phase 2: Back up any pre-existing destination files before committing.
        # Update staged[i] immediately so mid-loop failures clean up earlier backups.
        for i, (temp, destination, expected_size, expected_sha, lock, _) in enumerate(staged):
            if destination.exists():
                if destination.is_symlink() or not destination.is_file():
                    raise SeparationProvenanceError(f"发布目标不是常规文件：{destination.name}")
                if not backup_created:
                    backup_dir.mkdir(parents=True, exist_ok=False)
                    backup_created = True
                backup_path = backup_dir / f".{destination.name}.{tok}.bak"
                shutil.copyfile(destination, backup_path)
                staged[i] = (temp, destination, expected_size, expected_sha, lock, backup_path)

        # Phase 3: Commit all files and immediately verify identity + content post-replace.
        published: list[str] = []
        try:
            for temp, destination, expected_size, expected_sha, lock, backup_path in staged:
                os.replace(temp, destination)
                committed.append((destination, backup_path))
                if lock is not None and lock.os_locked:
                    final_real = lock.final_path()
                    dest_real = _strip_extended_prefix(os.path.realpath(str(destination)))
                    if os.path.normcase(final_real) != os.path.normcase(dest_real):
                        raise SeparationProvenanceError(
                            f"发布提交后产物身份不一致：{destination.name}"
                        )
                if (destination.is_symlink() or not destination.is_file()
                        or destination.stat().st_size != expected_size
                        or _path_sha256(destination) != expected_sha):
                    raise SeparationProvenanceError(
                        f"发布提交后产物与原始回执摘要不一致：{destination.name}"
                    )
                published.append(str(destination))
            return published
        except BaseException:
            # Phase 4: Release locks first, then roll back every committed destination.
            for lk in handles:
                lk.close()
            handles.clear()
            for destination, backup_path in reversed(committed):
                if backup_path is not None and backup_path.exists():
                    try:
                        _replace_with_retry(backup_path, destination)
                    except OSError:
                        # Preserve the backup if rollback failed so the user never loses data.
                        retained_backups.add(backup_path)
                else:
                    _safe_unlink(destination)
            raise
    finally:
        for lk in handles:
            lk.close()
        handles.clear()
        for temp, _, _, _, _, backup_path in staged:
            _safe_unlink(temp)
            if backup_path is not None and backup_path not in retained_backups:
                _safe_unlink(backup_path)
        if backup_created and not retained_backups:
            _safe_rmdir(backup_dir)
        if stage_created:
            _safe_rmdir(stage_dir)


def _run_child(args: dict, cancel, progress: Optional[Callable[[float, str], None]],
               stall_s: Optional[float], python: Optional[str], device: str,
               label: str, frac_base: float, frac_span: float,
               *, job: Optional[_SeparationFallback] = None) -> list[str]:
    """Run verified separation pass(es) using the shared managed process supervisor.

    Every attempt receives its own output directory, nonce, execution-PID
    handshake, immutable model snapshot and input digest.  A ROCm typed failure
    is only accepted after the failed tree is reaped; the new CPU worker uses a
    fresh nonce/directory and repeats all post-load/post-run checks.
    """
    from ..align.backends.rocm_process import _assert_spawn_admitted
    from ..interfaces import Cancelled

    owns_job = job is None
    if job is None:
        job = _SeparationFallback(str(args.get("model_filename") or "unknown"))
    current_role = "rocm_auto"
    parent_locks: list[_WinFileReadHandle] = []
    try:
        _raise_if_cancelled(cancel)
        _assert_spawn_admitted()
        snapshot = _snapshot_for_job(
            job, args, cancel, progress=progress, stall_s=stall_s, python=python,
        )
        _raise_if_cancelled(cancel)
        _assert_spawn_admitted()
        input_path = str(args["input"])
        input_sha = _path_sha256(Path(input_path))
        # Parent-side FILE_SHARE_READ handles close the gap between GPU exit and CPU startup.
        parent_locks.append(_WinFileReadHandle(
            Path(input_path), expected_sha256=input_sha, share_delete=False,
            label=Path(input_path).name,
        ))
        snap_dir = Path(snapshot.model_dir)
        for rec in snapshot.manifest["files"]:
            parent_locks.append(_WinFileReadHandle(
                snap_dir / rec["path"],
                expected_size=rec["size"],
                expected_sha256=rec["sha256"],
                expected_parent=snap_dir,
                share_delete=False,
                label=rec["path"],
            ))
        dest_dir = Path(args["out_dir"])
        base_attempts = dest_dir.parent / ".separation-attempts"

        def launch(role: str, wire_device: str, token: str, model: ModelSnapshot) -> tuple[_ChildRun, dict[str, Any], Path]:
            attempt_dir = base_attempts / token
            attempt_out = attempt_dir / "output"
            expected_device = "cpu" if wire_device == "cpu" else "auto"
            binding = _make_binding(
                model, request_id=token, device=expected_device,
                input_sha256=input_sha, input_path=input_path, out_dir=str(attempt_out),
            )
            wire = {
                **args, "model_dir": model.model_dir, "out_dir": str(attempt_out),
                "device": wire_device,
                _CHILD_PROTOCOL_KEY: {"protocol": _ROCM_FAILURE_PROTOCOL, "request_id": token},
                _BINDING_KEY: binding, _ATTEMPT_DIR_KEY: str(attempt_dir),
            }
            on_spawn = (lambda pid: job.record_cpu_spawn(pid, label)) if role == "cpu_fallback" else None
            run = _supervise_child(
                wire, cancel, progress, stall_s, python, label, frac_base, frac_span,
                role=role, job=job, on_spawn=on_spawn,
            )
            return run, {"binding": binding, "token": token, "out": attempt_out}, attempt_out

        if job.cpu_only:
            role, wire_device = "cpu_fallback", "cpu"
        elif device != "auto" or args.get("device", "auto") != "auto":
            role, wire_device = "cpu_direct", "cpu"
        else:
            role, wire_device = "rocm_auto", "auto"
        current_role = role

        token = secrets.token_hex(16)
        run, meta, attempt_out = launch(role, wire_device, token, snapshot)
        prov_detail = _parse_provenance_error(run.stdout, run.stderr)
        if prov_detail is not None:
            reason_prefix = "cpu_worker" if job.used else "worker"
            job.failure_reason = f"{reason_prefix}_result_provenance_mismatch"
            raise SeparationProvenanceError(f"{label}结果回执来源校验失败：{prov_detail}")
        typed = None
        if role == "rocm_auto":
            typed = _parse_rocm_failure(run.stdout, run.returncode, token, run.execution_pid)
            if typed is not None:
                job.record_rocm_failure(typed, run.execution_pid, label)
        if typed is not None:
            _raise_if_cancelled(cancel)
            _assert_spawn_admitted()
            cpu_token = secrets.token_hex(16)
            current_role = "cpu_fallback"
            run, meta, attempt_out = launch("cpu_fallback", "cpu", cpu_token, snapshot)
            token = cpu_token
            role = "cpu_fallback"
        files = _parse_child_result(
            job, label, run, binding=meta["binding"], snapshot=snapshot, attempt_out=meta["out"],
        )
        _raise_if_cancelled(cancel)
        files = _publish_outputs(files, dest_dir)
        _raise_if_cancelled(cancel)
        if owns_job:
            job.finish()
        return files
    except BaseException as exc:
        if isinstance(exc, WorkerSpawnCleanupError):
            job.record_spawn_cleanup_error(exc, role=current_role)
        elif isinstance(exc, (WorkerAdmissionBlocked, WorkerJobUnavailable)) and job.used:
            job.failure_reason = "worker_admission_or_job_blocked"
        elif isinstance(exc, SeparationProvenanceError) and not job.failure_reason:
            job.failure_reason = f"{'cpu_worker' if job.used else 'worker'}_publish_provenance_mismatch"
        if owns_job:
            job.finish(exc)
        raise
    finally:
        for lk in parent_locks:
            lk.close()
        parent_locks.clear()


def _pitch_down(x: np.ndarray, sr: int, semitones: int) -> tuple[np.ndarray, int]:
    """Lower pitch by ``semitones`` via a resample-rate change: the result is longer, still
    labelled at ``sr``.  Returns ``(audio, shifted_sr)``; shifting back uses the exact inverse
    integer ratio, so the timeline is preserved."""
    shifted_sr = int(round(sr * 2 ** (semitones / 12)))
    return resample(x, sr, shifted_sr), shifted_sr


def separate(original_path, out_dir, preset: str = "karaoke-roformer", cancel=None,
             progress: Optional[Callable[[float, str], None]] = None, *, stall_s: Optional[float] = None,
             python: Optional[str] = None, device: str = "auto") -> SeparationOutput:
    """Separate ``original_path`` into vocals / instrumental WAVs in ``out_dir``.

    High-pitch presets (``pitch_down_semitones``) shift the input down before separation and
    shift the stems back afterwards; presets with ``cleanup_model_filename`` run a second pass
    over the instrumental to catch leaked high vocals.
    """
    job = _SeparationFallback(preset)
    try:
        result = _separate_with_job(
            original_path, out_dir, preset, cancel=cancel, progress=progress,
            stall_s=stall_s, python=python, device=device, job=job,
        )
        _raise_if_cancelled(cancel)
    except BaseException as exc:
        job.finish(exc)
        raise
    job.finish()
    return result


def _separate_with_job(original_path, out_dir, preset: str, *, cancel=None,
                       progress: Optional[Callable[[float, str], None]] = None,
                       stall_s: Optional[float] = None, python: Optional[str] = None,
                       device: str = "auto", job: _SeparationFallback) -> SeparationOutput:
    from ..align.backends.rocm_process import _assert_spawn_admitted

    p = get_preset(preset)
    job.preset = p.name
    if device not in ("auto", "cpu"):
        raise SeparationError(f"不支持的分离设备：{device}（可选 auto / cpu）")
    version = ensure_available()
    _raise_if_cancelled(cancel)
    _assert_spawn_admitted()
    original_path = Path(original_path)
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    decoded = out_dir / "input.wav"
    cleanup_raw: Optional[Path] = None
    cleanup_in: Optional[Path] = None
    # Decode & preprocess BEFORE touching disk or model directories so a late
    # cancellation / admission block leaves zero newly written artifacts.
    orig, sr = load_audio(original_path)
    separator_input = to_stereo(orig)

    shifted_sr = 0
    if p.pitch_down_semitones:
        separator_input, shifted_sr = _pitch_down(separator_input, sr, p.pitch_down_semitones)
    padding_samples = max(0, p.minimum_input_samples - separator_input.shape[1])
    if padding_samples:
        separator_input = np.pad(separator_input, ((0, 0), (0, padding_samples)), mode="constant")
    _raise_if_cancelled(cancel)
    _assert_spawn_admitted()

    out_dir_existed = out_dir.exists()
    attempts_dir = out_dir / ".separation-attempts"
    attempts_dir_existed = attempts_dir.exists()
    raw_dir_created = False
    decoded_created = False
    cleanup_dir_created = False
    cleanup_in_created = False
    try:
        if not raw_dir.exists():
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_dir_created = True
        # the separator always reads a WAV decoded by our own loader: the same
        # decoder (and time origin) as alignment, and no dependency on the
        # separator's handling of the source container
        decoded_created = True
        write_wav(decoded, separator_input, sr, subtype="FLOAT")

        started = time.monotonic()
        span1 = 0.5 if p.cleanup_model_filename else 0.85
        args = {"input": str(decoded), "out_dir": str(raw_dir), "model_filename": p.model_filename,
                "sample_rate": sr, "device": device, "model_dir": str(model_dir_for(p.model_filename))}
        if progress:
            notes = [p.architecture, f"设备 {device}"]
            if p.pitch_down_semitones:
                notes.append(f"先降 {p.pitch_down_semitones} 个半音再分离")
            if p.cleanup_model_filename:
                notes.append("之后还有一次高音清理")
            progress(0.05, f"加载分离模型 {p.model_filename}（{'，'.join(notes)}）")
        files = _run_child(args, cancel, progress, stall_s, python, device, "人声分离", 0.05, span1, job=job)
        v_raw, i_raw, others = _classify_outputs(files, raw_dir)
        merged_from: Optional[list[str]] = None
        if i_raw is None:
            if not others:
                raise SeparationError(
                    f"分离器没有输出伴奏分轨，也没有其他分轨可合并为伴奏：{[Path(f).name for f in files]}")
            # multi-stem model (Demucs): Drums + Bass + Other summed into the instrumental
            merged_from = [o.name for o in others]
            i_raw = _merge_stems(others, sr, raw_dir / "input_(Instrumental)_merged.wav")
        if progress:
            took = int(time.monotonic() - started)
            what = f"分离完成，输出 {len(files)} 个分轨"
            if merged_from:
                what += f"；无伴奏轨，{len(merged_from)} 个非人声分轨（{'、'.join(merged_from)}）已合并为伴奏"
            progress(0.05 + span1, f"{what}，用时 {took // 60}:{took % 60:02d}")

        report: dict = {
            "preset": p.name, "model_filename": p.model_filename, "architecture": p.architecture,
            "license_note": p.license_note, "audio_separator_version": version,
            "config": {
                "sample_rate": sr, "output_format": "WAV", "normalization": 0.9, "device": device,
                "input_channels": int(orig.shape[0]), "separator_channels": int(separator_input.shape[0]),
                "minimum_window_padding_samples": int(padding_samples),
                "pitch_down_semitones": int(p.pitch_down_semitones),
                "channel_conversion": (
                    "unchanged" if orig.shape[0] == 2 else
                    "mono duplicated to stereo" if orig.shape[0] == 1 else
                    "12-channel AV3A speaker downmix" if orig.shape[0] == 12 else
                    f"{orig.shape[0]}-channel averaged to mono, then duplicated to stereo"
                ),
            },
            "original_sha256": file_sha256(original_path), "original_num_samples": int(orig.shape[1]),
            "extra_outputs": [o.name for o in others],
        }
        if merged_from:
            report["instrumental_merged_from"] = merged_from

        pad = int(round(p.leading_padding_samples * sr / 44100))
        stems: dict[str, np.ndarray] = {}
        for role, raw in (("vocals", v_raw), ("instrumental", i_raw)):
            x, xsr = load_audio(raw)
            if xsr != sr:
                raise SeparationError(f"{role} stem sample rate {xsr} != original {sr}; refusing to resample silently")
            if shifted_sr:
                x = resample(x, shifted_sr, sr)  # shift back up: exact inverse ratio
            if padding_samples:
                x = x[:, :orig.shape[1] + pad]
            fixed, action = fix_stem_length(x, orig.shape[1], leading_padding=pad, max_mismatch=int(sr * 1.0))
            stems[role] = fixed
            report[f"{role}_length_fix"] = action

        if p.cleanup_model_filename:
            _raise_if_cancelled(cancel)
            _assert_spawn_admitted()
            if progress:
                progress(0.58, "二次清理：提取伴奏中残留的高音人声")
            cleanup_raw = out_dir / "raw_cleanup"
            if not cleanup_raw.exists():
                cleanup_raw.mkdir(exist_ok=True)
                cleanup_dir_created = True
            cleanup_in = out_dir / "cleanup_input.wav"
            cleanup_in_created = True
            write_wav(cleanup_in, stems["instrumental"], sr, subtype="FLOAT")
            cargs = {"input": str(cleanup_in), "out_dir": str(cleanup_raw),
                     "model_filename": p.cleanup_model_filename, "sample_rate": sr,
                     "device": device, "model_dir": str(model_dir_for(p.cleanup_model_filename))}
            cfiles = _run_child(cargs, cancel, progress, stall_s, python, device, "二次清理", 0.58, 0.32, job=job)
            cv_raw, ci_raw, cothers = _classify_outputs(cfiles, cleanup_raw)
            if ci_raw is None:
                if not cothers:
                    raise SeparationError(
                        "二次清理没有输出伴奏分轨，也没有其他分轨可合并："
                        f"{[Path(f).name for f in cfiles]}")
                ci_raw = _merge_stems(cothers, sr, cleanup_raw / "cleanup_(Instrumental)_merged.wav")
            if progress:
                took = int(time.monotonic() - started)
                progress(0.90, f"二次清理完成，累计用时 {took // 60}:{took % 60:02d}")
            for role, craw in (("vocals", cv_raw), ("instrumental", ci_raw)):
                x, xsr = load_audio(craw)
                if xsr != sr:
                    raise SeparationError(f"二次清理 {role} stem sample rate {xsr} != original {sr}; refusing to resample silently")
                fixed, action = fix_stem_length(x, orig.shape[1], max_mismatch=int(sr * 1.0))
                if role == "vocals":
                    stems["vocals"] = stems["vocals"] + fixed
                else:
                    stems["instrumental"] = fixed
                report.setdefault("cleanup_pass", {
                    "model_filename": p.cleanup_model_filename,
                    "extra_outputs": [o.name for o in cothers],
                })[f"{role}_length_fix"] = action

        if p.residual_instrumental:
            # residual instrumental: the harmony / backing vocals the model left behind keep their
            # original waveform (untouched phase & spectrum); both stems are on the original timeline
            # after fix_stem_length, so the subtraction is sample-exact
            ref = to_stereo(orig)
            stems["instrumental"] = (ref - stems["vocals"]).astype(np.float32)
            report["instrumental_source"] = "residual (original - vocals)"

        if progress:
            progress(0.92, "检查分轨时间轴")
        outputs = {}
        for role in ("vocals", "instrumental"):
            outputs[role] = write_stem(out_dir / role, stems[role], sr)
        report["sync"] = {
            "vocals": check_stem_sync(orig, stems["vocals"], sr, "vocals", other_stem=stems["instrumental"]),
            "instrumental": check_stem_sync(orig, stems["instrumental"], sr, "instrumental"),
        }
        report["elapsed_s"] = round(time.monotonic() - started, 2)
        if progress:
            lag_v = report["sync"]["vocals"]["lag_ms"]
            lag_i = report["sync"]["instrumental"]["lag_ms"]
            progress(0.97, f"时间轴检查：人声 {lag_v:+.1f} ms，伴奏 {lag_i:+.1f} ms")
            took = int(report["elapsed_s"])
            progress(1.0, f"完成（总用时 {took // 60}:{took % 60:02d}）")
        if job.used:
            report["runtime_fallback"] = job.evidence()
        return SeparationOutput(outputs["vocals"], outputs["instrumental"], report)
    except BaseException:
        for tmp_file, was_created in ((decoded, decoded_created), (cleanup_in, cleanup_in_created)):
            if was_created and tmp_file is not None:
                try:
                    tmp_file.unlink(missing_ok=True)
                except OSError:
                    pass
        for tmp_dir, was_created in ((raw_dir, raw_dir_created), (cleanup_raw, cleanup_dir_created)):
            if was_created and tmp_dir is not None:
                try:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except OSError:
                    pass
        if not attempts_dir_existed:
            try:
                attempts_dir.rmdir()
            except OSError:
                pass
        if not out_dir_existed:
            try:
                out_dir.rmdir()
            except OSError:
                pass
        raise


def _apply_safe_cache_env(env: dict[str, str]) -> None:
    """Redirect Python bytecode and Numba JIT caches away from read-only/verified runtime trees."""
    try:
        from ..project import store

        install_mode = env.get("MILIKARA_INSTALL_MODE", "").strip().lower()
        rt_root_raw = env.get("MILIKARA_RUNTIME_ROOT", "").strip()
        protected: list[Path] = []
        if install_mode == "installed" and rt_root_raw:
            protected.append(Path(rt_root_raw))
        home = store.home_dir()
        protected.append(home / "gpu-runtime")

        def _needs_redirect(key: str) -> bool:
            val = env.get(key, "").strip()
            if not val:
                return True
            cand = Path(val).expanduser()
            return any(store._paths_overlap(cand, p) for p in protected)

        if _needs_redirect("NUMBA_CACHE_DIR"):
            numba_dir = store.cache_dir("numba")
            env["NUMBA_CACHE_DIR"] = str(numba_dir)
        if _needs_redirect("PYTHONPYCACHEPREFIX"):
            pycache_dir = store.cache_dir("pycache")
            env["PYTHONPYCACHEPREFIX"] = str(pycache_dir)
    except Exception:
        pass


def _child_env(*, cpu_only: bool = False) -> dict:
    """The separator runs ``ffmpeg`` from PATH: the one MiliKara uses goes first.  UTF-8 output
    (its progress bars) in any locale."""
    from .io import ffmpeg_path

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("AUDIO_SEPARATOR_MODEL_DIR", None)
    _apply_safe_cache_env(env)
    if cpu_only:
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        ff = ffmpeg_path()
    except Exception:
        ff = None
    if ff and os.path.isabs(ff):
        env["PATH"] = os.path.dirname(ff) + os.pathsep + env.get("PATH", "")
    return env


# approximate download size in MiB, for reminding before a first use
_PRESET_DOWNLOAD_MB: dict[str, int] = {
    "melband-roformer": 961, "karaoke-roformer": 871, "bs-roformer": 610, "mdx-fast": 64,
    "demucs-htdemucs": 320, "mdx23c-instvoc": 51, "kim-vocal-2": 64,
    "instvoc-duality-v2": 1639, "melband-roformer-hi": 1012, "karaoke-roformer-hi": 871,
    "karaoke-roformer-keepchorus": 871,
}


def is_preset_downloaded(p: SeparationPreset, directory: Optional[Path] = None) -> bool:
    """Whether the model weights this preset needs are already on disk."""
    if directory is not None:
        return _model_present_in(directory, p.model_filename) and _model_present_in(directory, p.cleanup_model_filename)
    dirs = [models_dir()]
    if (b := bundled_separation_dir()) is not None:
        dirs.append(b)
    return (any(_model_present_in(cand, p.model_filename) for cand in dirs)
            and any(_model_present_in(cand, p.cleanup_model_filename) for cand in dirs))


def preset_dicts() -> list[dict]:
    out = []
    for p in PRESETS:
        item = asdict(p)
        item["downloaded"] = is_preset_downloaded(p)
        item["download_mb"] = _PRESET_DOWNLOAD_MB.get(p.name)
        out.append(item)
    return out
