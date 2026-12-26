import gc
import sys
import types
import weakref

import pytest

from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.gpu import GpuInferenceError


class _Tensor:
    def __init__(self, device="cpu"):
        self.device = device


class _Model:
    def __init__(self, source):
        self.source = source
        self.parameter = _Tensor()
        self.config = types.SimpleNamespace(
            pad_token_id=0,
            conv_kernel=[10, 3, 3, 2],
            conv_stride=[5, 2, 2, 2],
            vocab_size=4,
        )

    def eval(self):
        return self

    def to(self, device):
        self.parameter.device = device
        return self

    def parameters(self):
        return iter((self.parameter,))

    def buffers(self):
        return iter(())


class _Tokenizer:
    pad_token_id = 0
    word_delimiter_token = "|"
    all_special_tokens = ["[UNK]", "[PAD]"]

    def get_vocab(self):
        return {"[PAD]": 0, "<u>": 1, "|": 2, "[UNK]": 3}


class _FeatureExtractor:
    sampling_rate = 16000
    do_normalize = True


@pytest.fixture(autouse=True)
def _clean_model_cache():
    W._MODEL_CACHE.clear()
    W._SOURCE_CACHE.clear()
    yield
    W._MODEL_CACHE.clear()
    W._SOURCE_CACHE.clear()
    W._reset_rocm_recovery_state_for_tests()


def _make_snapshot(directory):
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "vocab.json").write_text("{}", encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"test-weight-fixture")
    return directory


def _install_fake_transformers(monkeypatch, *, strict_kwargs=True):
    calls = []

    def from_model(source, **kwargs):
        if strict_kwargs:
            assert kwargs == {"local_files_only": True}
        calls.append(("model", source))
        return _Model(source)

    transformers = types.SimpleNamespace(
        Wav2Vec2ForCTC=types.SimpleNamespace(from_pretrained=from_model),
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda source, **kwargs: (calls.append(("tokenizer", source)) or _Tokenizer())
        ),
        AutoFeatureExtractor=types.SimpleNamespace(
            from_pretrained=lambda source, **kwargs: (calls.append(("feature", source)) or _FeatureExtractor())
        ),
    )
    torch = types.SimpleNamespace(version=types.SimpleNamespace(hip="6.2-test"))
    monkeypatch.setattr(W, "_import_ml", lambda: (torch, transformers))
    return calls


def test_model_cache_is_isolated_by_concrete_snapshot(monkeypatch, tmp_path):
    calls = _install_fake_transformers(monkeypatch)
    first_dir = tmp_path / "install-a"
    second_dir = tmp_path / "install-b"
    _make_snapshot(first_dir)
    _make_snapshot(second_dir)

    first = W.load_model("org/m", "rev", "cpu", source_hint=str(first_dir))
    assert W.load_model("org/m", "rev", "cpu", source_hint=str(first_dir)) is first
    assert calls == [("model", str(first_dir)), ("tokenizer", str(first_dir)), ("feature", str(first_dir))]

    second = W.load_model("org/m", "rev", "cpu", source_hint=str(second_dir))
    assert second is not first
    assert second["model"] is not first["model"]
    assert second["source"] == str(second_dir)
    assert calls[-3:] == [
        ("model", str(second_dir)), ("tokenizer", str(second_dir)), ("feature", str(second_dir)),
    ]
    # Only the active provenance stays cached for a model/device.  Returning to
    # the first snapshot reloads it rather than returning B under A's identity.
    reloaded = W.load_model("org/m", "rev", "cpu", source_hint=str(first_dir))
    assert reloaded is not first and reloaded is not second
    assert reloaded["source"] == str(first_dir)
    assert len([entry for entry in calls if entry[0] == "model"]) == 3


def test_drop_failed_model_evicts_every_snapshot_for_same_device(monkeypatch, tmp_path):
    _install_fake_transformers(monkeypatch)
    first_dir = tmp_path / "install-a"
    second_dir = tmp_path / "install-b"
    _make_snapshot(first_dir)
    _make_snapshot(second_dir)
    first = W.load_model("org/m", "rev", "cpu", source_hint=str(first_dir))
    second = W.load_model("org/m", "rev", "cpu", source_hint=str(second_dir))
    other = W.load_model("org/other", "rev", "cpu", source_hint=str(first_dir))

    backend = W.Wav2Vec2CTCBackend("org/m", "rev", "cpu")
    backend.device = "cpu"
    backend._entry = second
    backend._drop_failed_model()

    assert backend._entry is None
    assert W.load_model("org/other", "rev", "cpu", source_hint=str(first_dir)) is other
    assert W.load_model("org/m", "rev", "cpu", source_hint=str(first_dir)) is not first
    assert W.load_model("org/m", "rev", "cpu", source_hint=str(second_dir)) is not second


def _strict_load_failure(backend):
    try:
        backend._load_gpu_strict()
    except GpuInferenceError as exc:
        return exc
    raise AssertionError("placement mismatch must fail strictly")


def test_placement_mismatch_scrubs_rejected_gpu_model_from_error(monkeypatch, tmp_path):
    _install_fake_transformers(monkeypatch)
    source = tmp_path / "install-gpu"
    _make_snapshot(source)
    entry = W.load_model("org/m", "rev", "cpu", source_hint=str(source))
    model_ref = weakref.ref(entry["model"])
    # Simulate the real post-load state: the loader published an entry for
    # cuda:1 while the model's parameters unexpectedly stayed on CPU.
    fingerprint = entry["source_fingerprint"]
    cpu_key = W._model_cache_key("org/m", "rev", "cpu", str(source), fingerprint)
    assert W._MODEL_CACHE.pop(cpu_key) is entry
    gpu_key = W._model_cache_key("org/m", "rev", "cuda:1", str(source), fingerprint)
    W._MODEL_CACHE[gpu_key] = entry
    backend = W.Wav2Vec2CTCBackend("org/m", "rev", "cuda:1", source_hint=str(source))
    backend.device = "cuda:1"
    monkeypatch.setattr(W, "load_model", lambda *args, **kwargs: entry)

    exc = _strict_load_failure(backend)
    assert "模型参数/缓冲区实际位于" in str(exc) and "cuda:1" in str(exc)
    assert backend._entry is None
    assert W._MODEL_CACHE == {}
    del entry
    gc.collect()
    assert model_ref() is None


@pytest.mark.parametrize(
    "failure_type, message",
    [(OSError, "tokenizer files unreadable"), (ValueError, "invalid tokenizer config")],
)
def test_unexpected_load_error_after_gpu_move_releases_cached_model(
    monkeypatch, tmp_path, failure_type, message,
):
    _install_fake_transformers(monkeypatch)
    source = tmp_path / "install-gpu"
    _make_snapshot(source)
    model_refs = []
    binding = W._model_source_binding("org/m", "rev", source_hint=str(source))[0]

    def failing_load_model(model_id, revision, device, **kwargs):
        # Simulate transformers having moved the weights to the GPU before a
        # later tokenizer/config operation raises an ordinary Python error.
        model = _Model(str(source)).to(device)
        entry = {"model": model, "source": str(source)}
        W._MODEL_CACHE[W._model_cache_key(model_id, revision, device, str(source), binding.fingerprint)] = entry
        model_refs.append(weakref.ref(model))
        raise failure_type(message)

    monkeypatch.setattr(W, "load_model", failing_load_model)
    backend = W.Wav2Vec2CTCBackend("org/m", "rev", "cuda:1", source_hint=str(source))
    backend.device = "cuda:1"

    try:
        backend._load_gpu_strict()
    except BaseException as exc:
        assert type(exc) is failure_type
        assert message in str(exc)
        frame_names = []
        tb = exc.__traceback__
        while tb is not None:
            frame_names.append(tb.tb_frame.f_code.co_name)
            tb = tb.tb_next
        assert "failing_load_model" not in frame_names
        assert W._MODEL_CACHE == {}
        assert backend._entry is None
        gc.collect()
        assert model_refs and model_refs[0]() is None
        del exc
    else:
        raise AssertionError("unexpected loading error must propagate")


@pytest.mark.parametrize("replacement", ["weights", "config"])
def test_second_gpu_load_rejects_snapshot_changed_after_preflight(
    monkeypatch, tmp_path, replacement,
):
    """A pinned preflight must not publish a second load from changed bytes."""
    calls = _install_fake_transformers(monkeypatch)
    source = tmp_path / "install-gpu"
    _make_snapshot(source)
    backend = W.Wav2Vec2CTCBackend(
        "org/m", "rev", "cuda:1", source_hint=str(source), cpu_fallback=False,
    )
    backend.device = "cuda:1"
    pinned = backend._pin_model_source(allow_download=True)

    if replacement == "weights":
        (source / "model.safetensors").write_bytes(b"replacement-weights")
    else:
        (source / "config.json").write_text('{"changed": true}', encoding="utf-8")

    with pytest.raises(GpuInferenceError, match="二次加载来源与预检固定快照不一致"):
        backend._load_gpu_strict()

    assert backend._entry is None
    assert backend._pinned_source == pinned
    assert W._MODEL_CACHE == {}
    assert [kind for kind, _ in calls] == ["model", "tokenizer", "feature"]


def test_gpu_cache_hit_rejects_entry_bound_to_a_different_snapshot_pin(
    monkeypatch, tmp_path,
):
    """The second load's cache-hit branch is a GPU publication boundary too."""
    _install_fake_transformers(monkeypatch)
    source_a = tmp_path / "install-a"
    source_b = tmp_path / "install-b"
    _make_snapshot(source_a)
    _make_snapshot(source_b)
    (source_b / "model.safetensors").write_bytes(b"a-different-weight-snapshot")

    backend = W.Wav2Vec2CTCBackend(
        "org/m", "rev", "cuda:1", source_hint=str(source_a), cpu_fallback=False,
    )
    backend.device = "cuda:1"
    pinned_a = backend._pin_model_source(allow_download=True)
    entry_b = W.load_model(
        "org/m", "rev", "cuda:1", source_hint=str(source_b),
    )
    assert entry_b["model_source"].fingerprint != pinned_a.fingerprint

    # Simulate the cached entry selected during the second GPU load having
    # been populated by B rather than the snapshot pinned during preflight A.
    backend._entry = entry_b
    with pytest.raises(GpuInferenceError, match="缓存模型来源与预检固定快照不一致"):
        backend._load_gpu_strict()
    assert backend._entry is None
    assert W._MODEL_CACHE == {}


@pytest.mark.parametrize(
    ("requested", "expected_device"),
    [("cpu", "cpu"), ("mps", "mps"), ("cuda:0", "cuda:0")],
)
def test_ordinary_devices_keep_incomplete_legacy_snapshot_without_strict_pin(
    monkeypatch, tmp_path, requested, expected_device,
):
    """Non-ROCm CPU/MPS/CUDA must not require ROCm's complete pinned snapshot."""
    calls = _install_fake_transformers(monkeypatch)
    source = tmp_path / "ordinary-incomplete"
    _make_snapshot(source)
    (source / "model.safetensors").unlink()
    if requested.startswith("cuda"):
        # A non-ROCm torch build may expose no ``version`` attribute at all.
        original_import = W._import_ml

        def import_without_torch_version():
            _torch, transformers = original_import()
            return types.SimpleNamespace(), transformers

        monkeypatch.setattr(W, "_import_ml", import_without_torch_version)

    backend = W.Wav2Vec2CTCBackend(str(source), "rev", requested)
    info = backend.info()
    assert info.extra["device"] == expected_device
    assert backend._pinned_source is None
    assert backend._metadata_entry is None

    entry = backend._load()
    assert entry["source"] == str(source)
    assert entry["snapshot"] == str(source)
    assert entry["model_source"].snapshot == str(source)
    assert entry["model_source"].loader_kwargs == (("local_files_only", True),)
    assert backend._pinned_source is None
    assert backend._entry is entry
    assert backend.device == expected_device
    assert calls and all(seen_source == str(source) for _, seen_source in calls)
    assert "model" in [kind for kind, _ in calls]


def test_legacy_relative_and_hub_ids_never_get_substituted_with_another_snapshot(
    monkeypatch, tmp_path,
):
    """Without a local snapshot, legacy loading must retain the original id."""
    calls = _install_fake_transformers(monkeypatch, strict_kwargs=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(W, "model_cache_dir", lambda _model_id: None)

    def no_snapshot_download(*_args, **_kwargs):
        raise FileNotFoundError("offline fixture has no Hub cache")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=no_snapshot_download),
    )
    (tmp_path / "relative-model").mkdir()
    _make_snapshot(tmp_path / "another-local-snapshot")
    monkeypatch.chdir(tmp_path)

    for model_id in ("./relative-model", "org/not-present"):
        calls.clear()
        entry = W.load_model(model_id, "rev", "cpu")
        assert entry["source"] == model_id
        assert entry["snapshot"] is None
        assert entry["model_source"].source == model_id
        assert entry["model_source"].snapshot is None
        assert entry["model_source"].loader_kwargs == (("revision", "rev"),)
        assert calls == [
            ("model", model_id), ("tokenizer", model_id), ("feature", model_id),
        ]
