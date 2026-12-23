"""TimestralLoRA: LoRA injection, per-fold fine-tune, adapter serving — CPU-only.

The pretrained pipeline is faked (no weight download, no GPU probe); the fake
forecast is differentiable through the model so gradients reach the adapters.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from hexaload.models import TimestralLoRA, tsfm_lora
from hexaload.models.tsfm_lora import (
    LoRALinear,
    finetune_lora,
    inject_lora,
    lora_state_dict,
    save_adapter,
)

LEVELS = (0.1, 0.5, 0.9)


def make_xy(n: int = 24 * 20):
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    y = pd.Series(
        50_000 + 3_000 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 100, n),
        index=idx,
        name="y",
    )
    X = pd.DataFrame(
        {"wx": rng.normal(size=n), "cal": (idx.dayofweek >= 5).astype(float)}, index=idx
    )
    return X, y


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class FakePipe:
    patch_size = 8

    def __init__(self) -> None:
        self.model = FakeModel()
        self.device = torch.device("cpu")

    def forecast(self, context, prediction_length, known_covariates=None, **kw):
        h = prediction_length
        base = float(np.nanmean(np.asarray(context, dtype=np.float32)))
        q = np.stack([base + (a - 0.5) * 2000 for a in LEVELS], axis=0)  # (Q,)
        Q = np.repeat(q[None, :], h, axis=0)  # (H, Q)
        return SimpleNamespace(
            quantiles=torch.tensor(Q)[None, None],  # (1, 1, H, Q)
            quantile_levels=LEVELS,
            median=torch.tensor(np.full(h, base))[None, None],
        )


def fake_forecast_grad(pipe, context, prediction_length, known_covariates=None, **kw):
    ctx = torch.as_tensor(np.asarray(context), dtype=torch.float32)  # (B, L)
    z = pipe.model(ctx[:, -4:])  # (B, 3) — differentiable through the adapters
    q = z[:, None, None, :] * torch.tensor(LEVELS, dtype=z.dtype)[None, None, None, :]
    q = q.expand(ctx.shape[0], 1, prediction_length, len(LEVELS))  # (B, 1, H, Q)
    return SimpleNamespace(quantiles=q, quantile_levels=LEVELS)


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> FakePipe:
    pipe = FakePipe()  # shared across fits: exercises the reset logic
    monkeypatch.setattr(
        TimestralLoRA, "_load", lambda self: setattr(self, "_pipe", pipe)
    )
    monkeypatch.setattr(tsfm_lora, "_forecast_grad", fake_forecast_grad)
    tsfm_lora._LORA_INIT.clear()
    return pipe


def tiny(**kw) -> TimestralLoRA:
    kw.setdefault("context_hours", 24 * 10)
    kw.setdefault("n_steps", 5)
    kw.setdefault("batch", 2)
    kw.setdefault("train_context_hours", 32)
    kw.setdefault("train_horizon", 4)
    kw.setdefault("device", "cpu")
    return TimestralLoRA(**kw)


def test_inject_lora_freezes_base() -> None:
    m = FakeModel()
    base_before = m.head.weight.detach().clone()
    assert inject_lora(m, r=2, alpha=4.0) == 1
    assert isinstance(m.head, LoRALinear)
    assert not m.head.base.weight.requires_grad
    assert m.head.lora_A.requires_grad and m.head.lora_B.requires_grad
    assert torch.equal(m.head.weight, base_before)  # .weight property passthrough
    assert m.head(torch.randn(3, 4)).shape == (3, 3)


def test_fit_trains_adapters_and_predicts(patched: FakePipe) -> None:
    X, y = make_xy()
    # disjoint train/test: predicting inside the fit context is leakage and
    # the contiguity assert (gap <= 0) forbids it
    m = tiny().fit(y.iloc[:-24], X.iloc[:-24])
    head = patched.model.head
    assert isinstance(head, LoRALinear)
    assert not head.base.weight.requires_grad
    assert head.lora_B.detach().abs().sum() > 0  # training moved the adapters
    test_idx = y.index[-24:]
    pred = m.predict(test_idx, X.loc[test_idx])
    assert len(pred) == 24
    q = m.predict_quantiles(test_idx, X.loc[test_idx])
    assert q.shape == (24, 19)


def test_adapters_reset_each_fold(patched: FakePipe) -> None:
    X, y = make_xy()
    m1 = tiny().fit(y, X)
    head = patched.model.head
    assert isinstance(head, LoRALinear)
    s1 = lora_state_dict(patched.model)
    base_w = head.base.weight.detach().clone()
    # simulate a previous fold's adapters: perturb, then a new instance (new fold)
    with torch.no_grad():
        head.lora_B.add_(1.0)
    m2 = tiny().fit(y, X)  # same process, same cached pipe -> reset from init
    s2 = lora_state_dict(patched.model)
    assert set(s1) == set(s2)
    for k in s1:
        assert torch.equal(s1[k], s2[k]), k  # deterministic retrain from the init
    assert torch.equal(head.base.weight, base_w)  # base never trains
    assert m2 is not m1


def _fresh_injected_pipe(r: int = 2) -> FakePipe:
    torch.manual_seed(0)
    pipe = FakePipe()
    inject_lora(pipe.model, r, 4.0)
    return pipe


def test_finetune_lora_val_tail_and_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tsfm_lora, "_forecast_grad", fake_forecast_grad)
    X, y = make_xy()
    h1 = finetune_lora(
        _fresh_injected_pipe(),
        y,
        X,
        lr=1e-3,
        n_steps=6,
        batch=2,
        train_context_hours=32,
        horizon=4,
        seed=0,
        val_tail_hours=48,
        ckpt_every=2,
    )
    assert len(h1["losses"]) == 6
    assert len(h1["val"]) >= 2  # ckpt_every=2 over 6 steps + final step
    assert 0 <= h1["best_step"] < 6

    h2 = finetune_lora(
        _fresh_injected_pipe(),
        y,
        X,
        lr=1e-3,
        n_steps=6,
        batch=2,
        train_context_hours=32,
        horizon=4,
        seed=0,
        val_tail_hours=48,
        ckpt_every=2,
    )
    assert h1["losses"] == h2["losses"]  # same seed -> same run


def test_finetune_lora_val_oom_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A val eval that OOMs (full MPS pool after hours of training) must not
    kill the run: the ckpt is skipped, training completes, no best restore."""

    def oom_on_big_batch(pipe, context, prediction_length, known_covariates=None, **kw):
        if np.asarray(context).shape[0] > 4:  # train batch is 2, val chunks are 8
            raise torch.OutOfMemoryError("mps pool full")
        return fake_forecast_grad(
            pipe, context, prediction_length, known_covariates, **kw
        )

    monkeypatch.setattr(tsfm_lora, "_forecast_grad", oom_on_big_batch)
    X, y = make_xy()
    h = finetune_lora(
        _fresh_injected_pipe(),
        y,
        X,
        lr=1e-3,
        n_steps=4,
        batch=2,
        train_context_hours=32,
        horizon=4,
        seed=0,
        val_tail_hours=48,
        ckpt_every=2,
    )
    assert len(h["losses"]) == 4  # training completed
    assert h["val"] == []  # every val eval OOMed -> skipped
    assert h["best_step"] == -1  # nothing to restore


def _write_adapter(tmp_path, r: int) -> tuple:
    """Save an adapter (rank r, lora_B=0.5) + its config; return (path, sha)."""
    import hashlib
    import json

    ref = _fresh_injected_pipe(r=r)
    ref_head = ref.model.head
    assert isinstance(ref_head, LoRALinear)
    with torch.no_grad():
        ref_head.lora_B.fill_(0.5)
    adapter_file = tmp_path / "adapter.safetensors"
    save_adapter(ref.model, adapter_file)
    sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    (tmp_path / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_repo": "mistralai/Timestral-209M",
                "sha256": sha,
                "hyperparams": {"lora_r": r, "lora_alpha": 2.0 * r},
            }
        )
    )
    return adapter_file, sha


def test_adapter_load_mode_skips_training(
    patched: FakePipe, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    adapter_file, _sha = _write_adapter(tmp_path, r=4)

    def _boom(*a, **k):
        raise RuntimeError("training must be skipped in adapter mode")

    monkeypatch.setattr(tsfm_lora, "finetune_lora", _boom)
    # default lora_r=8 in the constructor: the rank must come from the config
    m = TimestralLoRA(adapter_path=str(adapter_file), device="cpu", context_hours=48)
    X, y = make_xy()
    m.fit(y.iloc[:-8], X.iloc[:-8])  # must not call finetune_lora; disjoint test tail
    head = patched.model.head
    assert isinstance(head, LoRALinear)
    assert head.lora_A.shape[0] == 4  # injected with the adapter's own rank
    assert torch.allclose(head.lora_B, torch.full_like(head.lora_B, 0.5))
    # predict still works through the pipe with the loaded adapter
    pred = m.predict(y.index[-8:], X.iloc[-8:])
    assert len(pred) == 8


def test_adapter_sha256_mismatch_rejected(
    patched: FakePipe, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json

    adapter_file, _sha = _write_adapter(tmp_path, r=2)
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    cfg["sha256"] = "0" * 64
    (tmp_path / "adapter_config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(
        TimestralLoRA, "_load", lambda self: setattr(self, "_pipe", patched)
    )
    m = TimestralLoRA(adapter_path=str(adapter_file), device="cpu", context_hours=48)
    X, y = make_xy()
    with pytest.raises(ValueError, match="sha256 mismatch"):
        m.fit(y, X)


def test_adapter_pointer_kwargs(tmp_path) -> None:
    import json

    from hexaload.models.tsfm_lora import adapter_pointer_kwargs

    # no pointer committed yet -> {} (serving falls back to per-fit training)
    assert adapter_pointer_kwargs(tmp_path / "lora_adapter.json") == {}

    ptr = tmp_path / "lora_adapter.json"
    ptr.write_text(
        json.dumps(
            {
                "adapter_repo_id": "you/timestral-209m-lora-fr-load",
                "adapter_revision": "abc123",
                "base_repo": "mistralai/Timestral-209M",
                "base_revision": "def456",
                "sha256": "0" * 64,
            }
        )
    )
    # only the serving kwargs are forwarded (sha256/base_* stay in the file)
    assert adapter_pointer_kwargs(ptr) == {
        "adapter_repo_id": "you/timestral-209m-lora-fr-load",
        "adapter_revision": "abc123",
    }
    # and they plug straight into the constructor
    m = TimestralLoRA(device="cpu", **adapter_pointer_kwargs(ptr))
    assert m.adapter_repo_id == "you/timestral-209m-lora-fr-load"
    assert m.adapter_revision == "abc123"
