"""Build and load the arms (SPEC section 3). One place knows what each arm's architecture is and where its checkpoint lives.

Architecture per arm: p, psft = plain Qwen3; b1 = ternary, no SubLN; b2 = ternary + SubLN; e = SubLN only (no quantisation);
ptq0/ptq1 = ternary (BitLinear, mult for ptq1), no SubLN, weights from P or P-SFT.
Checkpoints hold the latent fp32 state (`ckpt.pt` of the training run) so evaluation (K1) quantises exactly as training did.
"""
from __future__ import annotations

from pathlib import Path

import torch

from scripts.common.config import load
from scripts.common.paths import RUNS
from scripts.model.convert import convert_qwen3
from scripts.model.load import load_qwen3

ARCH = {  # arm -> (ternary, subln)
    "p": (False, False), "psft": (False, False), "b1": (True, False), "b2": (True, True), "e": (False, True),
    "ptq0-p": (True, False), "ptq1-p": (True, False), "ptq0-psft": (True, False), "ptq1-psft": (True, False),
}


def train_dir(model_key: str, arm: str, stage: str, tag: str = "") -> Path:
    """Training folder; `tag` separates runs of the same arm with a different budget (Q7: `tok300m`), so they never share a checkpoint."""
    return RUNS / f"{model_key}__{arm}__{stage}__train" if not tag else RUNS / f"{model_key}__{arm}__{stage}__train__{tag}"


def require_done(d: Path) -> Path:
    """A checkpoint is consumed only from a finished run: `ckpt.pt` exists from the first periodic save on, `.done` only at the end."""
    if not (d / ".done").exists():
        raise FileNotFoundError(f"{d}: the run is not finished (no .done); refusing to use a partial checkpoint")
    return d


def build(model_key: str, arm: str, dtype: torch.dtype = torch.float32):
    """The architecture of `arm` initialised from the pinned parent weights (no training state)."""
    m = load("models.yaml")[model_key]
    model = load_qwen3(m["repo"], m["revision"], dtype)
    ternary, subln = ARCH[arm]
    if ternary or subln:
        convert_qwen3(model, ternary, subln)
    return model


def load_arm(model_key: str, arm: str, stage: str, dtype: torch.dtype = torch.float32, tag: str = ""):
    """Model of an arm at a stage, with the weights of its checkpoint where it has one."""
    model = build(model_key, arm, dtype)
    if arm == "p":
        return model
    ck = require_done(train_dir(model_key, arm, stage, tag)) / "ckpt.pt"
    if not ck.exists():
        raise FileNotFoundError(f"{ck}: train or build this arm first")
    state = torch.load(ck, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(state)
    return model.to(dtype)


def save_state(model: torch.nn.Module, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "step": 0, "extra": extra or {}}, path)
