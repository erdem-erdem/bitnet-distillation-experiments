"""Run keys (SPEC section 6) and the validity matrix (configs/validity.yaml).

A key is `{model}__{arm}__{stage}__{path}__{eval}__{seed}` plus optional `__name=value` fields of the row type.
Anything outside the matrix is rejected, so a typo cannot create a result that looks like another arm.
"""
from __future__ import annotations

from pathlib import Path

import yaml

MODELS = ("q3-0p6b", "q3-1p7b")
ARMS = ("p", "psft", "b1", "b2", "e", "ptq0-p", "ptq0-psft", "ptq1-p", "ptq1-psft")
STAGES = ("base", "s2", "final", "ptq")
PATHS = ("k0", "k1", "k2", "k3")
GENERAL = ("wt2", "c4", "hellaswag", "arc-e", "piqa", "winogrande", "lambada", "mmlu")
MNLI = ("mnli-m", "mnli-mm")
EFFICIENCY = ("mem", "ttft", "decode", "prefill", "energy", "loadtime")
STATIC = ("size", "sparsity", "ops", "kvbytes", "layererr", "decon", "noise", "parity")
EVALS = GENERAL + MNLI + EFFICIENCY + STATIC
SEEDS = ("s0",)
EXTRAS_BY_CLASS = {
    "accuracy": (),
    "static": (),
    "layererr": ("layer",),
    "stage2budget": ("tok",),
    "efficiency": ("bs", "ctx", "rep", "dev"),
    "noise": ("rep",),
    "parity": ("pair",),
}
_ORDER = ("model", "arm", "stage", "path", "eval", "seed")

_VALIDITY = Path(__file__).resolve().parents[2] / "configs" / "validity.yaml"


class KeyError_(ValueError):
    """Invalid run key."""


def _load_validity(path: Path = _VALIDITY) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def eval_class(ev: str) -> str:
    if ev in GENERAL or ev in MNLI:
        return "accuracy"
    if ev in EFFICIENCY:
        return "efficiency"
    if ev == "layererr":
        return "layererr"
    if ev == "noise":
        return "noise"
    if ev == "parity":
        return "parity"
    return "static"


def validate(fields: dict, extras: dict[str, str] | None = None, validity: dict | None = None) -> None:
    extras = extras or {}
    for name, allowed in (("model", MODELS), ("arm", ARMS), ("stage", STAGES), ("path", PATHS),
                          ("eval", EVALS), ("seed", SEEDS)):
        if fields.get(name) not in allowed:
            raise KeyError_(f"invalid {name}: {fields.get(name)!r}")
    v = validity or _load_validity()
    arm, stage, path, ev, model = (fields[k] for k in ("arm", "stage", "path", "eval", "model"))
    rule = v["arms"][arm]
    if stage not in rule["stages"]:
        raise KeyError_(f"arm {arm} has no stage {stage}")
    cls = eval_class(ev)
    allowed_evals = rule["evals"].get(stage, [])
    if ev not in allowed_evals and ev not in rule.get("static", []):
        raise KeyError_(f"eval {ev} not allowed for {arm}/{stage}")
    allowed_paths = rule["paths"][cls if cls in ("accuracy", "efficiency") else "static"]
    if path not in allowed_paths:
        raise KeyError_(f"path {path} not allowed for {arm}/{ev}")
    if model == "q3-1p7b" and arm in v["not_at_1p7b"]:
        raise KeyError_(f"{arm} is not run at q3-1p7b (budget rule)")
    allowed_extras = set(EXTRAS_BY_CLASS[cls])
    if arm == "b2" and cls == "accuracy":
        allowed_extras |= set(EXTRAS_BY_CLASS["stage2budget"])  # Q7: Stage-2 token count variants
    bad = set(extras) - allowed_extras
    if bad:
        raise KeyError_(f"fields not allowed for this row type: {sorted(bad)}")
    missing = {"efficiency": {"bs", "ctx", "rep", "dev"}, "noise": {"rep"}, "parity": {"pair"},
               "layererr": {"layer"}}.get(cls, set()) - set(extras)
    if missing:
        raise KeyError_(f"missing fields: {sorted(missing)}")
    for k, val in extras.items():
        if not val or "__" in val or "=" in val:
            raise KeyError_(f"bad value for {k}: {val!r}")


def run_key(model: str, arm: str, stage: str, path: str, eval: str, seed: str = "s0",
            validity: dict | None = None, **extras) -> str:
    fields = dict(model=model, arm=arm, stage=stage, path=path, eval=eval, seed=seed)
    extras = {k: str(v) for k, v in extras.items()}
    validate(fields, extras, validity)
    base = "__".join(fields[k] for k in _ORDER)
    return base + "".join(f"__{k}={extras[k]}" for k in sorted(extras))


def parse_run_key(key: str, validity: dict | None = None) -> dict:
    parts = key.split("__")
    if len(parts) < 6:
        raise KeyError_(f"too few fields: {key!r}")
    fields = dict(zip(_ORDER, parts[:6]))
    extras = {}
    for p in parts[6:]:
        if "=" not in p:
            raise KeyError_(f"bad extra field {p!r}")
        k, val = p.split("=", 1)
        if k in extras:
            raise KeyError_(f"duplicate field {k}")
        extras[k] = val
    validate(fields, extras, validity)
    return {**fields, **{"extras": extras}}
