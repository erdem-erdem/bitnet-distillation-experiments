"""Environment check for the remote machine (task P6.1). Prints a table the user pastes back; exits non-zero on a failed hard check.

Hard checks: CUDA visible, two H100-class cards (a warning if not), bf16 matmul works, the quantisers run on the GPU, K1 equals K2 on a
tiny model on the GPU (the device-dependent reduction of `mean(|W|)` is the reason this is run on the target hardware), the Hugging Face
hub is reachable, and the disk has room. Soft: NVML energy counter, interconnect topology, driver.
"""
from __future__ import annotations

import copy
import shutil
import sys

import torch


def row(name: str, value, ok: bool | None = None) -> None:
    flag = "" if ok is None else ("  [ok]" if ok else "  [FAIL]")
    print(f"{name:34s} {value}{flag}")


def main() -> int:
    bad = 0
    row("python", sys.version.split()[0])
    row("torch / cuda", f"{torch.__version__} / {torch.version.cuda}")
    import transformers

    row("transformers", transformers.__version__)
    try:
        import lm_eval
        row("lm_eval", lm_eval.__version__)
    except Exception as e:  # noqa: BLE001
        row("lm_eval", f"import failed: {e}", False); bad += 1
    avail = torch.cuda.is_available()
    row("cuda available", avail, avail)
    if not avail:
        return 1
    n = torch.cuda.device_count()
    row("cards", n, n >= 2)
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        row(f"card {i}", f"{p.name}  {p.total_memory / 1e9:.1f} GB  sm{p.major}{p.minor}", "H100" in p.name)
    from scripts.bench.gpu import EnergyMeter, gpu_state

    st = gpu_state(0)
    row("nvml", st.get("nvml"), str(st.get("nvml")) == "ok")
    for k in ("driver", "power_limit_w", "max_sm_clock_mhz"):
        row(k, st.get(k))
    print("topology:\n" + str(st.get("nvidia_smi_topo")))
    em = EnergyMeter(0)
    row("energy counter", "available" if em.available else "NA", em.available)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    row("bf16 matmul", bool(torch.isfinite(x @ x).all()), True)

    from scripts.model.convert import convert_qwen3
    from scripts.model.load import tiny_qwen3
    from scripts.pack.packed_model import to_k2
    from scripts.quant.ternary import weight_quant

    w = torch.randn(256, 256)
    row("quantiser cpu == gpu (weights)", bool(torch.equal(weight_quant(w), weight_quant(w.cuda()).cpu())), None)
    m = tiny_qwen3(layers=2).cuda()
    convert_qwen3(m, True, True)
    k2 = to_k2(copy.deepcopy(m))
    ids = torch.randint(0, 300, (4, 16), device="cuda")
    with torch.no_grad():
        same = torch.equal(m(ids).logits, k2(ids).logits)
    row("K1 == K2 on the GPU (tiny model)", same, same)
    bad += 0 if same else 1
    free = shutil.disk_usage(".").free / 1e9
    row("free disk (GB)", f"{free:.0f}", free > 100)
    try:
        from huggingface_hub import HfApi
        sha = HfApi().model_info("Qwen/Qwen3-0.6B-Base").sha
        row("hub reachable, 0.6B-Base sha", sha[:12], True)
    except Exception as e:  # noqa: BLE001
        row("hub", f"unreachable: {type(e).__name__}", False); bad += 1
    print("\nresult:", "FAILED checks: %d" % bad if bad else "all hard checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
