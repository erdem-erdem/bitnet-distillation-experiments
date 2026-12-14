"""Export an arm's checkpoint as the packed K2 file (2 bits per ternary weight, scales, 16-bit remainder), about 0.4 GB at 0.6B.

    python -m scripts.exp.export --model q3-0p6b --arm b2 --stage final        -> results/export/<model>__<arm>__<stage>.safetensors

This is the only weight file on the pull-back allow-list (`pull_artifacts.sh --with-export`). Locally `scripts.pack.io.load_packed_export`
turns it back into `scale * {-1,0,+1}` tensors for the GGUF export and the k1-versus-k3 parity.
"""
from __future__ import annotations

import argparse

import torch

from scripts.common.paths import RESULTS
from scripts.exp import arms
from scripts.pack.packed_model import to_k2
from scripts.pack.size import save_packed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="q3-0p6b")
    ap.add_argument("--arm", default="b2")
    ap.add_argument("--stage", default="final")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = arms.load_arm(args.model, args.arm, args.stage, torch.float32).to(dev)
    k2 = to_k2(model)                                   # packed on the device the evaluation used
    for p in k2.parameters():
        p.data = p.data.to(torch.bfloat16)
    out = RESULTS / "export" / f"{args.model}__{args.arm}__{args.stage}.safetensors"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(out, save_packed(k2, out), "bytes")


if __name__ == "__main__":
    main()
