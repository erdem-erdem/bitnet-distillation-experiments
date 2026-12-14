"""Stage 2 on one process versus two (gloo, CPU): same global batch, same data order, so the final weights agree within float tolerance
(SPEC D-14, SCENARIOS Q0 '1 card versus 2 cards'). The NCCL run on two H100 cards is the remote task P3.14."""
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from scripts.model.convert import convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.train import data as D
from scripts.train.loop import DistInfo
from scripts.train.stage2 import run_stage2

CFG = dict(seed=0, global_batch=8, micro_batch=2, steps=6, lr=3e-3, weight_decay=0.0, warmup_steps=1, min_ratio=0.0,
           schedule="linear", grad_clip=1.0, ckpt_every=0, log_every=3)


def _model(quant: bool):
    m = tiny_qwen3(layers=2)
    if quant:
        convert_qwen3(m, True, True)
    return m


def _worker(rank, world, init_file, tok_path, out_dir, quant):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    info = DistInfo(rank=rank, world=world, local_rank=rank, device=torch.device("cpu"))
    toks = D.TokenFile(tok_path, 16)
    m = _model(quant)
    run_stage2(m, toks, CFG, out_dir / f"q{int(quant)}_w{world}_r{rank}", info, precision="fp32")
    if rank == 0:
        torch.save(m.state_dict(), out_dir / f"final_q{int(quant)}_w{world}.pt")
    torch.distributed.destroy_process_group()


def _run(tmp_path, quant):
    arr = (np.arange(8000) % 200 + 1).astype(np.uint32)
    tok_path = tmp_path / "t.bin"
    if not tok_path.exists():
        D.write_token_file(tok_path, [arr])
    for world in (1, 2):
        init = tmp_path / f"init_q{int(quant)}_{world}"
        mp.spawn(_worker, args=(world, str(init).replace("\\", "/"), tok_path, tmp_path, quant), nprocs=world, join=True)
    a = torch.load(tmp_path / f"final_q{int(quant)}_w1.pt", weights_only=False)
    b = torch.load(tmp_path / f"final_q{int(quant)}_w2.pt", weights_only=False)
    worst = max(float((a[k] - b[k]).abs().max()) for k in a if torch.is_tensor(a[k]) and a[k].is_floating_point())
    import json
    loss = lambda w: json.loads(open(tmp_path / f"q{int(quant)}_w{w}_r0" / "train.jsonl").readlines()[-1])["loss"]
    return worst, loss(1), loss(2)


def test_plain_model_one_versus_two_processes_agree_tightly(tmp_path):
    worst, l1, l2 = _run(tmp_path, quant=False)
    assert worst < 1e-5, worst                       # data order, slicing and gradient averaging are right
    assert abs(l1 - l2) < 1e-4


def test_ternary_model_one_versus_two_processes_agree_in_loss(tmp_path):
    """With quantisation, last-bit differences in a reduction can flip an integer rounding, so weights drift apart by more than float noise;
    the training loss is what has to agree (within 2% relative here, SCENARIOS Q0)."""
    worst, l1, l2 = _run(tmp_path, quant=True)
    assert abs(l1 - l2) / l1 < 0.02, (l1, l2)
