# Remote Issue 1: `pytest` failure in `test_weight_identity_and_logit_parity_k1_k2` (CPU)

- **Step:** RUNBOOK 2 (`python -m pytest -q`)
- **Run key:** N/A (unit test suite on CPU)
- **GPU-hours used:** 0.0
- **Result:** 100 passed, 1 failed (`tests/test_bench.py::test_weight_identity_and_logit_parity_k1_k2`)

## Context
- `scripts/remote/setup_remote.sh` passed all hard checks (`env/check_env.txt`), including `K1 == K2 on the GPU (tiny model) True [ok]`.
- `tests/test_bench.py::test_weight_identity_and_logit_parity_k1_k2` runs `logit_parity(k1, k2, _prompts(), CPU)` on CPU (`torch.device("cpu")`).
- `weight_identity(k1, k2)["pass"]` passed, and `res["top1_agreement_all"] == 1.0` passed, but `res["mean_kl"]` was `5.3318216508557725e-09` (failed `< 1e-9`).
- No code or config was modified; stopped immediately per RUNBOOK 2 and REMOTE_AGENT_PROMPT section 3.

## Full failure output
```text
F....................................................................... [ 71%]
.............................                                            [100%]
=================================== FAILURES ===================================
_________________ test_weight_identity_and_logit_parity_k1_k2 __________________

    def test_weight_identity_and_logit_parity_k1_k2():
        k1, k2 = _pair()
        assert weight_identity(k1, k2)["pass"]
        res = logit_parity(k1, k2, _prompts(), CPU)
>       assert res["top1_agreement_all"] == 1.0 and res["mean_kl"] < 1e-9 and res["max_abs_logit_diff"] == 0.0
E       assert (1.0 == 1.0 and 5.3318216508557725e-09 < 1e-09)

tests/test_bench.py:31: AssertionError
=========================== short test summary info ============================
FAILED tests/test_bench.py::test_weight_identity_and_logit_parity_k1_k2 - ass...
```
