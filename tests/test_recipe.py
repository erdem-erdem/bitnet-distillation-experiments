"""The values the paper states are pinned: an edit of tau, lambda, gamma, alpha, batch or length must be a visible test change."""
from scripts.common.config import load


def test_paper_values_and_sources():
    r = load("recipe.yaml")["stage3_common"]
    for key, want in (("tau", 5.0), ("lam", 10.0), ("gamma", 100000.0), ("alpha", 1.0), ("global_batch", 32), ("max_len", 512)):
        assert r[key]["value"] == want, key
        assert str(r[key]["source"]).startswith("paper p.6"), key
    s2 = load("recipe.yaml")["stage2"]
    assert s2["seq_len"]["value"] == 512


def test_proposals_are_marked():
    r = load("recipe.yaml")
    for stage in ("stage3_common", "stage2"):
        for k, e in r[stage].items():
            src = str(e["source"])
            assert src.startswith(("paper", "proposal", "decided DM-13", "library", "D-05")), (stage, k, src)
