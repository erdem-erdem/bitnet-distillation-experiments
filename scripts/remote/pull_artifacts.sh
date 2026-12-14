#!/usr/bin/env bash
# Pack the results to bring back (allow-list, guide section 2): per-item vectors, run metadata, training logs, parity and pilot JSON, the lock
# file and, with --with-export, the packed ternary checkpoint of B2 (about 0.4 GB). Never raw harness logs, latent checkpoints or other weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="artifacts_$(date +%Y%m%d_%H%M).tar.gz"
list=$(mktemp)
find results -type f \( -name result.json -o -name items.npz -o -name train.jsonl -o -name ptq_report.json -o -name ".done" \) -print > "$list"
find results/pilot -type f -name '*.json' -print >> "$list" 2>/dev/null || true
[ -f results/ledger.jsonl ] && echo results/ledger.jsonl >> "$list"
[ -f env/remote.lock ] && echo env/remote.lock >> "$list"
[ -f env/check_env.txt ] && echo env/check_env.txt >> "$list"
[ -f data/manifest.json ] && echo data/manifest.json >> "$list"
[ -f data/stage2/stage2_manifest.json ] && echo data/stage2/stage2_manifest.json >> "$list"
if [ "${1:-}" = "--with-export" ]; then
  find results/export -type f -name '*.safetensors' -print >> "$list" 2>/dev/null || true
fi
tar -czf "$out" -T "$list"
echo "$out  $(du -h "$out" | cut -f1)"
sha256sum "$out"
