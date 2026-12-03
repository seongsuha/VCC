#!/usr/bin/env bash
# What one candidate changed, against the parent it was actually built on.
#
# A candidate is a whole file, not a patch, and it carries its parent's tools forward verbatim — so
# reading the file straight through means re-reading inherited code. The ledger records the parent,
# so the diff is against that rather than against the previous number.
#
#     scripts/candidate_diff.sh <run_id> [iteration]     e.g. <run_id> 3
set -euo pipefail
RUN="runs/$1"; W="$RUN/workspace/candidates"
show() {
  local n
  n=$(printf 'iter_%03d' "$1")
  local parent
  parent=$(python3 -c "
import json
for l in open('$RUN/ledger.jsonl'):
    r=json.loads(l)
    if r['candidate']=='$n': print(r.get('parent') or ''); break")
  echo "══ $n   parent: ${parent:-none}"
  [ -f "$W/$n/candidate.py" ] || { echo "   (no candidate)"; return; }
  sed -n '/^"""/,/^"""/p' "$W/$n/candidate.py" | head -30
  if [ -n "$parent" ] && [ -f "$W/$parent/candidate.py" ]; then
    echo; echo "── what it changed against $parent:"
    diff -u "$W/$parent/candidate.py" "$W/$n/candidate.py" | tail -n +3 || true
  fi
}
if [ $# -ge 2 ]; then show "$2"; else for i in 1 2 3 4 5; do show "$i"; echo; done; fi
