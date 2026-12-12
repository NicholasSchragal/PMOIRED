#!/bin/sh
# Run every equivalence case with the switch off and on, then compare.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
S=test-scripts/equiv_suite.py
for case in $($PY $S list); do
  env -u PMOIRED_SPEEDUP $PY $S run off "$case" 2>&1 | grep "^\[off"
  PMOIRED_SPEEDUP=1 $PY $S run on "$case" 2>&1 | grep "^\[on"
  $PY $S compare "$case" 2>&1 | grep -v "acknowledge\|github.com\|^---"
done
echo SUITE_DONE
