#!/usr/bin/env bash
# The book's only entry point for verification. Non-zero on any failure.
#   bash scripts/verify.sh
# Runs: gate selftest, figures, number markers, number sources, gate, both builds.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="env -u PYTHONPATH ${PYTHON:-python3}"
FAIL=0
FAILED=""

run() {
  local name="$1"; shift
  echo
  echo "== ${name} =="
  if "$@"; then return 0; fi
  echo "[FAIL] ${name}"
  FAIL=1
  FAILED="${FAILED}${name}; "
}

# The selftest runs first: a checker that has quietly stopped being able to fail reports
# success for every step after it.
run "gate selftest"   $PY scripts/gate.py --selftest
run "wrap"           $PY scripts/check-wrap.py --check --quiet
run "figures"         $PY scripts/figures/build.py --check --quiet
run "number markers"  $PY scripts/expand-numbers.py --check --quiet
# Two steps arrive in their own commits (scripts/check-numbers.py at S8, src/*/SUMMARY.md at S7):
# before that they are skipped with a line rather than failing the row.
if [ -f scripts/check-numbers.py ]; then
  if [ -d ../TinyLLM ]; then
    run "number sources" $PY scripts/check-numbers.py --quiet
  else
    run "number sources" $PY scripts/check-numbers.py --quiet --allow-missing-sibling
  fi
else
  echo; echo "== number sources == skipped (scripts/check-numbers.py not in this row yet)"
fi
run "appendix d"       $PY scripts/gen_appendix_d.py --check
run "figure index"     $PY scripts/gen_figure_index.py --check
run "gate"            $PY scripts/gate.py --quiet

if [ -f src/en/SUMMARY.md ] && [ -f src/zh/SUMMARY.md ]; then
  run "build"           bash scripts/build.sh
  # Math is checked on the built pages: the markdown pass has already run there, so this is
  # where a subscript pair turned into <em> or a stray \_ becomes visible.
  run "math"            $PY scripts/check-math.py --quiet

  echo
  echo "== build assertions =="
  assert() {
    if eval "$1"; then echo "ok   $2"; else echo "[FAIL] $2"; FAIL=1; FAILED="${FAILED}$2; "; fi
  }
  # An empty SUMMARY has no index.html (mdBook writes one only once a chapter exists); toc.html
  # and the vendored assets are what the two builds produce at M0.
  assert "test -f book/en/toc.html && test -f book/zh/toc.html" "both editions built"
  assert "test -f book/index.html" "landing page written"
  assert "ls book/en/theme/lang-*.js >/dev/null 2>&1 && ls book/zh/theme/lang-*.js >/dev/null 2>&1" "language switcher asset in both editions"
  assert "ls book/en/mathjax/tex-svg-*.js >/dev/null 2>&1 && ls book/zh/mathjax/tex-svg-*.js >/dev/null 2>&1" "vendored MathJax in both editions"
else
  echo; echo "== build == skipped (src/*/SUMMARY.md not in this row yet)"
fi

echo
if [ "$FAIL" -eq 0 ]; then
  echo "VERIFY OK"
  exit 0
fi
echo "VERIFY FAILED: ${FAILED}"
exit 1
