#!/bin/sh
# Benchmark longitudinal: genera la vida sintética, la ingiere en un ledger temporal y evalúa.
#   scripts/bench.sh                 # 10.000 episodios (§61)
#   scripts/bench.sh --episodes 500  # rápido
set -eu
REPO="$(cd "$(dirname "$0")/.." && pwd)"
HERMES_CHECKOUT="${HERMES_CHECKOUT:-$HOME/.hermes/hermes-agent}"
cd "$REPO/bench"
exec "$HERMES_CHECKOUT/scripts/run-in-hermes-env" python run.py "$@"
