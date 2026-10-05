#!/bin/sh
# Corre las pruebas con el Python de Hermes (necesitan importar agent.*). HERMES_HOME siempre temporal.
set -eu
REPO="$(cd "$(dirname "$0")/.." && pwd)"
HERMES_CHECKOUT="${HERMES_CHECKOUT:-$HOME/.hermes/hermes-agent}"
cd "$REPO/tests"
exec "$HERMES_CHECKOUT/scripts/run-in-hermes-env" python -m unittest discover -s . -t . "$@"
