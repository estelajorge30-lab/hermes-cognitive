#!/bin/sh
# Chequeo de humo (F0.10): correr después de cada `hermes update`.
#   scripts/smoke.sh cognitivo-dev            # sin gastar llamadas al modelo
#   scripts/smoke.sh cognitivo-dev --with-turn  # además un turno real y una llamada por el selector
set -u
PROFILE="${1:?uso: scripts/smoke.sh <perfil> [--with-turn]}"
WITH_TURN="${2:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
fail=0
check() { if eval "$2" >/dev/null 2>&1; then echo "✓ $1"; else echo "✗ $1"; fail=1; fi; }

echo "Hermes $(hermes --version 2>/dev/null | head -1)"
check "pruebas del repo" "'$REPO/scripts/test.sh'"
check "plugin cognitive cargado" "hermes -p $PROFILE plugins list | grep -E 'cognitive +│ enabled'"
check "plugin cognitive-hooks cargado" "hermes -p $PROFILE plugins list | grep -E 'cognitive-hooks +│ enabled'"
check "memory.provider = cognitive" "hermes -p $PROFILE memory status | grep -E 'Provider: +cognitive'"
check "ctx.llm enlazado" "hermes -p $PROFILE cog status | grep 'ctx.llm enlazado: sí'"
check "ledger íntegro" "hermes -p $PROFILE cog ledger verify"

if [ "$WITH_TURN" = "--with-turn" ]; then
  before=$(hermes -p "$PROFILE" cog status | awk '/^  ledger/ && !d {print $2; d=1}')
  hermes -p "$PROFILE" -z "Chequeo de humo de la entidad cognitiva: responde solo 'ok'." >/dev/null 2>&1
  sleep 2
  after=$(hermes -p "$PROFILE" cog status | awk '/^  ledger/ && !d {print $2; d=1}')
  check "turno real capturado ($before → $after eventos)" "[ '$after' -gt '$before' ]"
  check "llamada por el selector (cognitive_processor)" "hermes -p $PROFILE cog llm-test"
  check "ledger íntegro tras el turno" "hermes -p $PROFILE cog ledger verify"
fi

[ "$fail" -eq 0 ] && echo "Todo bien" || echo "Hay fallas: revisa arriba"
exit "$fail"
