#!/bin/sh
# Instala la entidad cognitiva en un perfil de Hermes (symlinks: el repo sigue siendo la fuente).
#   scripts/install.sh cognitivo-dev
set -eu

PROFILE="${1:?uso: scripts/install.sh <perfil>}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$PROFILE" = "default" ]; then
  HOME_DIR="$HOME/.hermes"
else
  HOME_DIR="$HOME/.hermes/profiles/$PROFILE"
fi
[ -d "$HOME_DIR" ] || { echo "No existe el perfil $PROFILE ($HOME_DIR)"; exit 1; }

mkdir -p "$HOME_DIR/plugins"
for name in cognitive cognitive-hooks; do
  target="$HOME_DIR/plugins/$name"
  if [ -e "$target" ] && [ ! -L "$target" ]; then
    echo "Ya existe $target y no es un symlink; no lo toco"; exit 1
  fi
  ln -sfn "$REPO/plugins/$name" "$target"
  echo "✓ $target → $REPO/plugins/$name"
done

hermes -p "$PROFILE" plugins enable cognitive-hooks
hermes -p "$PROFILE" config set memory.provider cognitive
echo "✓ Perfil $PROFILE: memory.provider=cognitive, plugin cognitive-hooks activado"
