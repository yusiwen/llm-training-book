#!/usr/bin/env bash
# mdbook, or mdbook out of the flake's devShell when it is not on PATH.
# Every other script calls this so a laptop and CI take the same path.
set -euo pipefail

if command -v mdbook >/dev/null 2>&1; then
  exec mdbook "$@"
fi

# A flake in a git checkout that has no commits yet is refused ("path is not tracked by
# Git"), and the book repository deliberately holds zero commits until the staged history
# is replayed — so evaluate the flake through its path: flakeref, which does not care about
# the git index.
FLAKE="."
if [ -f flake.nix ]; then
  FLAKE="path:$PWD"
fi

for candidate in /nix/var/nix/profiles/default/bin/nix "$HOME/.nix-profile/bin/nix"; do
  if [ -x "$candidate" ]; then
    exec "$candidate" --extra-experimental-features 'nix-command flakes' develop "$FLAKE" --command mdbook "$@"
  fi
done

if command -v nix >/dev/null 2>&1; then
  exec nix --extra-experimental-features 'nix-command flakes' develop "$FLAKE" --command mdbook "$@"
fi

cat >&2 <<'MSG'
md.sh: neither mdbook nor nix is available.

  Install mdBook 0.5 or newer, or install Nix so `nix develop` can supply it:

    nix develop --command bash scripts/build.sh

MSG
exit 127
