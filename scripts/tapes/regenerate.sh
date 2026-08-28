#!/usr/bin/env bash
# Rebuilds the opnca release binary and re-runs every docs/assets/tapes/*.tape
# with `vhs`, refreshing both the visual GIF (docs/assets/img/) and the golden
# text transcript (docs/assets/tapes/golden/) each tape captures.
#
# This only regenerates — it does not judge whether the result is correct or
# commit anything. Run scripts/tapes/verify.sh (which calls this script) to get
# a pass/fail verdict against the committed golden transcripts, or inspect
# `git status --short` yourself after running this directly.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if ! command -v vhs >/dev/null 2>&1; then
  echo "error: vhs is not on PATH (see https://github.com/charmbracelet/vhs)" >&2
  exit 1
fi

echo "==> building opnca release binary"
cargo build --release -p opnca-cli

bin_dir="$(mktemp -d)"
trap 'rm -rf "$bin_dir"' EXIT
cp "$repo_root/target/release/opnca" "$bin_dir/opnca"
export PATH="$bin_dir:$PATH"

mkdir -p docs/assets/img docs/assets/tapes/golden

shopt -s nullglob
tapes=(docs/assets/tapes/*.tape)
shopt -u nullglob
if [ ${#tapes[@]} -eq 0 ]; then
  echo "error: no .tape files found under docs/assets/tapes/" >&2
  exit 1
fi

for tape in "${tapes[@]}"; do
  echo "==> vhs $tape"
  vhs "$tape"
done

echo "==> done. Changed files:"
git status --short docs/assets/img/ docs/assets/tapes/golden/ || true
