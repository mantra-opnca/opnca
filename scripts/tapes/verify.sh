#!/usr/bin/env bash
# Verifies that every docs/assets/tapes/*.tape still produces the CLI output its
# last-committed golden transcript (docs/assets/tapes/golden/*.txt, compared
# against HEAD) claims it does. This is what actually catches CLI-output drift
# (flags removed, defaults changed, output schema changed) — not just "a GIF
# looks different."
#
# A golden file with no committed version yet (nothing at HEAD) is reported as
# NEW, not a failure — there's no baseline to drift from. Exits non-zero if any
# *previously committed* golden transcript would change, except benchmark.txt
# (wall-clock timing numbers are inherently non-deterministic; that tape is
# checked structurally instead of byte-for-byte).
#
# On failure, the working tree is left with the freshly regenerated content —
# that's the diff to review (`git diff -- docs/assets/tapes/golden/<name>.txt`).
# `git checkout HEAD -- <path>` discards it if the drift wasn't intentional;
# stage and commit it if it was (e.g. an intentional CLI/output change).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

"$repo_root/scripts/tapes/regenerate.sh"

status=0
for golden in docs/assets/tapes/golden/*.txt; do
  name="$(basename "$golden" .txt)"

  if [ "$name" = "benchmark" ]; then
    if grep -q "reference:refit" "$golden" && grep -q "reference:rolling" "$golden" && grep -q "^terminal" "$golden"; then
      echo "PASS (structural) $name"
    else
      echo "FAIL (structural) $name — expected condition rows not found"
      status=1
    fi
    continue
  fi

  if ! git cat-file -e "HEAD:$golden" 2>/dev/null; then
    echo "NEW  $name — no committed baseline yet"
    continue
  fi

  if git diff --quiet HEAD -- "$golden"; then
    echo "PASS $name"
  else
    echo "FAIL $name — golden transcript changed, see: git diff HEAD -- $golden"
    status=1
  fi
done

if [ $status -eq 0 ]; then
  echo "==> all tapes with a committed baseline verified clean"
else
  echo "==> drift detected — see FAIL lines above" >&2
fi
exit $status
