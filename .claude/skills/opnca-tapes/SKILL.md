---
name: opnca-tapes
description: Verify (and, if needed, regenerate) the VHS-recorded CLI demo tapes in docs/assets/tapes/ after a change to opnca-cli, opnca-io's output/gather layer, or the user guide, so the guide's GIFs and CLI reference stay evergreen.
---

# Verify and regenerate opnca's CLI tapes

Every file in `docs/assets/tapes/*.tape` records a real `opnca` CLI session and
produces two outputs: a visual GIF in `docs/assets/img/` (embedded in
`docs/guide/*.md`) and a golden text transcript in
`docs/assets/tapes/golden/*.txt` (a committed baseline of real CLI output).
Unlike a purely visual demo, the golden transcripts are checked — this is what
caught three real staleness bugs in `docs/guide/08_cli_reference.md` when this
system was built (a documented `--quick` benchmark flag that didn't exist,
three wrong `morphometry` defaults, and a `bundle` example using flags that
don't exist on that subcommand).

Run this whenever a change touches anything a tape's terminal output would
show: `crates/opnca-cli/src/**` (flags, defaults, help text), `crates/opnca-io/
src/output.rs` or `src/gather*.rs` (result schema/columns), or hand-written
example output in `docs/guide/*.md`.

## Steps

1. **Confirm `vhs` is installed** (`vhs --version`). If missing, stop and tell
   the user to install it (e.g. `brew install vhs`) — don't try to install it
   yourself.

2. **Run `scripts/tapes/verify.sh`** from the repo root. It builds the release
   `opnca` binary, re-runs every tape, and diffs each golden transcript against
   its last-committed version (`git diff HEAD`) — except `benchmark.txt`, which
   is checked structurally since wall-clock timing is never reproducible byte-
   for-byte. A golden file with no committed baseline yet is reported `NEW`,
   not a failure.
   ```bash
   ./scripts/tapes/verify.sh
   ```

3. **Read the result:**
   - All `PASS`/`PASS (structural)`/`NEW`, exit 0 → nothing to do. CLI output
     still matches what the guide shows.
   - Any `FAIL` → real drift. Inspect it with
     `git diff HEAD -- docs/assets/tapes/golden/<name>.txt` before deciding
     what to do:
     - If the new output is *correct* (an intentional CLI/output change),
       leave the regenerated golden/GIF as-is — `verify.sh` already refreshed
       them — and update any hand-written example output in the corresponding
       `docs/guide/*.md` chapter to match, the same way this system's
       fixes did.
     - If the new output is *wrong* (a real bug), fix the underlying code
       instead, then re-run `verify.sh`.

4. **GIFs will show as changed in `git status` on every regeneration** even
   when nothing meaningful changed (timing/encoding jitter) — that's expected
   and not a failure signal by itself; only a `FAIL` on a golden `.txt` means
   real output drift.

5. **Never commit automatically.** Leave the refreshed files (and any doc
   fixes) staged/modified in the working tree for the user or calling agent to
   review and commit.

## Adding a new tape

Follow the shape of an existing tape in `docs/assets/tapes/` (e.g.
`calculate.tape`): a header comment stating what it records and pointing back
here, two `Output` lines (`docs/assets/img/<name>.gif` and
`docs/assets/tapes/golden/<name>.txt`), `Require opnca`, the shared `Set`
styling block, a `Hide`/`Show` pair that resets the prompt, then the real
command(s). Reuse a fixture from `docs/assets/data/` if an existing one fits;
otherwise add a new small, deterministic one there (no `--bootstrap`/RNG-driven
flags without a fixed seed, or the golden transcript won't be reproducible).
Add the tape's GIF to the relevant `docs/guide/*.md` section with the
`<details><summary>🎬 Watch a live run</summary>` pattern used elsewhere in the
guide, then run `scripts/tapes/regenerate.sh` once to produce its first
golden/GIF pair.
