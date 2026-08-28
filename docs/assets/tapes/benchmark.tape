# Records a small, fast `opnca benchmark` sweep across the three fairness-matched
# conditions (reference:refit / reference:rolling / tensor), matching
# docs/guide/08_cli_reference.md's benchmark example. Kept small (N<=16, T=12,
# 3 iterations) so the recording stays fast — this is a CLI smoke-check, not the
# rigorous Criterion measurements in benches/README.md.
#
# NOTE: wall-clock timing numbers are inherently non-deterministic across
# machines/runs. scripts/tapes/verify.sh checks this tape's golden transcript
# structurally (condition names/columns present), not byte-for-byte, unlike
# every other tape here.
#
# Regenerate via scripts/tapes/regenerate.sh whenever benchmark's CLI surface or
# output format changes. Do not hand-edit docs/assets/img/benchmark.gif or
# golden/benchmark.txt.

Output docs/assets/img/benchmark.gif
Output docs/assets/tapes/golden/benchmark.txt

Require opnca

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 500
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca benchmark --engines tensor,reference --profiles 16 --samples 12 --iterations 3"
Enter
Sleep 4500ms
