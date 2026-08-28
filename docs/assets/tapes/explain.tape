# Records `opnca explain` on the 5-minute-quickstart theophylline sample
# (docs/assets/data/theoph_sample.csv, profile 1), matching the worked example in
# docs/guide/01_getting_started.md and docs/guide/04_terminal_slope.md.
#
# Regenerate via scripts/tapes/regenerate.sh whenever terminal-slope candidate
# output changes or this fixture changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/explain.gif or golden/explain.txt.

Output docs/assets/img/explain.gif
Output docs/assets/tapes/golden/explain.txt

Require opnca

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 600
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca explain --input docs/assets/data/theoph_sample.csv --profile 1 --metric lambda_z --show candidate-table,selection-rules,quality-flags"
Enter
Sleep 4500ms
