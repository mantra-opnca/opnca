# Records `opnca fim` on the 6-subject cohort fixture (docs/assets/data/cohort_sample.csv),
# executing whole-cohort base model identification, candidate support analysis,
# Cochran's Q / I^2 IIV screening, and exporting NONMEM/Monolix/Pumas/nlmixr2 syntax blocks.
#
# Regenerate via scripts/tapes/regenerate.sh whenever fim's CLI surface or output format
# changes. Verify via scripts/tapes/verify.sh. Do not hand-edit docs/assets/img/fim.gif
# or golden/fim.txt.

Output docs/assets/img/fim.gif
Output docs/assets/tapes/golden/fim.txt

Require opnca

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 950
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca fim --input docs/assets/data/cohort_sample.csv --mode cohort --export-ie --format table"
Enter
Sleep 18000ms
