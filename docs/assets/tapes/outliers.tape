# Records `opnca outliers` on a small synthetic 6-subject cohort
# (docs/assets/data/cohort_sample.csv, one deliberately elevated point on
# cohort-03 at t=4), matching docs/guide/08_cli_reference.md's outliers recipes.
#
# Regenerate via scripts/tapes/regenerate.sh whenever outliers' CLI surface,
# output format, or this fixture changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/outliers.gif or golden/outliers.txt.

Output docs/assets/img/outliers.gif
Output docs/assets/tapes/golden/outliers.txt

Require opnca

Set Shell "bash"
Set FontSize 15
Set Width 1300
Set Height 1100
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca outliers --input docs/assets/data/cohort_sample.csv --metrics auclast,cmax --format table"
Enter
Sleep 5000ms
