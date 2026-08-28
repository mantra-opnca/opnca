# Records `opnca morphometry` on the same small synthetic 6-subject cohort used
# by outliers.tape (docs/assets/data/cohort_sample.csv), with reduced
# --dense-points/--mcmc-draws so the recording stays fast, matching
# docs/guide/08_cli_reference.md's morphometry section.
#
# Regenerate via scripts/tapes/regenerate.sh whenever morphometry's CLI surface,
# output format, or this fixture changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/morphometry.gif or golden/morphometry.txt.

Output docs/assets/img/morphometry.gif
Output docs/assets/tapes/golden/morphometry.txt

Require opnca

Set Shell "bash"
Set FontSize 13
Set Width 1300
Set Height 900
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca morphometry --input docs/assets/data/cohort_sample.csv --dense-points 20 --mcmc-draws 5 --format table"
Enter
Sleep 5000ms
