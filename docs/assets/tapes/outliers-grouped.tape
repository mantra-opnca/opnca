# Records `opnca outliers --group-col DOSE` on the 12-profile grouped sample
# (docs/assets/data/grouped_sample.csv: DOSE 10, 20 and 40 mg with 6, 3 and 3 profiles),
# matching docs/guide/11_outlier_detection_and_sensitivity.md's "Comparing within groups".
# Kinetic curvature is switched off (--max-curvature 0) because its raw-scale threshold
# flags every high-dose profile at the absorption phase, which is unrelated to grouping.
#
# Regenerate via scripts/tapes/regenerate.sh whenever outliers' CLI surface,
# output format, or this fixture changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/outliers-grouped.gif or golden/outliers-grouped.txt.

Output docs/assets/img/outliers-grouped.gif
Output docs/assets/tapes/golden/outliers-grouped.txt

Require opnca

Set Shell "bash"
Set FontSize 15
Set Width 1300
Set Height 1500
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca outliers --input docs/assets/data/grouped_sample.csv --group-col DOSE --metrics auclast,cmax --max-curvature 0 --bias-sensitivity false --format table"
Enter
Sleep 6000ms
