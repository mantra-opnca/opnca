# Records `opnca calculate` on the 5-minute-quickstart theophylline sample
# (docs/assets/data/theoph_sample.csv, from docs/guide/01_getting_started.md).
#
# Regenerate via scripts/tapes/regenerate.sh whenever calculate's CLI surface,
# output schema, or this fixture changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/calculate.gif or golden/calculate.txt.

Output docs/assets/img/calculate.gif
Output docs/assets/tapes/golden/calculate.txt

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

Type "opnca calculate --input docs/assets/data/theoph_sample.csv --metrics cmax,tmax,auclast,lambda_z,half_life,aucinf_obs,cl_f --integration linear-up-log-down --output /tmp/opnca_tape_results.csv --format csv"
Enter
Sleep 800ms

Type "cat /tmp/opnca_tape_results.csv"
Enter
Sleep 4000ms
