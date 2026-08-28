# Records `opnca bioequivalence` on a small synthetic 2x2 crossover fixture
# (docs/assets/data/be_2x2_sample.csv: 6 subjects, treatments R/T, sequences
# RT/TR), matching docs/guide/08_cli_reference.md's bioequivalence recipes.
#
# Regenerate via scripts/tapes/regenerate.sh whenever bioequivalence's CLI
# surface, output format, or this fixture changes. Verify via
# scripts/tapes/verify.sh. Do not hand-edit docs/assets/img/bioequivalence.gif
# or golden/bioequivalence.txt.

Output docs/assets/img/bioequivalence.gif
Output docs/assets/tapes/golden/bioequivalence.txt

Require opnca

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 700
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca bioequivalence --input docs/assets/data/be_2x2_sample.csv --design two-by-two --metrics auclast,cmax --format table"
Enter
Sleep 5000ms
