# Records `opnca sampling-design` proposing sample times from multiple prior PK
# scenarios (docs/assets/data/sampling_design_priors.csv: three plausible oral
# 1-compartment CL/V/ka combinations, e.g. scaled from preclinical/IVIVE
# estimates) with AUC, Cmax-proximity, and terminal-spread weights, matching
# docs/guide/17_optimal_sampling_design.md's recipes.
#
# Regenerate via scripts/tapes/regenerate.sh whenever sampling-design's CLI
# surface, output format, or this fixture changes. Verify via
# scripts/tapes/verify.sh. Do not hand-edit docs/assets/img/sampling_design.gif
# or golden/sampling_design.txt.

Output docs/assets/img/sampling_design.gif
Output docs/assets/tapes/golden/sampling_design.txt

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

Type "opnca sampling-design --priors-csv docs/assets/data/sampling_design_priors.csv --n-samples 8 --min-time 0 --max-time 24 --weight-auc 1.0 --weight-cmax 1.0 --weight-terminal 0.5 --format table"
Enter
Sleep 5000ms
