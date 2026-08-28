# Records `opnca bundle` generating the reproducibility manifest for the whole
# workspace, matching docs/guide/08_cli_reference.md's bundle example.
#
# Regenerate via scripts/tapes/regenerate.sh whenever the manifest's fixture
# count, canonical plan count, or pinned-report status changes. Verify via
# scripts/tapes/verify.sh. Do not hand-edit docs/assets/img/bundle.gif or
# golden/bundle.txt.

Output docs/assets/img/bundle.gif
Output docs/assets/tapes/golden/bundle.txt

Require opnca

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 400
Set Theme "Dracula"
Set Padding 20
Set TypingSpeed 30ms

Hide
Type "export PS1='$ '; clear"
Enter
Show

Type "opnca bundle --output /tmp/opnca_tape_bundle_manifest.json"
Enter
Sleep 4000ms
