# Records `opnca validate` running the built-in analytical/differential fixture
# battery (no --fixtures given: internal analytical + tensor-vs-reference checks
# only), matching docs/guide/08_cli_reference.md's "opnca validate" example.
#
# Regenerate via scripts/tapes/regenerate.sh whenever the internal fixture set
# or validate's output format changes. Verify via scripts/tapes/verify.sh.
# Do not hand-edit docs/assets/img/validate.gif or golden/validate.txt.

Output docs/assets/img/validate.gif
Output docs/assets/tapes/golden/validate.txt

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

Type "opnca validate"
Enter
Sleep 4000ms
