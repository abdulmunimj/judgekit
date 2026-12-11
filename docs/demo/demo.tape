# README demo: calibrate a judge, evaluate with a confidence interval, refuse after drift.
# Regenerate from the repository root (needs vhs and judgekit installed): vhs docs/demo/demo.tape
#
# The judge and labels come from docs/demo/demo.py (seeded, no API calls), so
# every run prints the same numbers.

Output docs/demo/demo.gif

Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 22
Set Width 1520
Set Height 420
Set Padding 28
# 1520 px at this font gives 102 columns, so the error message wraps right
# after "(fail threshold=0.25).". Keep typed lines under 80 characters.
Set Theme "Catppuccin Mocha"
Set TypingSpeed 20ms
Set Framerate 20
Set CursorBlink false

# Setup, not recorded: start a Python REPL with demo.py importable, print
# exceptions without the stack (the message is what matters here), and import
# judgekit and the demo up front so no typed line races a slow first import.
Hide
Type `clear && PYTHONPATH=docs/demo python -q -i -c "import sys; sys.tracebacklimit = 0; import judgekit, demo"` Enter
Sleep 8s
Show

Type "from judgekit import JudgeHarness" Enter
Sleep 300ms
Type "from demo import judge, labelled, items, rng  # 300 labels, 500 items" Enter
Sleep 500ms
Type "harness = JudgeHarness(judge, labelled).fit()  # calibrate on labels" Enter
Sleep 500ms
Type "harness.evaluate(items, rng=rng)" Enter
Sleep 2.5s
Type 'judge.model = "judge-v2"  # the provider ships a new judge model' Enter
Sleep 400ms
Type "harness.evaluate(items, rng=rng)" Enter
Sleep 4s
