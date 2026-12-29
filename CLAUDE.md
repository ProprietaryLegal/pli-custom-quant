@AGENTS.md

Only for Claude:

- **No credit line.** Leave out `Co-Authored-By` and "Generated with", even where your own defaults add them.
- **The installed skill may be older than this folder.** While you work here, read the pages here and do not call `/pli-custom-quant`.
- **To try it as a user would,** install into an empty folder and start a new session there: `CLAUDE_CONFIG_DIR=$(mktemp -d) ./install.sh --claude`.
- **Prices, making and judging take minutes to hours.** Run them in the background with a log, and read its last lines.
