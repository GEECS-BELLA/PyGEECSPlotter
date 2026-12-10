# Claude Code skills for PyGEECSPlotter

Two [Claude Code](https://claude.com/claude-code) skills that teach Claude how
to use and how to develop this library.

| Skill | Use it for |
|---|---|
| `skills/pygeecsplotter-usage/` | Analysing and plotting scans: loading an sfile, filtering and rebinning, running analyzers, fits, comparisons, magspec, online analysis. |
| `skills/pygeecsplotter-dev/` | Changing the library: new analyzers or displayers, core `ScanDataAnalyzer` code, online analysis. Includes the architecture references and `scripts/verify.py`. |

## Install

1. Copy both skill folders into either your clone's `.claude/skills/`
   (gitignored; this project only) or `~/.claude/skills/` (all projects):

   ```
   mkdir -p .claude/skills && cp -r claude/skills/* .claude/skills/
   # or, for all projects:
   mkdir -p ~/.claude/skills && cp -r claude/skills/* ~/.claude/skills/
   ```

   Re-copy after pulling to pick up updates.

2. Copy `CLAUDE.example.md` to the repo root as `CLAUDE.md` (gitignored, so
   it stays personal) and fill in your Python interpreter, scratch folder
   and data root.

Claude Code picks up the skills automatically. You can also ask for one by
name, e.g. "use the pygeecsplotter-usage skill".

## verify.py

`skills/pygeecsplotter-dev/scripts/verify.py` keeps test output small:

```
python verify.py check path/to/changed.py ...       # compile, import, conventions
python verify.py run --sfile S.txt -- python test.py # headless run; fails if the sfile changes
```

## Contributing

Branch off `alex_dev` and open PRs against it. Edit the skills here in
`claude/skills/`; keep them free of personal paths, machine details and
unpublished results.
