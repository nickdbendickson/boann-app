# Agent rules

Shared rules for every coding agent in this repo (Claude Code, the Grok terminal, Grok Build). `CLAUDE.md` only imports this file, so edit the rules here.

## What this is

A desktop front end for the Boann flood engine, plus a QGIS plugin (`qgis_plugin/`). The Boann version it is built against is pinned in `BOANN.lock`. Note changes in `CHANGELOG.md`.

## Build and test

- `pip install numpy`, then `python tests/run_tests.py`.
- UI tests (Linux, as in CI): `pip install numpy playwright`, `playwright install --with-deps chromium`, then `python tests/ui_test.py`.
- `BOANN_APP_NET=1 python tests/run_tests.py` adds the tests that use the network.

## Where to work

Stay in this working tree. The checkout under `localrepo` stays on `main` and is only the source for new worktrees.

## Branches

The directory you were started in picks your branch prefix:

- a path containing `\agents\claude\` or `/agents/claude/` → `claude/…`
- a path containing `\agents\grok-bot\` or `/agents/grok-bot/` → `grok-bot/…`
- a path containing `\agents\grok-build\` or `/agents/grok-build/` → `grok-build/…`
- any other checkout, including a cloud clone → that session’s own prefix (`cursor/…` for a Grok Build cloud session)

Start each task from current main:

    git fetch origin
    git switch -c <prefix>/<task> origin/main

Do not commit to main. Open a pull request that PierreD reviews. Don't merge pull requests yourself.

## Push

Push with `git push -u origin HEAD`.

Keep `push.default` at `simple`. The `*/workspace` branches track `origin/main` on purpose, and a bare `git push` is refused.

## Hygiene

- Don't commit secrets, credentials, build output, or `__pycache__` / `.pyc` files.
- Run the tests that cover what you changed before you push, and say in the pull request what you ran.
