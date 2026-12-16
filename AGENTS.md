# Agent rules

Shared rules for every coding agent in this repo (Claude Code, the Grok terminal, Grok Build). `CLAUDE.md` only imports this file, so edit the rules here.

## What this is

A desktop front end for the Boann flood engine, plus a QGIS plugin (`qgis_plugin/`). The Boann version it is built against is pinned in `BOANN.lock`. Note changes in `CHANGELOG.md`.

## Build and test

- `pip install numpy`, then `python tests/run_tests.py`.
- UI tests: `pip install playwright`, `playwright install chromium`, then `python tests/ui_test.py`.
- `BOANN_APP_NET=1 python tests/run_tests.py` adds the tests that use the network.

## Branches and pull requests

- Never commit to `main` or push to it. Every change lands through a pull request that PierreD reviews. Don't merge pull requests yourself.
- The folder you are working in picks your branch prefix:
  - `C:\Workspaces\agents\claude\...` uses `claude/<task>`
  - `C:\Workspaces\agents\grok-bot\...` uses `grok-bot/<task>`
  - `C:\Workspaces\agents\grok-build\...` uses `grok-build/<task>`
  - Cloud Grok Build sessions keep the `cursor/...` branch names they are given.
- Start each task from fresh `main`: `git fetch origin` then `git switch -c <prefix>/<task> origin/main`.
- Push when a piece of work is done: `git push -u origin <branch>`. Work that is only on the PC is not backed up.
- Stay in your own folder. Don't edit `C:\Workspaces\localrepo` (it stays on `main` as the source for the worktrees) or another agent's folder.

## Hygiene

- Don't commit secrets, credentials, build output, or `__pycache__` / `.pyc` files.
- Run the tests that cover what you changed before you push, and say in the pull request what you ran.
