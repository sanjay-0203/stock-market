# Archived copies of the source projects

Each folder here is a full snapshot of an open-source project, taken so this toolkit keeps working even if
the original repository is deleted or changes direction. They are kept **unchanged** (only Git-LFS and
submodule pointer files were neutralised, see notes), each with its own license file. Credit and copyright
stay with the original authors; read each LICENSE before reusing code from it.

The running toolkit (repo root) uses its own trimmed copies where needed (for example
`services/forecast/kronos_model/` from Kronos) and otherwise installs the same projects from PyPI.
If a PyPI package ever disappears, install it from here instead, e.g. `pip install ./vendor/skfolio`.
Projects that take their version number from Git (setuptools-scm, e.g. qlib) need it set by hand
because these copies have no Git history, e.g.
`SETUPTOOLS_SCM_PRETEND_VERSION=0.9.7 pip install ./vendor/qlib` (hub.py does this for Qlib on Arm Linux,
where PyPI has no ready-made Qlib build).

| Folder | Original repository | Commit | Commit date | License | Used in the toolkit |
|---|---|---|---|---|---|
| market-lab | https://github.com/heysanjeevv/market-lab | ba3f771802010285f248ab634fc5044daf1974ac | 2026-11-03 | MIT | Yes: the base dashboard (repo root) |
| Kronos | https://github.com/shiyu-coder/Kronos | 67b630e67f6a18c9e9be918d9b4337c960db1e9a | 2026-04-13 | MIT | Yes: Forecast tab (candle model) |
| timesfm | https://github.com/google-research/timesfm | 918df02c9d366b2145bc5876135fa2131d3ed2a6 | 2026-11-13 | Apache-2.0 (code, 2.5 weights); 3.0 weights non-commercial | Yes: Forecast tab (time-series model, 2.5) |
| skfolio | https://github.com/skfolio/skfolio | c2333a11dc5654476aeb43f79c9ceb3c5ea1a409 | 2026-12-02 | BSD-3-Clause | Yes: Portfolio tab |
| qlib | https://github.com/microsoft/qlib | 54355232463878d2eebb91fe0ee5fa7fa1f5976c | 2026-10-08 | MIT | Yes: AI Ranking tab |
| Vibe-Trading | https://github.com/HKUDS/Vibe-Trading | 6fe51e59b4df57d0df19e01338a8176c52f41741 | 2026-12-05 | MIT | Planned (Phase 2, needs an AI key) |
| nautilus_trader | https://github.com/nautechsystems/nautilus_trader | b3cfb5b7fca74937732dd393b5ae716ea74d5188 | 2026-12-04 | LGPL-3.0 | Optional (Phase 3) |
| FinRL | https://github.com/AI4Finance-Foundation/FinRL | d08e638dc7cafd374a631d48573ad354b37687ad | 2026-11-27 | MIT | Optional (Phase 3) |
| FinRobot | https://github.com/AI4Finance-Foundation/FinRobot | 6950e9a712ec76f382b7bc34c017077a742b6fad | 2026-12-03 | Apache-2.0 | Archived only (overlaps Vibe-Trading) |
| FinRobot/finrobot_autogen/FinNLP | https://github.com/AI4Finance-Foundation/FinNLP | 587f04f473507ddea6453e43796797fce17155ce | (submodule pin) | MIT | Archived only |
| day-trader-skill | https://github.com/jakeschincariol/day-trader-skill | 3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd | 2026-10-20 | MIT | Ideas to port to NSE (Trade Planner, planned) |
| TradingAgents | https://github.com/TauricResearch/TradingAgents | 647ae8b7dde9571767a466cae08fe4290ef58f22 | 2026-12-04 | Apache-2.0 | Archived only (overlaps Vibe-Trading) |

Snapshot taken 2026-12-04 with `git archive` of each default branch (no Git history).

Notes
- **timesfm**: four example images were Git-LFS pointers upstream and are stored here as the pointer
  files (they are only illustrations); the LFS rules were removed from its `.gitattributes`.
- **FinRobot**: its `FinNLP` submodule is included as plain files at the pinned commit. FinNLP's own
  submodules (`stocknet-dataset`, `Astock`, third-party datasets) are not included; the original
  `.gitmodules` files are kept as `gitmodules.original.txt`.
- **Model weights are not in this repository** (GitHub limits files to 100 MB). To keep them safe too,
  run `python deploy/kaggle/push.py backup` once: it copies Kronos and TimesFM weights into a private
  Kaggle dataset in your account. See docs/DEPLOYMENT.md.
