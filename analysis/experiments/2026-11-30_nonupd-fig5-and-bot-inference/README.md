# 2026-11-30 non-updater Fig 5 and bot-round inference

| Script | What it does | Outputs (`outputs/`) |
|---|---|---|
| `nonupd_as_updaters.py` | Rerun of 2026-11-12: non-updaters scored with updater beliefs and parameters; individual-fits figure top-only; paper Fig 5 | `nonupd_as_updaters.md`, `bayes-models.json`, `indiv_fits*`, `fig5*` |
| `bot_inference.py` | Bot rounds: accuracy on the bots' roles by updater type (paper: 75% vs 41%), win/lose split, position-mapping checks | `bot_inference.json` |

Each script asserts its checks. Run from `analysis/`:

    uv run python experiments/2026-11-30_nonupd-fig5-and-bot-inference/nonupd_as_updaters.py
    uv run python experiments/2026-11-30_nonupd-fig5-and-bot-inference/bot_inference.py
