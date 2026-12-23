# External Q3 model benchmark

All candidate implementations listed below were copied into isolated evaluation folders and run with the same course `run.py` and the same `train.csv`. Scores are validation nMAE percentages from the fixed driver, not README claims.

| Model | Repository / revision | Validation nMAE | Decision |
|---|---|---:|---|
| Helio-Tongji GaussianHMM3 + state-weighted analog | `Helio-Tongji/Wanxiang`, merge `6961dee` (source branch `feat/stochastic-final`) | **1.2936%** | **Selected for blind-test `solution.py`** |
| Tongji-SP-2026 analog kernel | `Tongji-SP-2026/Wanxiang`, `main` | 1.5364% | Not selected |
| ykindred kNN analog | `ykindred/Wanxiang`, `main` | 1.7100% | Not selected |
| angelfishhhh 24-neighbor analog | `angelfishhhh/Wanxiang`, `main` | 1.7387% | Not selected |
| Current TimeXer-HMM | `tj-messi/Wanxiang`, `main`, `e841890` | 1.9959% | Research baseline |

The selected model exposes the required `fit(train)` / `predict(models, history, forecast)` interface, uses training rows in `fit`, and uses only history plus forecast NWP fields in `predict`. It sorts the forecast internally and clips output to physical bounds. The release `run.py` was not modified. `train.csv` remains local and is not tracked by the release repository.

The selected model was evaluated with the course driver and achieved 1.2936% nMAE versus 1.9959% for the previous TimeXer-HMM release, an improvement of 0.7023 percentage points (35.2% relative to the previous release score).
