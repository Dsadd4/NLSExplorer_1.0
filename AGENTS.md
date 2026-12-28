# NLSExplorer agent notes

- For model download, checkpoint loading, CPU/GPU portability, ESM offline loading, or a report
  involving `data.pkl`, read [docs/checkpoint_and_inference_troubleshooting.md](docs/checkpoint_and_inference_troubleshooting.md) before changing code.
- Maintained user-facing code lives in `src/nlsexplorer/`; the historical research artifacts live
  under `legacy/` (see `legacy/README.md`).
- Before committing user-facing changes, run `python -m pytest -q` and
  `python -m ruff check src tests A2KA.py SCNLS.py`.

- The second-stage NLS recommendation model lives in `src/nlsexplorer/recommendation.py`;
  its reproducible training/evaluation pipeline is in `training/recommendation/`.
- `src/nlsexplorer/benchmark.py` + `reproduce.py` implement `nlsexplorer reproduce`;
  `api.py` provides the high-level `NLSExplorer` class.
