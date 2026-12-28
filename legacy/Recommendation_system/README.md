# Recommendation_system (historical research scripts)

This folder contains the original research scripts used for the published
recommendation-system experiments:

- `NLSExplorer-accmodel.py` — NLSExplorer-accuracy variant (`CCCheck_model`
  evaluation protocol).
- `NLSExplorer-lightning-training.py` / `NLSExplorer-lightning-compare.py` —
  NLSExplorer-lightning variant (`show_acc` evaluation protocol).
- `for_recom/` — candidate segments at multiple attention cofactors.
- `A2KA_genetest/` — the candidate set used by the accuracy-variant pipeline.

The scripts are retained for provenance; they contain hard-coded paths and
import-time behaviour. For a maintained, reproducible training/evaluation
pipeline see [`training/recommendation/`](../training/recommendation/README.md).
The released local inference API lives in `nlsexplorer.recommendation`.
