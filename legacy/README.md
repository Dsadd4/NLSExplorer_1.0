# Legacy research artifacts

This folder keeps the original paper code, figures, and data files untouched
for provenance. Nothing here is required for local prediction or for
`nlsexplorer reproduce`; the maintained package and training pipeline live in
`src/nlsexplorer/` and `training/recommendation/`.

| path | contents |
|---|---|
| `A2KA_train/` | original A2KA training scripts and data |
| `Recommendation_system/` | original recommendation-system scripts, candidate pickles, and checkpoints |
| `NLSEXplorer_A2KA/` | paper analysis scripts, Swiss-Prot NLS data, and figure material |
| `Mine_material/` | NLS motif mining data |
| `image/`, `3d_a.svg`, `3d_a.png`, `sequence_VIS*.PNG` | paper figures |
| `Plot.py`, `test.py`, `utils.py` | historical plotting and scratch scripts |
| `Arabidopsis thaliana_0.5.pkl` | historical example dataset |

The candidate pickles used by the current training scripts are read from
`legacy/Recommendation_system/` automatically (`legacy_path` in
`training/recommendation/data.py` also supports older checkouts that keep the
files at the repository root).

The two root-level shims `A2KA.py` and `SCNLS.py` are intentionally kept in the
repository root: they provide the documented compatibility imports
(`from A2KA import A2KA`, `python SCNLS.py ...`).
