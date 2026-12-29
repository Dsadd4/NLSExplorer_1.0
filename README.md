# NLSExplorer

[![tests](https://github.com/Dsadd4/NLSExplorer_1.0/actions/workflows/tests.yml/badge.svg)](https://github.com/Dsadd4/NLSExplorer_1.0/actions/workflows/tests.yml)

NLSExplorer predicts nuclear localization signals (NLS) from protein sequences and
highlights candidate NLS regions with the interpretable attention model **A2KA**, the
segment-level **NLS recommendation system**, and **SCNLS** motif mining.

- **Paper:** [Discovering nuclear localization signal universe through a novel deep learning model with interpretable attention units](https://doi.org/10.1016/j.patter.2025.101262)
- **Web server:** <http://www.csbio.sjtu.edu.cn/bioinf/NLSExplorer/>
- **Local prediction:** sequence, FASTA or CSV input on CPU, Apple Silicon, or CUDA
- **One-command benchmark:** `nlsexplorer reproduce` reproduces the INSP results in the paper

## Quick start

```bash
python -m pip install "nlsexplorer[inference] @ https://github.com/Dsadd4/NLSExplorer_1.0/releases/download/v1.3.0/nlsexplorer-1.3.0-py3-none-any.whl"

nlsexplorer predict --sequence MSSAKRRKKLSSSSKVR --download --recommendation
```

The first run downloads the released checkpoints (see [Checkpoints](#checkpoints)).
The JSON record contains `nuclear_probability`, `attention`, `predicted_regions`
and `recommended_regions`.

Python:

```python
from nlsexplorer import NLSExplorer

explorer = NLSExplorer.from_pretrained()   # cached checkpoints; downloads if missing
prediction = explorer.predict("MSSAKRRKKLSSSSKVR")[0]
print(prediction.to_dict())
```

Editable installs and conda are covered in
[Other installation options](#other-installation-options); flags are listed in
[Prediction options](#prediction-options).

## Reproduce the paper benchmark

The paper's INSP recommendation-system results are reproduced and exceeded by a
single `NLSExplorer-accuracy` model (no ensemble, threshold 0.7):

| dataset | paper F1 | this repository F1 |
|---|---:|---:|
| yeast | 0.758 | **0.766** |
| hybrid | 0.670 | **0.733** |

There are two paths.

### 1. Evaluate the released checkpoint (fast, ~1 minute)

```bash
nlsexplorer reproduce
```

This downloads the released recommendation checkpoint (~267 MB) and a precomputed
ESM-1b embedding table for the 123 INSP test sequences (~361 MB), runs the paper's
`ccheck` evaluation at the paper threshold 0.7, and prints:

```text
NLSExplorer INSP recommendation benchmark
protocol: ccheck   threshold: 0.70

dataset  precision  recall      F1  published F1   delta
yeast        0.793   0.740   0.766         0.758  +0.008
hybrid       0.661   0.822   0.733         0.670  +0.063

published (Patterns 2025): yeast F1 0.758 (P 0.820 / R 0.705), hybrid F1 0.670 (P 0.627 / R 0.719)
released checkpoint reference: yeast F1 0.766, hybrid F1 0.733

PASS: reproduced and exceeded the published recommendation F1.
```

Options: `--protocol show_acc`, `--embeddings PATH`, `--esm-checkpoint PATH`,
`--checkpoint PATH`, `--threshold FLOAT`, `--output results.json`, `--no-download`.

```python
from nlsexplorer.reproduce import reproduce_recommendation

result = reproduce_recommendation()
assert result.passed
```

### 2. Full reproduction from scratch (training + evaluation)

From a repository clone (GPU recommended; the 25-epoch training takes about
70 minutes on a T4):

```bash
git clone https://github.com/Dsadd4/NLSExplorer_1.0.git
cd NLSExplorer_1.0
python -m pip install -e ".[inference]"
python training/recommendation/reproduce_full.py --device cuda
```

`reproduce_full.py` downloads ESM-1b if needed, builds the residue embeddings,
trains the released recipe (INSP training split with the `A2KA_genetest`
candidates plus `for_recom` cofactors 0.3/0.6, 288 rows, dropout 0.1, 25 epochs,
seed 0), then evaluates and prints the same comparison table with `PASS`.

Interactive alternative:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dsadd4/NLSExplorer_1.0/blob/main/notebooks/recommendation_training.ipynb)
— [`notebooks/recommendation_training.ipynb`](notebooks/recommendation_training.ipynb)
runs the same steps on Colab. Recipe details:
[`training/recommendation/README.md`](training/recommendation/README.md).

## Repository layout

| path | contents |
|---|---|
| `src/nlsexplorer/` | installable package: prediction, recommendation, A2KA, SCNLS, benchmark |
| `training/recommendation/` | training / evaluation pipeline for the NLS recommendation system |
| `notebooks/` | Colab notebook that trains the released recommendation model |
| `examples/` | quick-start examples and `example.csv` |
| `legacy/` | original research scripts, candidate pickles and figures (see [`legacy/README.md`](legacy/README.md)) |
| `tests/` | unit tests |
| `docs/` | checkpoint and inference troubleshooting |

## Other installation options

Editable source checkout:

```bash
git clone https://github.com/Dsadd4/NLSExplorer_1.0.git
cd NLSExplorer_1.0

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[inference]"
```

Conda:

```bash
conda env create -f environment.yml
conda activate nlsexplorer
```

NLSExplorer supports Python 3.10–3.12 and PyTorch 2.1 or newer. Install the PyTorch
build for your CPU or CUDA system with the
[official PyTorch selector](https://pytorch.org/get-started/locally/).

## Checkpoints

| file | size | role |
|---|---:|---|
| `NLS_loc_modeltes.pt` (NLSExplorer A2KA) | ~252 MB | attention, `predicted_regions` |
| `esm1b_t33_650M_UR50S.pt` (Meta ESM-1b) | ~7.8 GB | 1,280-dimensional residue embeddings |
| `NLSExplorer_recommendation_v1.3.0.pt` | ~267 MB | `recommended_regions` |

```bash
nlsexplorer download-model
nlsexplorer download-esm
nlsexplorer download-recommendation
```

Files are cached in `~/.cache/nlsexplorer/` (or `$XDG_CACHE_HOME/nlsexplorer/`);
downloads resume from `.part` files. Allow at least 8 GB of disk space and about
12 GB of available memory for ESM-1b.

> **Do not unzip model checkpoints.** The legacy website file `NLS_loc_modeltes` is
> already a complete `torch.save()` checkpoint even though it has no `.pt`
> extension. `data.pkl`, `data/`, and `version` are internal records and cannot be
> loaded separately.

Inspect a download with `nlsexplorer check-model PATH`.

The original website checkpoint is ~2.88 GB: it contains 656 million parameters
from an embedding layer that was declared but never called by the published
forward pass. The v1.1.0 release checkpoint removes only those unused `*.ll.weight`
records; the maintained loader also accepts the original file, memory-maps it,
skips the same records, and strictly checks every parameter that affects prediction.
The active network has about 63 million parameters (~252 MB in Float32).

## Prediction options

| option | effect |
|---|---|
| `--recommendation` | score candidate segments with the released recommendation model |
| `--recommendation-threshold` | default from the checkpoint (0.7); lower scoring segments are omitted |
| `--recommendation-fraction` | attention fraction for candidate generation (default 0.3) |
| `--fasta`, `--csv` | batch inputs (`--sequence-column`, `--id-column`) |
| `--output`, `--format` | JSON (default) or TSV |
| `--device`, `--batch-size` | `auto`, `cpu`, `mps`, `cuda`, or `cuda:N` |
| `--download` | download missing checkpoints |

`predicted_regions` are the attention-derived candidates from the first stage
(`score` is attention mass); `recommended_regions` are the recommendation model's
NLS segments (`{"start", "end", "probability"}`, 1-based inclusive). ESM-1b accepts
at most 1,022 residues; longer inputs are truncated with a warning.

## Fastest example: SCNLS

SCNLS does not need the NLSExplorer checkpoint or ESM-1b:

```bash
scnls \
  --sequence MSSAKRRKK \
  --sequence LSSSSKVR \
  --k 3 \
  --max-gap 3 \
  --workers 2
```

```python
from nlsexplorer import SCNLS

result = SCNLS(
    ["MSSAKRRKK", "LSSSSKVR", "MTNLP"],
    3,       # maximum component length
    3,       # number of alternating retained/gap components
    2,       # workers; automatically capped at the number of sequences
)

print(result.gapped_patterns)
print(result.continuous_patterns)
```

CSV input:

```bash
scnls --csv examples/example.csv --sequence-column "Recommended Segment" --format json
```

The historical `python SCNLS.py --mode s|f ...` commands are still accepted.

## Accidentally extracted checkpoint

`NLS_loc_modeltes/` with `data/`, `data.pkl` and `version` is an extracted checkpoint,
not a Lightning checkpoint. Recover it without downloading 2.88 GB again:

```bash
nlsexplorer recover-checkpoint \
  legacy/Recommendation_system/NLS_loc_modeltes \
  --output models/NLS_loc_modeltes.pt

nlsexplorer check-model models/NLS_loc_modeltes.pt
```

Optionally convert it to the lean v1.1.0 layout:

```bash
nlsexplorer optimize-checkpoint \
  models/NLS_loc_modeltes.pt \
  --output models/NLSExplorer_A2KA_v1.1.0.pt
```

Do not call `torch.load(.../data.pkl)`: the inner pickle references tensor storages
in `data/` and cannot be deserialized by itself.

## Fully offline inference

Copy the checkpoints and the ESM-1b file to the offline machine (do not extract
anything), install this package with PyTorch and `fair-esm`, then pass the local
paths explicitly:

```bash
nlsexplorer predict \
  --fasta proteins.fasta \
  --checkpoint /offline/models/NLS_loc_modeltes.pt \
  --esm-checkpoint /offline/models/esm1b_t33_650M_UR50S.pt \
  --recommendation-checkpoint /offline/models/NLSExplorer_recommendation_v1.3.0.pt \
  --device cpu \
  --output predictions.json
```

The contact-regression ESM file is optional; it is not needed for residue
embeddings. The local ESM loader handles the PyTorch 2.6+ `weights_only` default
change used by older official ESM checkpoints.

## Reusable A2KA module

```python
import torch
from nlsexplorer import A2KA

model = A2KA(hidden_dim=512, config=[8, 8, 32])
embedding = torch.randn(5, 100, 512)
probability, layer_attention = model(embedding)

print(probability.shape)       # (5, 1)
print(len(layer_attention))    # 3
```

With the package installed, the compatibility import also works:

```python
from A2KA import A2KA, SCNLS
```

`hidden_dim` must be divisible by every value in `config`; invalid configurations
fail at construction time with a direct explanation.

## Development and tests

```bash
python -m pip install -e ".[inference,dev]"
python -m pytest -q
python -m ruff check src tests A2KA.py SCNLS.py
```

The tests use small synthetic checkpoints and models, so CI does not download the
2.88 GB checkpoint or ESM-1b. They cover installation, CPU inference, strict
checkpoint compatibility, extraction detection and recovery, resumable downloads,
CLI behavior, FASTA/CSV I/O, A2KA, SCNLS, the bundled benchmark data and the
one-command reproduction path.

## Citation

```bibtex
@article{li2025nlsexplorer,
  author  = {Yi-Fan Li and Xiaoyong Pan and Hong-Bin Shen},
  title   = {Discovering nuclear localization signal universe through a novel deep learning model with interpretable attention units},
  journal = {Patterns},
  year    = {2025},
  doi     = {10.1016/j.patter.2025.101262},
  url     = {https://www.cell.com/patterns/fulltext/S2666-3899(25)00110-2}
}
```

See [LICENSE](LICENSE) for the repository's academic and non-commercial use terms.
