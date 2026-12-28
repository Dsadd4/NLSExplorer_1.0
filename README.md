# NLSExplorer

[![tests](https://github.com/Dsadd4/NLSExplorer_1.0/actions/workflows/tests.yml/badge.svg)](https://github.com/Dsadd4/NLSExplorer_1.0/actions/workflows/tests.yml)

NLSExplorer predicts nuclear localization signals (NLS) from protein sequences and
highlights candidate NLS regions with the interpretable attention model **A2KA**, the
segment-level **NLS recommendation system**, and **SCNLS** motif mining.

- **Paper:** [Discovering nuclear localization signal universe through a novel deep learning model with interpretable attention units](https://doi.org/10.1016/j.patter.2025.101262)
- **Web server:** <http://www.csbio.sjtu.edu.cn/bioinf/NLSExplorer/>
- **Local prediction:** sequence, FASTA or CSV input on CPU, Apple Silicon, or CUDA
- **One-command benchmark:** `nlsexplorer reproduce` reproduces the INSP test results in the paper

## Quick start

```bash
python -m pip install "nlsexplorer[inference] @ https://github.com/Dsadd4/NLSExplorer_1.0/releases/download/v1.3.0/nlsexplorer-1.3.0-py3-none-any.whl"

nlsexplorer predict --sequence MSSAKRRKKLSSSSKVR --download --recommendation
```

The first prediction downloads three checkpoints (NLSExplorer A2KA ~252 MB, ESM-1b
~7.8 GB, NLS recommendation ~267 MB) and prints a JSON record with:

- `nuclear_probability` — protein-level nuclear-localization probability;
- `attention` — normalized residue-level attention;
- `predicted_regions` — attention-derived candidate regions (1-based, inclusive);
- `recommended_regions` — candidate NLS segments scored by the recommendation system
  (`{"start", "end", "probability"}`, sorted by probability).

### Python API

```python
from nlsexplorer import NLSExplorer

explorer = NLSExplorer.from_pretrained()   # cached checkpoints; downloads if missing
prediction = explorer.predict("MSSAKRRKKLSSSSKVR")[0]

print(prediction.nuclear_probability)
print(prediction.recommended_regions)
print(prediction.to_dict())
```

## Reproduce the paper benchmark in one command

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

The published results are reproduced from a **single** `NLSExplorer-accuracy`
recommendation model (no ensemble); see
[`training/recommendation/`](training/recommendation/README.md) for the recipe and
for training from scratch. Useful options:

| option | effect |
|---|---|
| `--protocol show_acc` | use the lightning-script evaluation protocol instead of `ccheck` |
| `--embeddings PATH` | use a precomputed ESM-1b embedding table (skip downloads) |
| `--esm-checkpoint PATH` | compute embeddings from a local ESM-1b checkpoint |
| `--checkpoint PATH` | evaluate a different recommendation checkpoint |
| `--threshold FLOAT` | report metrics at another probability threshold |
| `--output results.json` | write the full metrics as JSON |
| `--no-download` | use only local files |

The same check is available from Python:

```python
from nlsexplorer.reproduce import reproduce_recommendation

result = reproduce_recommendation()
assert result.passed
```

## Repository layout

| path | contents |
|---|---|
| `src/nlsexplorer/` | installable package: prediction, recommendation, A2KA, SCNLS, benchmark |
| `training/recommendation/` | training / evaluation pipeline for the NLS recommendation system |
| `examples/` | quick-start examples and `example.csv` |
| `legacy/` | original research scripts, candidate pickles and figures (see [`legacy/README.md`](legacy/README.md)) |
| `tests/` | unit tests |
| `docs/` | checkpoint and inference troubleshooting |

## Installation

NLSExplorer supports Python 3.10–3.12 and PyTorch 2.1 or newer. Install the PyTorch
build appropriate for your CPU or CUDA system by following the
[official PyTorch selector](https://pytorch.org/get-started/locally/), then install
the v1.3.0 wheel:

```bash
python -m pip install \
  "nlsexplorer[inference] @ https://github.com/Dsadd4/NLSExplorer_1.0/releases/download/v1.3.0/nlsexplorer-1.3.0-py3-none-any.whl"
```

For an editable source checkout:

```bash
git clone https://github.com/Dsadd4/NLSExplorer_1.0.git
cd NLSExplorer_1.0

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[inference]"
```

Conda users can create the supplied environment instead:

```bash
conda env create -f environment.yml
conda activate nlsexplorer
```

## Fastest example: SCNLS

SCNLS does not need the NLSExplorer checkpoint or ESM-1b

```bash
scnls \
  --sequence MSSAKRRKK \
  --sequence LSSSSKVR \
  --k 3 \
  --max-gap 3 \
  --workers 2
```

Python API:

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

CSV input is also supported:

```bash
scnls --csv examples/example.csv --sequence-column "Recommended Segment" --format json
```

The historical `python SCNLS.py --mode s|f ...` commands are still accepted.

## Local NLS prediction

The published prediction pipeline uses three released models:

1. The lean NLSExplorer A2KA checkpoint, approximately 252 MB on disk.
2. Meta ESM-1b, used to generate the 1,280-dimensional residue embeddings. Its
   official checkpoint is approximately 7.83 GB. Allow at least 8 GB of disk space
   and approximately 12 GB of available memory for ESM-1b loading and sequence
   inference.
3. The NLS recommendation-system checkpoint (about 267 MB), which scores the A2KA
   key segments and returns their NLS probabilities.

The original website checkpoint is approximately 2.88 GB because it contains 656
million parameters from an embedding layer that was declared but never called by the
published forward pass. The v1.1.0 release checkpoint removes only those unused
`*.ll.weight` records. The maintained loader also accepts the original file,
memory-maps it, skips the same records, and strictly checks every parameter that
affects prediction. The active NLSExplorer network contains about 63 million
parameters (approximately 252 MB in Float32), so CPU inference is supported; CUDA is
recommended for higher throughput.

### 1. Download the checkpoints

```bash
nlsexplorer download-model
nlsexplorer download-esm
nlsexplorer download-recommendation
```

The downloader writes a `.part` file, resumes interrupted downloads with HTTP Range
requests, and automatically reconnects after stalled or incomplete transfers. By
default, files are stored under `~/.cache/nlsexplorer/` (or
`$XDG_CACHE_HOME/nlsexplorer/`).

> **Do not unzip model checkpoints.** The legacy website file `NLS_loc_modeltes` is
> already a complete `torch.save()` checkpoint even though it has no `.pt`
> extension. `data.pkl`, `data/`, and `version` are internal records and cannot be
> loaded separately.

Inspect any existing download before using it:

```bash
nlsexplorer check-model /path/to/NLS_loc_modeltes
```

### 2. Predict one sequence

```bash
nlsexplorer predict \
  --sequence MSSAKRRKKLSSSSKVR \
  --device auto \
  --download
```

Add `--recommendation` to also score candidate segments with the recommendation
system (the missing ~267 MB checkpoint is downloaded with `--download`):

```bash
nlsexplorer predict \
  --sequence MSSAKRRKKLSSSSKVR \
  --download --recommendation
```

If you omit `--download` and do not provide `--esm-checkpoint`, `fair-esm` uses its
standard PyTorch cache.

### 3. FASTA or CSV batches

```bash
nlsexplorer predict \
  --fasta proteins.fasta \
  --output predictions.tsv \
  --format tsv \
  --device cuda
```

```bash
nlsexplorer predict \
  --csv proteins.csv \
  --id-column id \
  --sequence-column sequence \
  --output predictions.json
```

ESM-1b accepts at most 1,022 residues. Longer inputs are explicitly reported and
truncated to the first 1,022 residues, matching the published research scripts.

## NLS recommendation (second stage)

The published NLSExplorer pipeline is two-stage: A2KA explores key segments and the
NLS recommendation system scores each segment. Local inference of the second stage
is included; the v1.3.0 checkpoint is a single `NLSExplorer-accuracy` model.

`recommended_regions` are produced from the A2KA attention with attention fraction
0.3, merge gap 2 and minimum region length 4. Segments below the checkpoint's stored
threshold (0.7) are omitted; change the threshold with `--recommendation-threshold`
and the fraction with `--recommendation-fraction`.

```bash
nlsexplorer predict \
  --sequence MSSAKRRKKLSSSSKVR \
  --download --recommendation \
  --recommendation-threshold 0.7
```

Python:

```python
from nlsexplorer import NLSExplorer

explorer = NLSExplorer.from_pretrained()
result = explorer.predict(["MSSAKRRKKLSSSSKVR"])[0]
for segment in result.recommended_regions:
    print(segment.start, segment.end, segment.probability)
```

`predicted_regions` remains the attention-derived candidate set from the first stage
(its `score` is attention mass); `recommended_regions` is the recommendation model's
output.

Training and evaluation of the recommendation system are documented in
[`training/recommendation/README.md`](training/recommendation/README.md).

## Accidentally extracted checkpoint

This directory is an accidentally extracted PyTorch checkpoint, not a Lightning
checkpoint:

```text
NLS_loc_modeltes/
├── data/
├── data.pkl
└── version
```

Recover a legacy checkpoint without downloading 2.88 GB again:

```bash
nlsexplorer recover-checkpoint \
  legacy/Recommendation_system/NLS_loc_modeltes \
  --output models/NLS_loc_modeltes.pt
```

Then verify it:

```bash
nlsexplorer check-model models/NLS_loc_modeltes.pt
```

Optionally create the same lean format distributed in the v1.1.0 release:

```bash
nlsexplorer optimize-checkpoint \
  models/NLS_loc_modeltes.pt \
  --output models/NLSExplorer_A2KA_v1.1.0.pt
```

Do not call `torch.load(.../data.pkl)`. The inner pickle references tensor storages
in `data/` and cannot be deserialized by itself.

## Fully offline inference

Prepare the following on a connected machine and transfer them without extracting:

1. The NLSExplorer checkpoint from `nlsexplorer download-model`.
2. The official `esm1b_t33_650M_UR50S.pt` file.
3. Optionally, `esm1b_t33_650M_UR50S-contact-regression.pt` in the same directory.
   Contact weights are not required for NLSExplorer residue embeddings.
4. A Python environment containing this package, PyTorch, and `fair-esm`.
5. Optionally, the recommendation checkpoint from `nlsexplorer download-recommendation`.

Run with explicit local files:

```bash
nlsexplorer predict \
  --fasta proteins.fasta \
  --checkpoint /offline/models/NLS_loc_modeltes.pt \
  --esm-checkpoint /offline/models/esm1b_t33_650M_UR50S.pt \
  --recommendation-checkpoint /offline/models/NLSExplorer_recommendation_v1.3.0.pt \
  --device cpu \
  --output predictions.json
```

The local ESM loader explicitly handles the PyTorch 2.6+ `weights_only` default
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

The compatibility import remains available after installing this repository:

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
checkpoint compatibility, accidental extraction detection and recovery, resumable
downloads, CLI behavior, FASTA/CSV I/O, A2KA, SCNLS edge cases, the bundled INSP
benchmark data and the one-command reproduction path.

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
