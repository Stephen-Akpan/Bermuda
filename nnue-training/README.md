# NNUE Training

This directory contains an experimental pipeline for generating training data,
training a small NNUE-style evaluator on CPU with NumPy, and exporting a model
for Bermuda. Training is optional; the engine can be built and used without
Python or a network file.

The workflow is:

1. Generate or collect annotated self-play games.
2. Convert the PGNs into training and validation datasets.
3. Train the evaluator and export the best checkpoint.
4. Load the exported network in Bermuda and evaluate it with UCI.

## Requirements

- Python 3.10 or later
- The Python dependencies in [`requirements.txt`](requirements.txt)
- For self-play: a Bermuda build, Cutechess CLI, and an opening PGN
- xmake and a C++17 compiler to build Bermuda

The commands below use Windows PowerShell. From this directory, create an
environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Prepare training data

Build Bermuda from the repository root with `xmake build bermuda`. The
following small self-play example assumes the Cutechess CLI and a release
engine binary are available at the paths shown; adjust them for your setup.
It writes a pilot PGN to `data`:

```powershell
$cutechess = "path\to\cutechess-cli.exe"
$engine = "..\build\windows\x64\release\bermuda.exe"
$openings = ".\openings.pgn"
New-Item -ItemType Directory -Force .\data | Out-Null

& $cutechess `
  -engine name=Bermuda-A cmd=$engine proto=uci option.Hash=32 `
  -engine name=Bermuda-B cmd=$engine proto=uci option.Hash=32 `
  -each tc=2+0.1 `
  -openings file=$openings format=pgn order=random plies=16 `
  -games 2 -rounds 10 -concurrency 1 -recover `
  -srand 20261104 `
  -pgnout .\data\pilot.pgn
```

Convert PGNs containing Cutechess evaluation comments into the dataset format
used by the trainer:

```powershell
.\.venv\Scripts\python.exe .\generate_cutechess_dataset.py `
  --pgn .\data\pilot.pgn `
  --train-out .\data\train.txt `
  --validation-out .\data\validation.txt
```

Each dataset row contains a FEN, a White-relative score in centipawns, and a
White-relative game result:

```text
<FEN> | <score_cp> | <result>
```

The converter filters incomplete or unsuitable score records and makes a
reproducible train/validation split. For larger collections, pass multiple PGN
paths to `--pgn`, or combine PGNs first with `combine_pgns.py`. See
`--help` on either script for filtering, split, and merge options.

Optionally, use `relabel_stockfish.py` to replace the search scores with scores
from an installed Stockfish 19 binary. See the script's `--help` for paths and
labeling options. Keep the original data and validation split separate.

## Train and export

Start with a small run to verify the data and environment:

```powershell
.\.venv\Scripts\python.exe .\train_cpu.py `
  --data .\data\train.txt `
  --validation .\data\validation.txt `
  --max-positions 2000 --epochs 1 --batch-size 256 --threads 2
```

The trainer writes epoch checkpoints, a `best.npz` checkpoint selected using
validation loss, and training observations under `checkpoints-cpu` by default.
Remove `--max-positions` to train on all available rows. This NumPy
implementation is intended to be inspectable and CPU-compatible; benchmark
your dataset size before starting a long run.

Export the best checkpoint for Bermuda:

```powershell
.\.venv\Scripts\python.exe .\export_nnue.py `
  --checkpoint .\checkpoints-cpu\best.npz `
  --output .\data\bermuda.nnue
```

The engine format currently supports a hidden layer of 64 neurons. The default
trainer setting matches that requirement.

## Use the network

Build Bermuda, then load the exported network in a UCI console:

```text
setoption name EvalFile value path\to\bermuda.nnue
isready
position startpos
eval
go depth 6
```

Clear `EvalFile` to return to the handcrafted evaluator:

```text
setoption name EvalFile value
```

Training metrics measure fit to the supplied data; they do not establish that
a candidate plays stronger. Validate candidates with controlled engine matches
before using them as a new baseline.

## Tests

Run the training-pipeline tests from this directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
