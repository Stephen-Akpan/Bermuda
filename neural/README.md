# Graph Residual Evaluation

Bermuda's GraphEvaluator is an experimental neural residual that can be added
to an existing NNUE evaluation. It is optional and disabled by default; the
normal NNUE result is unchanged when graph evaluation is off.

The Python code in this directory trains and exports graph models. The engine
loads the exported binary at runtime and does not require PyTorch.

## Requirements

From the repository root, install the training dependencies in a virtual
environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install `
  -r nnue-training\requirements.txt `
  -r neural\requirements.txt
```

Graph training also needs:

- A trained NNUE checkpoint such as `nnue-training/checkpoints-cpu/best.npz`
- Separate training and validation datasets in the
  `FEN | score_cp | result` format described in
  [`nnue-training`](../nnue-training/README.md)
- Bermuda built with xmake to run engine parity checks or use the model

The graph trainer takes the `.npz` checkpoint as its frozen baseline. Export
the `.nnue` engine file from that same checkpoint so the runtime baseline
matches the one used during graph training.

## Train and export

Run graph training from the repository root. Start with a small subset to
check the pipeline; omit `--max-positions` to use the complete datasets.

```powershell
.\.venv\Scripts\python.exe -m neural.training.train_graph `
  --baseline-checkpoint nnue-training\checkpoints-cpu\best.npz `
  --train-data nnue-training\data\train.txt `
  --validation-data nnue-training\data\validation.txt `
  --output-dir neural\checkpoints `
  --max-positions 2000 --epochs 1 --device cpu
```

The trainer writes `best.pt` and `last.pt` checkpoints plus a training history
to the output directory. CUDA can be selected with `--device cuda` when
PyTorch is installed with support for the available GPU.

Export the best checkpoint for use by Bermuda:

```powershell
.\.venv\Scripts\python.exe -m neural.export.graph_export `
  --checkpoint neural\checkpoints\best.pt `
  --output neural\export\graph-model.bmgnn
```

The export also creates reference files used by the parity test. The binary
layout and compatibility details are documented in
[`export/FORMAT.md`](export/FORMAT.md).

## Enable in Bermuda

Build the engine with `xmake build bermuda`. In a UCI console, load the NNUE
file exported from the same baseline checkpoint, load the graph model, then
enable graph evaluation:

```text
setoption name EvalFile value path\to\bermuda.nnue
setoption name GraphEvalFile value path\to\graph-model.bmgnn
setoption name GraphScale value 1.0
setoption name GraphEval value true
isready
position startpos
eval
```

`GraphEval` is off by default and requires both model files to be loaded.
`GraphScale` is a finite, non-negative multiplier for the graph contribution.
Set `GraphEval` to `false` to use the baseline NNUE evaluation alone.

## Validate

Run the Python unit tests and the C++ parity test from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest `
  neural.tests.test_graph_evaluator `
  neural.tests.test_graph_export `
  neural.tests.test_residual_training

.\.venv\Scripts\python.exe -m unittest neural.tests.test_cpp_parity
```

The parity test builds a small C++ runner and compares graph outputs across
representative positions. Run it before interpreting engine-match results.
For a runtime benchmark, build the target and provide the matching `.nnue` and
`.bmgnn` files:

```powershell
xmake build graph_eval_benchmark
.\build\windows\x64\release\graph_eval_benchmark.exe `
  path\to\bermuda.nnue path\to\graph-model.bmgnn 1000 8 2
```

The optional arguments are iteration count, search depth, and full-search run
count. The output separates graph encoding, inference, static evaluation, and
full-search measurements.
