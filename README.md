> **Current findings (December 2026):** see [paper/README_findings.md](paper/README_findings.md) for a one-page summary and [paper/paper_draft_v1.2.md](paper/paper_draft_v1.2.md) for the full draft. Earlier workspace results in this repo were withdrawn after a leak audit (see `methods_leak_note.md`).

> **Results under audit (4 Nov 2026).** The slot workspace in `carma/workspace.py` pools over all token positions without a causal mask. Under teacher-forced scoring every workspace arm could read the answer token it was scored on, and `results/r3/logs/leak_audit_r3.csv` shows the trained models did exactly that (answer swapped → model follows the swap 100%; answer blanked → chance). All results involving the workspace (rounds 1–3, OOD, maze) are withdrawn. Dense-baseline numbers are unaffected but are a weak baseline under investigation. A causally masked workspace and answer-free scoring are being built; see `leak_audit.py`.

# CARMA

**Causal-Abductive Recurrent Metacognitive Architecture**: an architecture study in PyTorch.

CARMA is a recurrent-depth transformer. A weight-shared core is looped a variable number of times, and four modules sit inside the loop: a global-workspace bottleneck, a structural-causal engine, an optional episodic memory, and metacognitive halting and routing heads. A JEPA-style latent world model sits after it. The model can spend more compute on a problem without adding parameters.

> **Status.** The model is built and structurally verified. It has **not** been trained beyond CPU smoke runs, and nothing in this repository makes a claim about reasoning performance. The training harness (`train.py`) is complete and ready to run, but starting a real run is a separate, deliberate step.

---

## Architecture

```
tokens -> embed -> PRELUDE  (fixed depth, builds the representation)
                    |
                    v
         +---> CORE (looped r = 1..R, weight-shared) ---+
         |       |                                      |
         |       +-> global workspace (slot bottleneck) |
         |       +-> causal engine (SCM over slots)     |
         |       +-> episodic memory read               |
         |       +-> metacognitive halting              |
         +----------------------------------------------+
                    |
                    v
                 CODA -> logits
                 world model (latent rollout from the final state)
```

| Module | File | What it does |
|---|---|---|
| Backbone primitives | [carma/primitives.py](carma/primitives.py) | RMSNorm, RoPE, grouped-query attention with QK-norm and an attention sink, SwiGLU, and top-k MoE with a shared expert and load balancing that needs no auxiliary loss. Attention is written as an explicit matmul and softmax so every tensor can be inspected. SDPA can be switched on for speed. |
| Assembled model | [carma/model.py](carma/model.py) | Prelude, looped core and coda. Loop-index embeddings, gated loop updates, truncated BPTT, PonderNet-style halting, and the full multi-term objective (`CarmaModel.loss`). |
| Global workspace | [carma/workspace.py](carma/workspace.py) | Slot-attention bottleneck. The softmax is normalised over **slots**, so tokens compete for a fixed capacity. |
| Causal engine | [carma/causal.py](carma/causal.py) | An additive-noise SCM over latent variables. Abduction is exact, the null-intervention identity holds, and `do()` stays local to descendants. Acyclicity uses DAGMA log-det or NOTEARS matrix-exp. |
| Episodic memory | [carma/memory.py](carma/memory.py) | Top-k key-value store with surprise-gated writes and LRU eviction. **Off by default** and kept only as an ablation arm. |
| World model | [carma/world_model.py](carma/world_model.py) | Latent predictor with an EMA target encoder, stop-gradient and VICReg-style anti-collapse terms. |
| Metacognition | [carma/metacog.py](carma/metacog.py) | Halting distribution with a KL to a geometric prior, evidential (NIG) confidence, routing over `{fast, deep, retrieve, intervene}`, and an energy-based verifier. |
| Configuration | [carma/config.py](carma/config.py) | Plain dataclasses that round-trip through JSON. Presets: `tiny`, `small`, `base`, `large`. |
| Budget | [carma/budget.py](carma/budget.py) | Exact parameter counts from a meta-device instantiation, and analytic FLOP counts written out matmul by matmul. |

### Design decisions worth knowing

- **The causal graph is an input by default** (`CausalConfig.graph_source = "given"`). Observational fit alone cannot produce interventional predictions, so the induced-graph mode exists for ablations only. It is not a causal-discovery feature.
- **Interventional loss terms are absent, not zero,** when no interventional supervision is supplied.
- **`halt_bias_init = -3.0` is deliberate.** A zero or positive bias tends to collapse halting to a shallow equilibrium.
- **The default exit rule is post-hoc confidence.** The learned halting gate is kept as a comparator.
- **Episodic memory is disabled by default** because the prior evidence for it is null. It remains implemented and verified so it can be the treatment arm of an ablation.

The docstrings in each module explain the reasoning and the caveats, with citations.

---

## Repository layout

```
carma/                   the architecture package
tasks.py                 procedural tasks: arithmetic, maze, Sudoku
train.py                 single-GPU training harness (4 arms, Spot-safe checkpointing)
prepare_data.py          builds the TinyStories uint16 token corpus and the 8k BPE tokeniser
tests/test_invariants.py structural verification suite (71 checks)
verification_report.md   latest suite output (human-readable)
verification_results.json latest suite output (machine-readable)
logs_smoke/              CSV logs and summary from the CPU smoke run
checkpoints_smoke/       checkpoints from the CPU smoke run
```

---

## Installation

You need Python 3.10 or later. The suite was last run on Python 3.13 with torch 2.15 (CPU).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notes from [requirements.txt](requirements.txt):

- **Do not install `scipy`** in this environment. Importing it alongside torch loads a second OpenMP runtime and aborts the process (`OMP: Error #15`).
- `torch.compile` needs a C++ toolchain (`sudo apt-get install -y build-essential` on Ubuntu).
- bf16 autocast needs an Ampere or newer GPU (A100, L4, H100). On a T4 or V100, pass `--no-bf16`.
- `carma` is not on PyPI. Keep `train.py` next to `carma/`, or add the repository root to `PYTHONPATH`.

---

## Quick start

### Use the model directly

```python
import torch
from carma import CarmaModel, carma_tiny

cfg = carma_tiny()
model = CarmaModel(cfg)

ids = torch.randint(0, cfg.backbone.vocab_size, (2, 32))
out = model(ids, n_steps=3)            # run the core 3 times

out["logits"].shape                    # (2, 32, vocab)
out["expected_depth"]                  # from the halting distribution
out["causal"]                          # latent variables, adjacency, ...

terms = model.loss(out, targets=ids)   # dict of every loss term, plus "total"
```

Pass `adaptive=True` to stop on the configured exit rule. Pass `a_given` to supply a causal graph, and `do_mask` / `do_values` to apply an intervention.

### Parameter and FLOP budget

```python
from carma import carma_small
from carma.budget import count_parameters, count_flops

cfg = carma_small()
count_parameters(cfg)                          # exact counts, no memory allocated
count_flops(cfg, seq_len=1024, n_steps=4)      # analytic FLOPs per sequence
```

`carma.budget.budget_table()` builds a comparison across presets and returns it as a `pandas` DataFrame.

---

## Verification

```bash
python tests/test_invariants.py
```

This runs 71 checks against `carma-tiny` and writes [verification_report.md](verification_report.md) and [verification_results.json](verification_results.json). None of the checks depend on trained weights: each one follows from the architecture, so it must hold for an untrained model. The checks are grouped as follows:

| Group | Covers |
|---|---|
| A | Shapes, dtypes, finiteness, attention sink, causal mask, loop-index embedding |
| B | Bitwise determinism; deterministic and stochastic state initialisation |
| C | The halting distribution is normalised and has the right limits; KL is non-negative |
| D | Causal engine: null-intervention identity, do-locality on planted graphs, acyclicity, graph surgery |
| E | Workspace: capacity is independent of sequence length, competition over slots, permutation equivariance |
| F | Memory: read after write, bounded capacity, reset |
| G | MoE: exactly k experts per token, normalised combine weights, bias-based balancing |
| H | World model: EMA target, stop-gradient, no collapse at initialisation |
| I | Gradient flow: every parameter is reached, interventional terms are conditional |
| J | Compute grows with loop depth while the parameter count stays fixed; config round-trips |

**Latest result: 71/71 passed** (torch 2.15.0+cpu, 2026-10-29).

---

## Training harness

`train.py` compares four arms under strict **information parity**: every arm sees only the token sequence.

| Arm | Description |
|---|---|
| `grounded` | Full CARMA. The causal engine is on, and the reference graph is parsed from the input tokens. |
| `ablated` | The same model with the causal engine removed. It is not built at all, rather than built and zeroed. |
| `dense_params` | A dense, non-recurrent transformer built from the same primitives and sized to match CARMA's **parameter** count. |
| `dense_flops` | The same, sized to match CARMA's **forward FLOPs**. |

Run both dense controls. A parameter-matched control gets less compute than CARMA, and a FLOP-matched one gets more parameters. Beating only one of them is not a result.

### Tasks

| `--task` | Description | Difficulty stratum |
|---|---|---|
| `toy` | Synthetic SCM world, freshly sampled each batch, with oracle counterfactual answers | Hop distance to the intervened node |
| `text` | TinyStories language modelling (memory-mapped uint16 corpus) | n/a |
| `arith` | Multi-digit addition, most significant digit first | Number of carries |
| `maze` | Shortest path through a perfect maze, where the path is unique | Path length |
| `sudoku` | 4×4 or 9×9 puzzles with a verified unique solution; only blank cells are scored | Number of blanks |

### Smoke test (CPU, about a minute)

```bash
python train.py --smoke --task toy
python train.py --smoke --task text
```

Each smoke run takes 20 steps at tiny scale: 10 steps, a checkpoint, a resume, then 10 more. Output goes to `logs_smoke/` and `checkpoints_smoke/`.

### Prepare the text corpus

```bash
python prepare_data.py                                   # 300M tokens, 8k vocab
python prepare_data.py --sample-bytes 1048576 \
    --out-dir data/sample --tokenizer-bytes 1048576      # 1 MB sample
```

This writes `train.bin`, `val.bin`, `tokenizer.json` and `meta.json`. On startup, `train.py` checks its `--vocab` against `meta.json` and refuses to start if they differ.

### Registered runs

```bash
# Text suite: 300M tokens, 8k vocab, R=4, PonderNet loss on 25% of positions
python train.py --task text --data data/train.bin \
    --tokens 300000000 --vocab 8192 --block 1024 --r 4 --subsample 0.25 \
    --batch 16 --accum 2 --arms grounded,ablated,dense_params,dense_flops --seeds 0,1,2

# Causal grounding suite
python train.py --task toy --steps 50000 --batch 32 \
    --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
    --arms grounded,ablated,dense_params,dense_flops --seeds 0,1,2 \
    --align-every 500 --align-batches 8

# Procedural suites
python train.py --task arith  --steps 50000 --batch 64 --arith-digits 4
python train.py --task maze   --steps 50000 --batch 64 --maze-size 7
python train.py --task sudoku --steps 50000 --batch 64 --sudoku-size 9 --sudoku-pool 256
```

Run `python train.py --help` to see every flag.

### Preemption and resume

The harness writes a checkpoint every `--ckpt-minutes` (default 20) and immediately on SIGTERM or SIGINT. Each write goes to a temp file and is moved into place with `os.replace`, so it is atomic. A checkpoint holds the model, optimiser, scheduler, step, token count, data cursor and every RNG state. `--resume auto` is the default, so after a Spot preemption you rerun the identical command. Arms and seeds run one after another. To shard across VMs, give each VM a single `--arms` and `--seeds` pair.

### Reading the logs

The harness writes one CSV per (task, arm, seed) to `--log-dir`, plus `summary_<task>.json`.

- **Do not compare `loss_total` across arms.** The dense arms optimise plain cross-entropy, while the CARMA arms add auxiliary terms. Compare `eval_lm` and `eval_ppl` instead, which are computed the same way for every arm.
- **`align_*` is a linear probe.** Read `align_gap`, which is the best correlation minus the chance floor from random permutations. Do not read the raw correlation. A high probe score also does not show that the engine *uses* the alignment.
- `--causal-supervision effect` adds oracle effect labels that the other arms cannot receive, which breaks parity. It is off by default, and when it is on, every CSV row records it.

---

## Version

`carma` 0.1.0
