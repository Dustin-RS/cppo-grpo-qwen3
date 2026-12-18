# GRPO vs GRPO + CPPO on Qwen3-0.6B

Post-training of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on
[DAPO-Math-17k](https://huggingface.co/datasets/open-r1/DAPO-Math-17k-Processed) with
Group Relative Policy Optimization (GRPO, on [TRL](https://github.com/huggingface/trl)) and
with Completion Pruning Policy Optimization (CPPO,
[arXiv:2503.22342](https://arxiv.org/abs/2503.22342)), compared by training time, peak GPU
memory and final quality on gsm8k, minerva_math and aime24
([lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)).

The question of the study: **how accurate is CPPO, and how much does it accelerate RL
post-training?**

| Component | Where |
|---|---|
| GRPO pipeline (TRL `GRPOTrainer` + profiling) | `src/rl_accel/train.py`, `src/rl_accel/profiling.py` |
| GRPO + CPPO pipeline | `src/rl_accel/cppo.py`, batch geometry in `src/rl_accel/config.py` |
| Evaluation pipeline (lm_eval) | `src/rl_accel/evaluate.py` |
| Result tables for this README and the LaTeX report | `src/rl_accel/report.py` |
| LaTeX report | `report/report.tex` |
| Reproduction | `python -m rl_accel.pipeline`, `scripts/`, `notebooks/kaggle.ipynb`, `notebooks/colab.ipynb` |

## 1. Quick start

```bash
git clone <this repository> && cd cppo-grpo-qwen3
bash scripts/setup.sh          # pip install -e ".[eval,dev]"; add "vllm" for the vLLM backend
bash scripts/smoke_test.sh     # optional: 1-minute CPU check with a tiny random model
bash scripts/run_all.sh        # base eval -> GRPO -> CPPO (P = 0.5, 0.75) -> eval -> tables
```

The same study as one resumable command (LoRA, a 256-question subset, batch sizes picked
from the GPU memory, automatic fallback on out-of-memory errors, per-step logs in
`runs/logs`), also used by `notebooks/kaggle.ipynb` and `notebooks/colab.ipynb`:

```bash
python -m rl_accel.pipeline --runs_dir runs
```

`run_all.sh` writes one folder per run to `runs/` (`train_metrics.json`, the final model,
`eval/summary.json`) and then rewrites the results table of this README and
`report/results_table.tex`. Individual steps:

```bash
bash scripts/evaluate.sh base          # untouched Qwen3-0.6B
bash scripts/train_grpo.sh             # GRPO                    -> runs/grpo
bash scripts/train_cppo.sh 0.5         # GRPO + CPPO, P = 50 %   -> runs/cppo_p0.5
bash scripts/train_cppo.sh 0.75 --no_allocation --output_dir runs/cppo_p0.75_pruning_only
bash scripts/evaluate.sh grpo          # lm_eval on runs/grpo/final
bash scripts/make_report.sh            # refresh the tables
bash scripts/lint.sh                   # pylint + mypy + pytest
```

Settings are environment variables documented in `scripts/common.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `NUM_TRAIN_QUESTIONS` | 512 | rollout budget (questions) of every run |
| `NUM_GENERATIONS` | 8 | group size G |
| `UPDATE_BATCH_SIZE` | 4 | completions per backward pass |
| `GRAD_ACCUM` | 8 | backward passes per optimizer step |
| `ROLLOUT_BATCH_SIZE` | 16 | completions per generate call |
| `MAX_COMPLETION_LENGTH` | 512 | new tokens per rollout |
| `PRUNING_RATES` | `0.5 0.75` | CPPO runs of `run_all.sh` |
| `EXTRA_TRAIN_ARGS` | empty | e.g. `--use_vllm`, `--use_lora`, `--beta 0.04` |
| `EVAL_LIMIT` | empty | documents per task (empty = full benchmarks) |
| `EVAL_BATCH_SIZE` | 16 | lm_eval batch size (32 fits a 16 GB GPU) |
| `EVAL_MAX_GEN_TOKS` | 512 | generation budget per answer |

Hardware notes (estimates, not measurements). Full fine-tuning keeps fp32 weights,
gradients and AdamW state (about 10 GB for 0.6 B parameters) on top of activations and
vocabulary-sized logits, so it is meant for GPUs with 24 GB or more. On a 16 GB Colab T4 or
an 8 GB card train LoRA adapters instead (they are merged before evaluation):

```bash
EXTRA_TRAIN_ARGS="--use_lora --learning_rate 2e-5" bash scripts/run_all.sh
```

If memory is still short, lower `UPDATE_BATCH_SIZE` (and raise `GRAD_ACCUM` by the same
factor), lower `MAX_COMPLETION_LENGTH`, or add `--gradient_checkpointing`. `P = 0.875`
needs `ROLLOUT_BATCH_SIZE=32`. All `python -m rl_accel.train` flags are listed by `--help`.

## 2. Algorithms

### 2.1 GRPO

For a question `q` the current policy samples a group of `G` completions `o_1..o_G`. Each
gets a reward `r_i` (here 1 if the `\boxed{}` answer is verified against the ground truth by
`math-verify`, else 0) and a group-relative advantage

```
A_i = (r_i - mean(r)) / (std(r) + eps)
```

so no critic is needed. The policy maximises the clipped surrogate

```
J(theta) = 1/G * sum_i 1/|o_i| * sum_t [ min(rho_it * A_i, clip(rho_it, 1-eps, 1+eps) * A_i)
                                         - beta * KL(pi_theta || pi_ref) ]
rho_it = pi_theta(o_it | q, o_i<t) / pi_old(o_it | q, o_i<t)
```

One training step has two stages: the **rollout** (autoregressive sampling of `G`
completions per question, then reward scoring) and the **update** (teacher-forced forward
of the policy, plus the reference model when `beta > 0`, and the backward pass). The update
cost is proportional to the number of completions that enter the loss.

### 2.2 CPPO

A completion contributes to the GRPO gradient in proportion to its advantage, and the
advantage is known after the rollout, *before* any gradient computation. CPPO therefore

1. samples and scores the full group of `G` completions exactly as GRPO does;
2. keeps, per question, the `k = floor(G * (1 - P))` completions with the largest
   `|A_i|` (`P` is the pruning rate) and drops the rest;
3. runs the policy/reference forward and the backward pass only on the kept completions,
   normalising the objective by `k` instead of `G`;
4. **dynamic completion allocation**: the update capacity freed by pruning is refilled
   with kept completions of *new* questions, so each optimizer step covers `G / k` times
   more questions and the same number of questions needs `k / G` times fewer steps.

Advantages are computed from the full group and are not re-normalised after pruning.

### 2.3 How accurate is the pruned update?

CPPO replaces the group gradient `sum_i A_i * grad log pi(o_i)` by its `k` largest-`|A|`
terms. Two properties follow directly from the definition:

* The dropped terms are the smallest in magnitude, and a group whose rewards are all equal
  has `A = 0` everywhere, so it carries no policy gradient under either method. CPPO just
  spends `k` instead of `G` backward passes on it.
* With a binary reward and `n` correct completions out of `G` (`n <= G/2`, `n <= k`), the
  share of the total `sum |A_i|` that survives pruning is

  ```
  rho = 1/2 + (k - n) / (2 * (G - n))
  ```

  for example 0.71 for `G = 8, k = 4, n = 1` and 0.57 for `G = 8, k = 2, n = 1`. All
  minority-class completions are kept, the cut falls on the majority class. The price is a
  bias: kept advantages no longer sum to zero inside a group, so the update is tilted
  towards the minority outcome (reinforcing rare correct answers on hard questions,
  penalising rare mistakes on easy ones).

The trainer logs this share at every step as `cppo/kept_abs_advantage_share`, and
`--pruning_metric random` gives the matching ablation (same cost, random subset).

### 2.4 How much can CPPO accelerate?

CPPO does not shorten the rollout: all `G` completions are still sampled. If the rollout
takes a fraction `f_r` of GRPO's wall-clock time and the update the remaining `1 - f_r`,
then for the same number of questions

```
speedup(P) = 1 / (f_r + (1 - f_r) * k / G)  <=  1 / f_r
```

This simple model reproduces the paper's tables well. Fitting `f_r` to the highest-rate
row of its GSM8K table (8.32x at `k/G = 1/16`) gives `f_r = 0.06` and predicts
1.88x / 3.38x / 5.59x for `k = 8 / 4 / 2`, against the reported 1.81x / 3.27x / 4.89x. On
its MATH table `f_r = 0.18` predicts 1.69x / 2.58x / 3.51x / 4.28x against the reported
1.65x / 2.62x / 3.51x / 4.05x. The large speedups of the paper therefore rely on a cheap
rollout (vLLM) and an expensive update (three forward passes with `beta > 0`, 1.5 B to 7 B
models). When the rollout dominates, as with plain `generate` on a small model, the gain
of CPPO is bounded by `1 / f_r` and is small. This is why the rollout has to be
accelerated together with the update, and why this repository reports `f_r` for every run.

## 3. Implementation

**GRPO baseline.** `ProfiledGRPOTrainer` subclasses TRL's `GRPOTrainer` and only adds
measurements: generation, scoring and update wall-clock time (with CUDA synchronisation at
phase boundaries), peak allocated memory of the rollout and update phases, and counters of
generated and trained completions. The loss and data flow are TRL's.

**CPPO.** `CPPOTrainer` overrides one hook. After TRL has generated and scored a rollout
batch, `select_completions` takes the top-`k` `|A|` indices per group and `prune_batch`
filters every per-completion tensor (ids, masks, advantages, cached log-probabilities).
TRL then shuffles and splits the pruned batch into update micro-batches as usual.
With `beta > 0` the reference forward pass is postponed until after pruning, so it also runs
on kept completions only (a test checks that the result is identical to TRL's).

**Batch geometry.** The comparison keeps both memory-relevant sizes equal for all methods:
`UPDATE_BATCH_SIZE` completions per backward pass and `ROLLOUT_BATCH_SIZE` completions per
generate call. TRL's `per_device_train_batch_size` counts *generated* completions, so for
CPPO it is scaled by `G / k` (`plan_batches` in `config.py`):

| Defaults (`G = 8`) | GRPO | CPPO `P = 0.5` | CPPO `P = 0.75` | CPPO `P = 0.75`, no allocation |
|---|---|---|---|---|
| completions kept per question | 8 | 4 | 2 | 2 |
| backward passes per optimizer step | 8 | 8 | 8 | 2 |
| questions per optimizer step | 4 | 8 | 16 | 4 |
| optimizer steps for 512 questions | 128 | 64 | 32 | 128 |
| backward passes for 512 questions | 1024 | 512 | 256 | 256 |

All runs see the same number of questions (the same rollout budget), which is the paper's
protocol. With allocation CPPO takes fewer, denser optimizer steps at the same learning
rate; `--no_allocation` keeps GRPO's step count instead.

**Rollout acceleration.** `--use_vllm` switches sampling to a vLLM engine colocated on the
training GPU (continuous batching, optimised KV cache), with TRL's importance-sampling
correction for the vLLM/PyTorch mismatch. It applies to GRPO and CPPO alike and lowers
`f_r`, which is what lets update-side pruning show in total time.

**Evaluation.** `rl_accel.evaluate` calls `lm_eval.simple_evaluate` with the `hf` backend,
the chat template, thinking disabled, the training system prompt, a 512-token generation
budget and a fixed batch size (`batch_size=auto` probes at the maximum context length and
falls back to 1 on a 16 GB GPU). Tasks run one at a time and each finished task is
checkpointed in `eval/tasks/`, so an interrupted evaluation resumes; finished training runs
are skipped as well (`FORCE=1` retrains). Reported metrics: gsm8k `exact_match` (flexible-extract), minerva_math
`math_verify` (sample-weighted over its seven subtasks) and aime24 `exact_match`.

**Defaults that differ from the paper**, chosen for a single small GPU: `G = 8` instead of
16, `beta = 0` (TRL default; `--beta 0.04` reproduces the paper's KL term), 512-token
completions, Qwen3 thinking mode off, learning rate 2e-6 (constant), per-sequence GRPO
loss normalisation (`loss_type="grpo"`).

## 4. Results

One run per method on a Colab Tesla T4 (16 GB): LoRA (rank 16, all linear layers,
learning rate 5e-5), 256 training questions, `G = 8`, at most 384 new tokens, update
micro-batch 4, rollout batch 32, seed 42. Evaluation uses 100 documents per task (700 for
minerva_math, all 30 of aime24), greedy decoding. Raw metrics are in `results/colab_t4/`;
the table is generated by `python -m rl_accel.report --runs_dir results/colab_t4`.
Speedups are relative to `grpo`; scores are percentages.

GRPO was trained twice with identical settings. The weights of the first run
(`grpo_first_run`) were lost before evaluation, so it contributes timings only; the
second run (`grpo`) is the evaluated baseline.

<!-- RESULTS:START -->
| Run | P | k/G | Opt. steps | Train time, s | Speedup | Generation, s | Update, s | Update speedup | Peak mem rollout / update, MiB | Final reward | gsm8k | minerva_math | aime24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grpo | 0.000 | 8/8 | 64 | 2717.4 | 1.00x | 2226.6 | 480.7 | 1.00x | 9277 / 11535 | 0.026 | 12.0 | 20.3 | 0.0 |
| base | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 38.0 | 34.7 | 0.0 |
| cppo_p0.5 | 0.500 | 4/8 | 32 | 2524.8 | 1.08x | 2281.6 | 235.5 | 2.04x | 9277 / 11520 | 0.018 | 26.0 | 31.7 | 3.3 |
| cppo_p0.75 | 0.750 | 2/8 | 16 | 2457.6 | 1.11x | 2329.8 | 120.4 | 3.99x | 9316 / 11533 | 0.013 | 37.0 | 31.0 | 3.3 |
| grpo_first_run | 0.000 | 8/8 | 64 | 2703.4 | 1.01x | 2228.1 | 465.5 | 1.03x | 9277 / 11534 | 0.022 | n/a | n/a | n/a |
<!-- RESULTS:END -->

Columns: *Train time* is the wall-clock time of `trainer.train()` for the same 256
questions; *Generation* and *Update* are the time inside `generate` and inside the policy
update; *Peak mem* is `torch.cuda.max_memory_allocated` per phase; *Final reward* is the
mean training reward over the last 20 % of logged steps.

## 5. Analysis

**CPPO delivers its update-stage saving almost exactly.** The update took 480.7 s and
465.5 s in the two GRPO runs, 235.5 s at `P = 0.5` and 120.4 s at `P = 0.75`: a speedup
of 1.98x to 2.04x and of 3.87x to 3.99x, against the ideal `G / k` of 2x and 4x. One
backward pass cost 0.91 to 0.94 s in every run, so the gain comes only from running fewer
of them (512, 256, 128).

**The total speedup is small: about 1.08x and 1.11x.** Generation took 82 % of GRPO's
training time (2227 s of 2717 s), and CPPO does not shorten it. The model of Section 2.4
with `f_r = 0.82` predicts 1.10x and 1.15x and caps any pruning rate at 1.22x. The two
GRPO runs differ by 0.5 % in total time, so the measured saving (193 s and 260 s) is well
outside run-to-run variation. It is below the prediction because generation took 2.4 %
and 4.6 % longer in the CPPO runs; the cause was not isolated.

**Peak memory is identical** (11.5 GB in the update, 9.3 GB in the rollout), as intended
by the equal micro-batch and rollout batch. In this setup pruning converts into time, not
memory.

**The training signal was very weak.** The mean training reward stayed near 2 % in every
run (2.2 % for both GRPO runs, 1.6 % and 1.3 % for CPPO) and did not rise. 89 to 95 % of
the question groups had no reward variance, hence no gradient under either method. The
logged `cppo/kept_abs_advantage_share` (0.93 and 0.91) is inflated for the same reason: a
rollout without any signal counts as 1.

**Training lowered benchmark quality, and GRPO lowered it most.**

| Model | Optimizer steps | gsm8k | minerva_math | aime24 |
|---|---|---|---|---|
| base | 0 | 38.0 ± 4.9 | 34.7 ± 1.7 | 0.0 |
| CPPO, `P = 0.75` | 16 | 37.0 ± 4.9 | 31.0 ± 1.6 | 3.3 |
| CPPO, `P = 0.5` | 32 | 26.0 ± 4.4 | 31.7 ± 1.7 | 3.3 |
| GRPO | 64 | 12.0 ± 3.3 | 20.3 ± 1.4 | 0.0 |

The GRPO model lost 26 points on gsm8k and 14 points on minerva_math, far outside the
standard errors. The CPPO models lost less: 3 to 4 points on minerva_math (about 1.5
combined standard errors) and, on gsm8k, 12 points at `P = 0.5` and 1 point at `P = 0.75`.
aime24 differs by at most one problem and carries no information.

**This is not evidence that pruning is more accurate.** In this protocol CPPO with
dynamic allocation takes `k / G` times fewer optimizer steps at the same learning rate, so
the three trained models differ in how far they moved from the base model (64, 32 and 16
steps), and the loss of quality grows with the number of steps. Pruning quality and step
count are confounded; separating them needs a CPPO run without allocation
(`--no_allocation`, same step count as GRPO) or a GRPO run with a matched number of steps.

**A likely mechanism for the degradation.** At the start about 88 % of the completions
were cut at the 384-token limit and scored 0. During the evaluated GRPO run the share of
cut completions fell to 26 % in the last quarter of training (mean length 374 to 273
tokens), while it stayed at 69 % and 80 % in the CPPO runs. The policy was pushed towards
finishing early, which is a precondition for any reward here, but the reward itself did
not rise. Shorter reasoning would explain lower benchmark accuracy; the rise of the gsm8k
strict-match score from 0 to 10 % also points to a change of answer format. Model outputs
were not stored, so this explanation was not verified on samples.

**Answer to the study question, for this setup.** *Speed:* CPPO is an effective
accelerator of the update stage (2x and 3.9x), but with a small model sampled by plain
`generate` the update is only 18 % of the cost, so training gets 8 to 11 % faster; a
larger gain needs a faster rollout (`--use_vllm`) or a more expensive update (larger
model, `beta > 0`). *Accuracy:* not established. No method improved the model within this
budget, the trained models differ mainly in how much they degraded, and that difference is
confounded with the number of optimizer steps. A meaningful accuracy comparison needs a
setting in which GRPO itself learns: a longer completion limit or an easier training set,
a lower learning rate or a KL term, more questions and several seeds.

## 6. Limitations

* CPPO is implemented for single-GPU, text-only training. TRL spreads a question's group
  over processes in multi-GPU runs, and the trainer raises an error there.
* With LoRA and `beta > 0` the reference pass uses TRL's adapter-disabling path and runs
  on all completions; only full fine-tuning postpones it until after pruning.
* With `--use_vllm` TRL scores all completions with the training model for importance
  sampling before pruning, so one no-gradient forward pass is not saved.
* The rollout itself is not pruned: CPPO needs every reward to rank completions.
* Hyperparameters were not tuned; the defaults target a free Colab T4, not best accuracy.
* Results come from one seed and a 256-question budget, and evaluation uses 100 documents
  per task; model outputs were not stored.
* The vLLM path depends on the installed vLLM/CUDA combination and is not covered by the
  CPU tests.

## 7. Code quality

`bash scripts/lint.sh` runs `pylint` (10.00/10), `mypy` (no issues) and `pytest`
(pruning rule, batch geometry, both trainers and the training entry point on a tiny random
model). The tested versions are TRL 1.18.0, Transformers 5.23, lm_eval 0.4.13,
PyTorch 2.15, Python 3.13.

## References

* Z. Lin, M. Lin, Y. Xie, R. Ji. *CPPO: Accelerating the Training of Group Relative Policy
  Optimization-Based Reasoning Models.* arXiv:2503.22342, 2025.
* Z. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
  Language Models.* arXiv:2402.03300, 2024 (GRPO).
* Q. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.*
  arXiv:2503.14476, 2025 (DAPO-Math-17k).
