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
| Reproduction scripts | `scripts/`, Colab notebook in `notebooks/colab.ipynb` |

## 1. Quick start

```bash
git clone <this repository> && cd cppo-grpo-qwen3
bash scripts/setup.sh          # pip install -e ".[eval,dev]"; add "vllm" for the vLLM backend
bash scripts/smoke_test.sh     # optional: 1-minute CPU check with a tiny random model
bash scripts/run_all.sh        # base eval -> GRPO -> CPPO (P = 0.5, 0.75) -> eval -> tables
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

The table below is generated by `scripts/make_report.sh` from `runs/`. Speedups are
relative to the `grpo` run; scores are percentages.

<!-- RESULTS:START -->
**Status: the experiments have not been completed.** No training run was finished within
the available compute (free Colab GPU quota), so this submission contains no measured
training time, memory or benchmark numbers. What is delivered and verified: both training
pipelines, the evaluation pipeline, the reproduction scripts, unit tests (run on a tiny
random model on CPU) and the analysis in Sections 2 and 5, which states expectations, not
results. `bash scripts/run_all.sh` followed by `scripts/make_report.sh` replaces this block
with the measured table.
<!-- RESULTS:END -->

How to read it:

* **Training time / speedup**: total wall-clock time of `trainer.train()` for the same
  number of questions.
* **Generation / update**: time inside `generate` and inside the policy update. Their
  ratio gives `f_r` of Section 2.4; "update speedup" isolates the stage CPPO acts on and
  should approach `G / k`.
* **Peak memory**: `torch.cuda.max_memory_allocated` per phase. Rollout and update batch
  sizes are equal across methods, so CPPO is expected to match GRPO here; pruning converts
  into time, not into memory, unless `UPDATE_BATCH_SIZE` is lowered as well.
* **Final reward**: mean training reward over the last 20 % of logged steps.

## 5. Resource efficiency analysis

What the measurements are expected to show, and what to check in the table:

1. **Update stage.** Backward passes drop by `k / G` (see the geometry table), so the
   update time should fall almost proportionally; the remainder is optimizer-step and
   data-movement overhead.
2. **Total time.** Bounded by `1 / f_r`. With plain `generate` on a 0.6 B model the
   rollout is the dominant cost, so the total speedup of CPPO should be far below the
   paper's figures; with `--use_vllm` the rollout share shrinks and the gain grows.
3. **Memory.** Equal by construction (same micro-batch and rollout batch). CPPO's saving
   can be turned into memory instead of time by dividing `UPDATE_BATCH_SIZE` by `G / k`
   with `--no_allocation`.
4. **Quality.** With a short budget, differences between GRPO and CPPO on gsm8k,
   minerva_math and aime24 should be judged against the standard errors in
   `runs/*/eval/results.json` (aime24 has only 30 problems, so one problem is 3.3 points)
   and ideally across several seeds (`SEED=...`).

## 6. Limitations

* CPPO is implemented for single-GPU, text-only training. TRL spreads a question's group
  over processes in multi-GPU runs, and the trainer raises an error there.
* With LoRA and `beta > 0` the reference pass uses TRL's adapter-disabling path and runs
  on all completions; only full fine-tuning postpones it until after pruning.
* With `--use_vllm` TRL scores all completions with the training model for importance
  sampling before pruning, so one no-gradient forward pass is not saved.
* The rollout itself is not pruned: CPPO needs every reward to rank completions.
* Hyperparameters were not tuned; the defaults target a free Colab T4, not best accuracy.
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
