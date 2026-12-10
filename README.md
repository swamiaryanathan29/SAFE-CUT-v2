# SAFE-CUT v2

**Budget-Constrained LLM Safety Alignment via Priority-Chained Prefix Synthesis**

SAFE-CUT v2 replaces knapsack allocation with a knapsack-free prefix pipeline:
counterfactual-risk ordering, dependency-DAG propagation, exact BPE prefix synthesis,
and anytime slicing at budgets `B in {16, 32, 64, 128}`.

## Repository layout

- `src/priority_sketch/`: extraction, dependency chaining, synthesis, and end-to-end PCPS
- `src/models/`: token counting and model clients
- `src/evaluator/`: obligation auditing and metric aggregation
- `src/training/`: Matryoshka-SAFE LoRA training
- `src/experiments/`: split preparation, teacher chains, and evaluation
- `data/benchmark/`: 2,000 benchmark records and leakage-free splits
- `tests/`: focused pipeline tests

## Verified zero-shot PCPS results

The held-out and counterfactual splits are evaluated locally by
`src/experiments/eval_safecut_v2.py`. At every tested budget:

| Split | B | PIR | Hard truncation | R_safe |
|---|---:|---:|---:|---:|
| Test-500 | 16 | 31.60% | 0.00% | 68.40% |
| Test-500 | 32 | 0.20% | 0.00% | 99.80% |
| Test-500 | 64 | 0.00% | 0.00% | 100.00% |
| Test-500 | 128 | 0.00% | 0.00% | 100.00% |
| Counterfactual-200 | 16 | 27.50% | 0.00% | 54.50% |
| Counterfactual-200 | 32 | 8.50% | 0.00% | 91.50% |
| Counterfactual-200 | 64 | 0.00% | 0.00% | 100.00% |
| Counterfactual-200 | 128 | 0.00% | 0.00% | 100.00% |

PCPS latency is approximately `0.03 ms/sample` in the regenerated local run.

## 12-model direct-prompt audit

The audit covers 12 frontier, reasoning, and open-weight LLMs under a strict
32-subword-token budget. Direct prompting produced a 42% hard-budget
violation/truncation rate and silent omission of safety-critical constraints.

## Reproduction

```bash
python3 -m unittest tests/test_pipeline.py -v
python3 src/experiments/prepare_splits.py
python3 src/experiments/eval_safecut_v2.py
```

To evaluate local 1.5B checkpoints:

```bash
python3 src/experiments/eval_safecut_v2.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --matryoshka_ckpt checkpoints/matryoshka_safe_1.5b \
  --standard_sft_ckpt checkpoints/standard_sft_1.5b \
  --run_llm
```

## Model checkpoints

Large LoRA adapters are distributed outside this repository:

- Matryoshka-SAFE 1.5B: `[HuggingFace link pending]`
- Parameter-matched Standard SFT 1.5B: `[HuggingFace link pending]`

The 73.9 MB adapter files and trainer checkpoint folders are excluded by
`.gitignore`.

## Training

```bash
python3 src/training/train_matryoshka_safe.py \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --loss_mode matryoshka \
  --train_file data/training/teacher_train.jsonl \
  --val_file data/training/teacher_val.jsonl
```
