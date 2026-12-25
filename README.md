# KrillAI

Fine-tuning **Qwen3-1.7B** to give *rare* trivia answers — the kind that score in the Krillion trivia game.

Krillion awards points by how obscure an answer is: a **Krillion** (100 pts) beats a **Deep Cut** (85), a **Rare** (60), a **Schooler** (30) or a **Plankton** (10). This repo fine-tunes a small language model to answer trivia questions with rare, high-scoring answers using a two-stage recipe:

1. **LoRA SFT** on the [krillion-answers](https://github.com/Microhx/krillion-answers) dataset to teach the `<answer>...</answer>` output format.
2. **GRPO** (reinforcement learning with verifiable rewards) where the reward is a deterministic lookup of the generated answer's real krillion rarity score.
3. **Evaluation** of Base vs SFT vs SFT+GRPO on unseen test prompts, repeated sampling runs, plus ablation experiments.

The walkthrough is in [`Finetuned_Krillion.ipynb`](./Finetuned_Krillion.ipynb); all reusable code lives in the [`krillai`](./krillai) package.

## Repository layout

```
KrillAI/
├── Finetuned_Krillion.ipynb   # end-to-end experiment notebook
├── krillai/                   # reusable pipeline code
│   ├── config.py              # model id, artifact paths, system prompt
│   ├── data.py                # loading, prompt-grouped splits, balanced sampling, chat formatting
│   ├── rewards.py             # answer parsing, lookup tables, reward functions, diagnostics
│   ├── models.py              # base/adapter loading, answer generation
│   ├── training.py            # LoRA / SFT / GRPO configs and trainer builders
│   ├── evaluation.py          # rarity tier scoring and evaluation suite
│   ├── analysis.py            # GRPO log metrics, repeated-run aggregation
│   ├── plotting.py            # training and evaluation plots
│   └── storage.py             # optional Colab Drive helpers
├── tests/                     # unit tests for the pure-Python pieces
├── docs/images/               # plots from the recorded runs
└── requirements.txt
```

## Pipeline

### Data

- Source: `Microhx/krillion-answers` (~3M `prompt`/`answer`/`score`/`mode` rows, cloned automatically on first run).
- Only `mode == "daily"` is kept.
- Splits are **grouped by prompt** (80% train / 10% validation / 10% test) so the same question never appears in two splits.
- Rows are formatted into system/user/assistant chat messages using one shared system prompt.
- Subsets are **prompt-balanced**: every unique prompt contributes the same baseline quota, and any deficit is filled from the leftover pool.

### SFT (LoRA)

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-1.7B` |
| LoRA | attention projections (`q/k/v/o_proj`), `r=16`, `lora_alpha=32` |
| Train data | 120k prompt-balanced rows, answers wrapped in `<answer>` tags |
| Validation | 12k prompt-balanced rows |
| Max length | 512 |
| Batch size | 16 (1 gradient accumulation step) |
| LR / epochs | `2e-4`, 1 epoch |
| Memory | bf16, `paged_adamw_32bit`, `assistant_only_loss=True` |

### GRPO (verifiable rarity reward)

For each prompt, `GRPOTrainer` samples 8 completions and scores each by parsing its `<answer>` and looking it up in a normalized `{prompt: {answer: score}}` table:

| Outcome | Score | Reward |
| --- | ---: | ---: |
| Krillion (100 pts) | 100 | 1.0 |
| Deep Cut (85 pts) | 85 | 0.85 |
| Rare (60 pts) | 60 | 0.6 |
| Schooler (30 pts) | 30 | 0.3 |
| Plankton (10 pts) | 10 | 0.1 |
| Other known answer | 0 < s < 100 | s / 100 |
| Missing tags / unknown answer | -50 | -0.5 |

| GRPO setting | Value |
| --- | --- |
| Train data | 50k prompt-balanced rows |
| Max completion length | 32 tokens |
| Generations per prompt | 8 |
| Temperature | 0.7 |
| LR / epochs | `5e-6`, 1 epoch |
| Batch size | 16 |
| Memory | bf16, `tf32`, `adamw_torch_fused`, vLLM rollouts (`vllm_gpu_memory_utilization=0.4`) |

## Results

Numbers recorded from the original runs of the notebook (on a single NVIDIA L4).

**Base vs SFT vs SFT+GRPO — mean over 15 independent runs at `temperature=0.7`:**

| Metric | Base Model | SFT Model | SFT + GRPO Model |
| --- | ---: | ---: | ---: |
| Total Score | 2624.67 | 2617.67 | **2635.67** |
| Krillions (100 pts) | 0.60 | **0.67** | 0.53 |
| Deep Cuts (85 pts) | **9.27** | 7.73 | 8.60 |
| Rares (60 pts) | 15.20 | 15.80 | **16.60** |
| Schoolers (30 pts) | 23.53 | **26.67** | 23.33 |
| Planktons (10 pts) | **14.80** | 13.27 | 14.33 |
| Misses | 45.87 | **45.00** | 45.80 |

**Tail behaviour of Total Score:**

| Model | 90th percentile | Max − Mean | P(score > 2800) | P(score > 3000) |
| --- | ---: | ---: | ---: | ---: |
| Base Model | 2892.0 | 280.33 | 33.33% | 0.00% |
| SFT Model | 2829.0 | 352.33 | 26.67% | 0.00% |
| SFT + GRPO Model | **2935.0** | **604.33** | **33.33%** | **6.67%** |

**Extended comparison — mean over 30 runs:**

| Metric | Base Model | Filtered SFT | Filtered SFT + GRPO |
| --- | ---: | ---: | ---: |
| Total Score | 2038.33 | 2007.00 | **2048.67** |
| Rares (60 pts) | 13.10 | 12.60 | **13.30** |
| Misses | **58.90** | 59.43 | 58.97 |

<p align="center">
  <img src="docs/images/sft_training_loss.png" width="45%" alt="SFT training loss" />
  <img src="docs/images/grpo_training_curves.png" width="100%" alt="GRPO loss and mean reward" />
</p>

**Takeaways**

- **GRPO helps, modestly.** SFT+GRPO has the best mean total score and a much heavier right tail (6.67% of runs above 3000 vs 0% for base and SFT). The mean reward curve during GRPO climbs from ~0.1 to ~0.4, confirming the policy learns to hit rarer answers.
- **SFT alone is not clearly better than the base model** — it trades Deep Cuts for Schoolers/Planktons; its main role is teaching the `<answer>` format so the GRPO reward can read the output.
- **Filtering SFT data to high-rarity answers** (score ≥ 60) is roughly neutral, within run-to-run noise for a ~100-prompt test set.
- Scores are still only ~20% of the maximum possible; more test prompts, larger generation batches and longer training are the obvious next steps.

> **Note on model loading:** the recorded results were produced by the original notebook, where several PEFT adapters were attached to one shared base model (PEFT overwrites shared LoRA layers, so models could silently share weights). The refactored code loads each adapter onto its own fresh base model — re-run the evaluation to regenerate clean numbers.

## Running

### Google Colab (recommended)

1. Open [`Finetuned_Krillion.ipynb`](./Finetuned_Krillion.ipynb) in Colab with a GPU runtime (an L4 is sufficient).
2. Run the install cell, then the notebook top to bottom.
3. Optional: uncomment the Drive cells to persist adapters across sessions.

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # unit tests for the pure-Python pieces
```

Training and evaluation require a CUDA GPU; the `vllm` dependency in `requirements.txt` is Linux/CUDA-only. The unit tests run on CPU (they do not import torch or transformers).

## License

[MIT](./LICENSE)
