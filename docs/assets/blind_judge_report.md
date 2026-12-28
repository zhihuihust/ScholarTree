# ScholarTree blind judge evaluation

Judge model `deepseek-chat` · 20 topics

## Pointwise scores

Scores are topic means on a 1–10 scale. Overall averages the four dimensions equally.

| System | Coverage breadth | Structural rigor | Comparative depth | Citation faithfulness | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat Baseline | 3.75 | 6.92 | 5.50 | 6.20 | 5.59 |
| HET-API (DeepSeek) | 6.92 | 8.25 | 6.35 | 7.53 | 7.26 |
| HET-Qwen3-8B-Base (Fair) | 3.27 | 5.95 | 2.75 | 5.47 | 4.36 |
| HET-Qwen3-8B (SFT v2 + ORPO) | 4.42 | 6.85 | 4.35 | 4.78 | 5.10 |
| HET-Qwen3-8B (SFT v2 + Standard DPO 4096) | 4.53 | 7.00 | 4.72 | 5.05 | 5.33 |
| HET-Qwen3-8B (High-Breadth DPO v1) | 5.10 | 7.03 | 3.40 | 6.60 | 5.53 |

## Position-swapped head-to-head results

A win requires both orderings to select the same system. Position agreement counts matching system winners and topics where both orderings return a tie.

| Left system | Right system | Left wins | Right wins | Ties or inconsistent | Position agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| HET-API (DeepSeek) | Flat Baseline | 13 | 5 | 2 | 90.0% |
| HET-Qwen3-8B (SFT v2 + Standard DPO 4096) | HET-Qwen3-8B-Base (Fair) | 19 | 1 | 0 | 100.0% |
| HET-Qwen3-8B (SFT v2 + Standard DPO 4096) | HET-Qwen3-8B (SFT v2 + ORPO) | 12 | 4 | 4 | 80.0% |
| HET-Qwen3-8B (SFT v2 + Standard DPO 4096) | Flat Baseline | 0 | 17 | 3 | 85.0% |
| HET-Qwen3-8B (SFT v2 + ORPO) | HET-Qwen3-8B-Base (Fair) | 17 | 1 | 2 | 90.0% |
| HET-Qwen3-8B (SFT v2 + ORPO) | Flat Baseline | 2 | 16 | 2 | 90.0% |
