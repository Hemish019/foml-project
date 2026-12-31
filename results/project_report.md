# TinyLlama customer support experiment

## Objective

Adapt TinyLlama-1.1B-Chat to customer support responses using quantized LoRA. The initial Colab run provides a training and generation evaluation on a small Bitext subset.

## Data and setup

The Bitext CSV contains 26,872 instruction-response pairs. The original script selected the first 1,000 rows and split them into 800 training and 200 validation examples with seed 42. Training used 4-bit NF4 weights, LoRA rank 8 and alpha 16, batch size 4, gradient accumulation 4, and one epoch.

## Recorded Colab results

The supplied screenshot shows 50 optimization steps in approximately three minutes. The run had 1,126,400 trainable parameters out of 1,101,174,784 total parameters (0.1023%).

| Step | Training loss | Validation loss |
| --- | ---: | ---: |
| 10 | 1.708874 | 1.590353 |
| 20 | 1.390892 | 1.321460 |
| 30 | 1.158831 | 1.113309 |
| 40 | 1.016328 | 0.988176 |
| 50 | 0.953499 | 0.949030 |

| Generation metric | Score |
| --- | ---: |
| ROUGE-1 | 0.2258 |
| ROUGE-2 | 0.1194 |
| ROUGE-L | 0.1567 |
| BLEU | 0.0025 |

Validation loss decreased by approximately 40.3% between steps 10 and 50. Generation metrics cover ten validation prompts. The run did not include a base-model comparison, so these numbers do not establish an improvement over the base model.

## Follow-up experiment

The modular pipeline in src/ uses a consistent system prompt during training and inference, masks prompt tokens from the training loss, and saves the adapter. It evaluates the base and adapted models on the same validation examples with greedy decoding. The comparison command checks that evaluation settings and examples match.

This follow-up has not been run on a GPU. Its metrics use mean per-example ROUGE F1 and corpus BLEU with 13a tokenization, scaled to 0–1. They should be compared within the new pipeline. The recorded Colab numbers above came from the original script.

## Limitations

The first 1,000 rows may have uneven intent coverage. The dataset contains synthetic examples. Text overlap cannot establish factual correctness or helpfulness. A larger independent test set and human review would strengthen the evaluation.
