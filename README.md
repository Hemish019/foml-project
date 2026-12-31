# TinyLlama customer support fine-tuning

This project studies how a compact chat model responds to customer support instructions after training with 4-bit quantization and LoRA. It includes a modular experiment pipeline, the Bitext dataset, the original Colab results, and an IEEE conference report.

## Project structure

~~~text
.
├── experiment_plan.json          Shared experiment settings
├── requirements.txt              Python dependencies
├── fine_tuning.py                Original Colab workflow
├── data/
│   ├── bitext_customer_support.csv
│   ├── bitext_dataset_card.md
│   └── splits/                   Train and validation JSONL plus manifest
├── src/
│   ├── config.py                 Shared paths and settings
│   ├── data.py                   Reproducible data preparation
│   ├── prompts.py                Prompt formatting and label masking
│   ├── model.py                  Model and adapter loading
│   ├── train.py                  LoRA training and adapter saving
│   ├── evaluate.py               Base or adapter evaluation
│   ├── metrics.py                ROUGE and BLEU scoring
│   ├── compare.py                Matched evaluation comparison
│   └── inference.py              Generate a support reply
├── results/                      Recorded results and project report
├── literature/                   References and reading list
├── report/                       IEEE LaTeX source, figure, and PDF
├── submission/                   Conference report and slides
└── tests/                        Offline pipeline checks
~~~

## Set up

Use Python 3.10 or later. Run the commands from the project root.

~~~bash
python -m pip install -r requirements.txt
python -m src.data
~~~

Training and default evaluation use an NVIDIA CUDA GPU with 4-bit bitsandbytes loading. Google Colab with a GPU runtime is a suitable option. Upload the project folder to Colab or Google Drive and set the notebook working directory to the project root before running the commands. Model downloads require internet access.
In Google Colab change runtime to T4 to run.

## Run the comparison

The experiment uses the settings in experiment_plan.json. Train the adapter, then evaluate the base model and adapter on the same validation rows.

~~~bash
python -m src.train --output runs/tinyllama_lora
python -m src.evaluate --output results/base.json
python -m src.evaluate --adapter runs/tinyllama_lora/adapter --output results/lora.json
python -m src.compare
~~~

For a shorter evaluation, pass the same limit to both evaluation commands.

~~~bash
python -m src.evaluate --limit 10 --output results/base.json
python -m src.evaluate --limit 10 --adapter runs/tinyllama_lora/adapter --output results/lora.json
python -m src.compare
~~~

The comparison checks that the examples, model ID, decoding settings and metric definitions match. Each evaluation JSON includes the generated replies and references. The comparison CSV reports the base score, adapter score and their difference.

For CPU evaluation, add --full-precision to both evaluation commands. This requires enough memory for the full model and can be slow.

## Generate a reply

~~~bash
python -m src.inference --adapter runs/tinyllama_lora/adapter --prompt "How can I return an order?"
~~~

## Existing results

The original Colab run completed 50 steps over one epoch. Validation loss fell from 1.590353 at step 10 to 0.949030 at step 50. The ten-prompt evaluation reported ROUGE-1 0.2258, ROUGE-2 0.1194, ROUGE-L 0.1567 and BLEU 0.0025.

The original scores are transcribed in results/loss_checkpoints.csv and results/generation_metrics.csv. See results/project_report.md for the report and limitations. The original run has no base-model comparison or supplied adapter checkpoint.

The modular pipeline is a follow-up experiment. It uses a consistent prompt during training and generation and masks prompt tokens from the training loss. Its ROUGE scores are mean per-example F1 values and its BLEU score uses corpus 13a tokenization on a 0–1 scale. Run both models through this pipeline before interpreting a difference. The new GPU experiment has yet to be run.

## Report and slides

The IEEE conference report is in report/TinyLlama_Conference_Report.pdf. Its editable source is report/main.tex. The submission folder contains copies of the report and the 10-slide presentation.

To regenerate the loss figure and compile the report, run

~~~bash
python report/plot_loss.py
cd report
tectonic main.tex
mv main.pdf TinyLlama_Conference_Report.pdf
~~~

The report currently documents the original Colab run. Update its tables and text after completing a new experiment.

## Offline checks

~~~bash
python -m unittest discover -s tests -v
~~~

## Dataset attribution

The dataset comes from [Bitext on Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). The upstream card identifies CDLA-Sharing-1.0 as its license. The included card and [license text](https://cdla.dev/sharing-1-0/) provide the terms.

CSV SHA-256

~~~text
6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434
~~~
