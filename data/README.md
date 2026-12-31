# Dataset

The complete Bitext Customer Support LLM Chatbot Training Dataset is stored in bitext_customer_support.csv. The upstream dataset card is included in bitext_dataset_card.md.

The source is https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

The upstream card identifies the license as CDLA-Sharing-1.0. See https://cdla.dev/sharing-1-0/ for the terms.

The CSV contains 26,872 rows. The experiment selects the first 1,000 rows and uses seed 42 to create 800 training and 200 validation examples. The generated JSONL files and manifest are in splits/. The manifest records source row IDs and the CSV checksum.

Run python -m src.data from the project root to regenerate the splits after changing experiment_plan.json.
