# Data provenance

- `scenarios.jsonl`: independent deterministic synthetic fixtures; no real customer information. Rebuild with `python harness.py`.
- `bitext-retail.csv.gz`: compressed, lossless copy of the complete 44,884-row Bitext Retail (eCommerce) Tagged Training Dataset for LLM-based Virtual Assistants, 46 intents. Publisher describes it as hybrid synthetic. [Original dataset](https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset), [CDLA-Sharing 1.0 license](https://cdla.dev/sharing-1-0/). Attribution: Bitext. Original decompressed CSV SHA-256: `13a988266fed4e2b2c1ff947a89ef220ce09b5b13ac83c4a1496c0d7b81e8127`. Use and redistribute the Bitext data under its original license; no additional restrictions. No Kim customer data.
