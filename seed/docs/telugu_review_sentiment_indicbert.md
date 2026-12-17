# Telugu product review sentiment (IndicBERT) — model card

Classifies Telugu product reviews from our marketplace into positive, neutral and negative.
Handles Telugu script and common Telugu-English code-mixing.

- Model name: Telugu review sentiment v1
- Task: sentiment classification (Telugu)
- Architecture: IndicBERT
- Fine-tuned from: ai4bharat/indic-bert
- Dataset: telugu-reviews (internal, 42,000 labelled reviews, 80/10/10 split)
- Optimizer: AdamW
- Learning rate: 3e-5
- Batch size: 32
- Epochs: 4
- GPU: 1x T4
- GPU hours: 3.5
- Checkpoint: hf://acme-ml/indicbert-telugu-reviews-v1
- Owner: Rohan
- Date: 2026-12-02
- Status: success

## Results
- Val accuracy: 84.2%
- F1: 0.83

## Notes
Weak on sarcasm and on reviews written fully in English letters (Romanized Telugu).
For Hindi reviews, nobody has trained a model yet. MuRIL is the suggested starting point.
