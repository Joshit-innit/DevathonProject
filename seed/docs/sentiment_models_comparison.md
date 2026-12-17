# Sentiment models: what we have and which to use

Arjun, updated end of November. Before training a new sentiment model, check this table: most
English sentiment needs are already covered.

| Run ID | Model | Dataset | Val accuracy | GPU hours | Checkpoint | Owner |
|---|---|---|---|---|---|---|
| run-017 | distilbert | SST-2 | 90.5% | 0.54 | s3://acme-ml/checkpoints/run-017/best.pt | Arjun |
| run-031 | bert-base | IMDB | 93.4% | 1.8 | s3://acme-ml/checkpoints/run-031/best.pt | Arjun |
| run-022 | lstm | IMDB | 87.2% | 0.5 | s3://acme-ml/checkpoints/run-022/best.pt | Priya |

## Recommendations
Use BERT-base (run-031) when accuracy matters and DistilBERT (run-017) when latency matters.
The LSTM is only a baseline.

Note: run-035 (Rohan) and run-038 (Meera) were retrains of run-017 and run-022 with identical
settings. Same results, extra GPU time. Reuse the checkpoints above instead.

## Lessons
- DistilBERT on SST-2 overfits after epoch 3 with 2,000 samples: use 3 epochs, early stopping and weight decay 0.01.
- BERT-base on IMDB at max_len 512 and batch 32 runs out of memory on a T4: use max_len 256, batch 16 and fp16.
