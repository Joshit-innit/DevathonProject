# How we train models on Colab (team guide)

Priya, last updated December. Read this before your first training run.

## Before you train anything
1. Run a RunMemory check with your model, dataset and settings. If someone already trained it,
   reuse their checkpoint from s3://acme-ml/checkpoints/ instead of spending GPU time again.
2. Put %%runlog at the top of your training cell so the run and its lessons are saved for everyone.

## T4 rules of thumb
- 16 GB of memory: ViT-B/16 needs batch 64 with fp16 (see Meera's notes); BERT-base needs max_len 256.
- Always normalize images with the dataset mean/std. Raw 0-255 pixels made two CNN runs on CIFAR-10 learn nothing.
- Use gradient clipping at 1.0 for anything trained with Adam at learning rate 1e-3 or above.

## Who to ask
Arjun for vision baselines, Meera for transformers and memory issues, Rohan for Indian-language NLP,
Priya for tabular models and the churn pipeline.
