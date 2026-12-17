# Training ViT-B/16 on a T4 without running out of memory

Meera, notes from November. Three of us hit the same CUDA out of memory error training ViT-B/16
on the 16 GB T4s (run-002, run-007, run-014) before the setup below worked.

## What works
- Model name: ViT-B/16 CIFAR-10 (fp16)
- Run ID: run-019
- Architecture: vit-b16
- Dataset: CIFAR-10
- Optimizer: AdamW
- Learning rate: 3e-4
- Batch size: 64
- Epochs: 20
- GPU: 1x T4
- GPU hours: 6.0
- Checkpoint: s3://acme-ml/checkpoints/run-019/best.pt
- Owner: Meera
- Val accuracy: 91.2%

## The problem
- Symptom: CUDA out of memory when allocating 1.50 GiB at batch size 256
- Root cause: batch 256 (and even 128) in fp32 does not fit a 16 GB T4 for ViT-B/16
- Fix: batch size 64 with gradient accumulation x4 and fp16 mixed precision (peaks at about 11 GB)

The same recipe worked on CIFAR-100 (run-034, 80.3% val accuracy). If you need a bigger effective
batch, raise gradient accumulation, not the batch size.
