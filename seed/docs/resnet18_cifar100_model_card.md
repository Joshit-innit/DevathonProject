# ResNet18 CIFAR-100 baseline — model card

Our standard CIFAR-100 image classifier. Use this checkpoint as the starting point for any new
CIFAR-100 experiment instead of training ResNet18 from scratch again.

## Details
- Model name: ResNet18 CIFAR-100 baseline
- Run ID: run-006
- Task: image classification
- Architecture: resnet18
- Dataset: CIFAR-100 (standard train/test split)
- Optimizer: Adam
- Learning rate: 3e-4
- Batch size: 128
- Epochs: 30
- GPU: 1x T4
- GPU hours: 2.4
- Checkpoint: s3://acme-ml/checkpoints/run-006/best.pt
- Owner: Arjun
- Date: 2026-11-06
- Status: success

## Results
- Val accuracy: 68.9%
- Val loss: 1.31

## What went wrong on the way
Our first attempts (run-001 and run-009, and later Priya's run-005 and Rohan's run-016) all diverged:
the loss became NaN within the first 4 to 7 epochs.
- Symptom: loss became NaN around epoch 5
- Root cause: Adam learning rate of 1e-3 or higher, with no warmup, makes the gradients explode on ResNet18
- Fix: learning rate 3e-4, gradient clipping at 1.0 and a 500-step warmup

## Notes
Augmentation: random crop + horizontal flip. Normalization uses the CIFAR-100 mean/std.
For better accuracy see the ResNet34 run (run-021) and EfficientNet-B0 (run-028).
