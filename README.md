<div align="center">

# TRAINLENS

### Training Systems Lab

[![CI](https://github.com/ziyiyang2000/trainlens/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/trainlens/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the lab →](https://ziyiyang2000.github.io/trainlens/)**

**Look inside the training loop used for large models — at teaching scale, in the browser.** Trainlens focuses on AdamW moments, warmup + cosine schedules, gradient accumulation, grad clipping, loss scaling, LoRA adapters and checkpoint/resume, rather than another chat demo.

</div>

![Trainlens lab](docs/training.png)

> Trainlens is a **teaching-scale** training-systems demo on a tiny toy vocabulary. It is **not** a production trainer and does not claim multi-GPU / megatron-scale throughput.

## Highlights

- **AdamW** with live mean |m| / |v| bars for each trainable tensor.
- **Warmup + cosine** learning-rate schedule plotted next to loss.
- **Gradient accumulation** to simulate larger batches.
- **Global-norm clipping** with reported pre-clip norms.
- **Loss scaling** that backs off when gradients become non-finite (FP16-style teaching model).
- **LoRA** adapters on frozen base projections — trainable param count stays much smaller than total.
- **Checkpoint / resume** of params + Adam state + scaler.
- Distinct from Tensoria: Tensoria is a tensor-engine + GPT training lab; Trainlens is about **training systems mechanics**.

## Develop

```bash
npm ci
npm test
npm run dev
```
