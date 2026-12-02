# ZeroLM

**English** | [中文](README.zh-CN.md)

[![tests](https://github.com/warter666/ZeroLM/actions/workflows/tests.yml/badge.svg)](https://github.com/warter666/ZeroLM/actions/workflows/tests.yml)

A small Chinese language model written from scratch: tokenizer, Transformer, optimizer,
training loop and sampling are all implemented by hand, without reaching for ready-made
wrappers such as `nn.Transformer` / `torch.optim.AdamW` / `cross_entropy`.
The corpus is the Chinese version of TinyStories (2M short stories). Three epochs finish
in 2 h 10 min on a single RTX 4060, reaching a best validation loss of **2.1004**
(0.512 bits/byte), and the model generates coherent Chinese stories from any prefix.

> The starting point is the component breakdown of
> [Stanford CS336 Assignment 1](https://stanford-cs336.github.io/), but the goal goes beyond
> the assignment: run the whole pipeline — data processing → tokenization → pre-training →
> inference optimization → sampling analysis — end to end, and leave a measured record behind.

## Implementation

- **Byte-level BPE**: word-type frequency counting, incremental pair merging, tie-break
  rules; 10,000-token vocabulary, 5.96 bytes/token, lossless roundtrip
- **Transformer**: RoPE (precomputed cos/sin tables), RMSNorm, SwiGLU three-matrix gated
  feed-forward, causal MHA, pre-norm blocks
- **Optimization**: numerically stable cross_entropy, AdamW (decoupled weight decay),
  warmup + cosine, gradient clipping
- **Training**: random batch sampling, bf16 autocast, SDPA, `torch.compile`, resumable
  checkpoints, csv logging, peak memory tracking
- **Inference**: temperature / top-k / top-p sampling plus a **KV cache**
  (see [notes/kv_cache.md](notes/kv_cache.md))

Per-module breakdown and parameter accounting are in
[notes/implementation.md](notes/implementation.md); **72 tests**.

## Model

| Hyperparameter | Value |
| --------------- | ------------------------------------------- |
| vocab size | 10000 |
| context length | 256 |
| d_model / heads | 512 / 16 |
| layers | 4 |
| d_ff | 1344 |
| RoPE theta | 10000 |
| parameters | **22.70M** (17.58M with `--tie-embeddings`) |

## Quick start

```bash
uv sync                                  # dependencies + local package
uv run pytest tests/ -q                  # 72 tests, CPU only

uv run python scripts/download_data.py    # download Chinese TinyStories
uv run python scripts/train_tokenizer.py  # train BPE (10k vocabulary)
uv run python scripts/prepare_data.py     # encode the full corpus to .npy (multiprocess, resumable)

uv run python -m zerolm.run_training --experiment-name first \
  --train-data data/zh_train.npy --valid-data data/zh_valid.npy \
  --vocab-size 10000 --sdpa --compile --device cuda

uv run python scripts/generate.py --run-dir experiments/first --prompt "从前"
```

Training artifacts land in `experiments/<name>/` (metrics.csv / config.json / checkpoint,
not committed). `scripts/plot_loss.py` draws the curves, `scripts/report.py` summarizes
metrics, and `scripts/sampling_experiment.py` sweeps the sampling knobs.

## Results

| Metric | Value |
| ---------------------- | ------------------------------------------------------------------------------- |
| best validation loss | **2.1004** @ step 90,000 |
| final validation loss | 2.1320 @ step 93,000 |
| training scale | 3 epochs / 93,000 steps / 761.9M tokens (254.1M unique tokens × 3) |
| single-GPU time | 130 minutes (RTX 4060 Laptop 8GB, 83 ms/step) |
| bytes per token | 5.96 (10,000-token vocabulary) |
| encoding cost per byte | 0.5121 bit/byte (see [notes/training.md](notes/training.md) for the definition) |

![loss and learning rate](figures/zh-3ep.png)

Top: train (thin raw, thick EMA) and valid (dotted, best marked); bottom: cosine learning
rate. There is no divergence; for the first two epochs valid stays below train, so capacity
is not exhausted. Over the last 6 evals valid climbs back from 2.1004 to about 2.13, rising
four times in a row — the signal that the 3-epoch budget is spent, although at roughly 1.5%
it is not yet clear overfitting.

Generation sample (`temperature=0.8, top_p=0.95`, prefix 「从前」):

```text
从前，有一只懒猫，名叫胡须。胡须喜欢玩他的球。有一天，他去公园玩球。但当他到达那里时，
他看到了一些奇怪的事情。球开始腐烂。胡须去找他的朋友，一只名叫 Tweetie 的小鸟……
胡须很伤心，但他了解到他应该听妈妈的话，不要玩腐烂的东西。<|endoftext|>
```

## Further experiments

The landing page carries conclusions only; derivations and data live in notes:

| Document | Content |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [notes/implementation.md](notes/implementation.md) | module layout, parameter accounting, per-step cost, data scale, BPE sampling strategy |
| [notes/training.md](notes/training.md) | training recipe, the bits/byte definition, multi-epoch and overfitting criteria, resume pitfalls |
| [notes/sampling.md](notes/sampling.md) | temperature / top-k / top-p sweep: candidate-count variance as evidence for "fixed vs adaptive" |
| [notes/kv_cache.md](notes/kv_cache.md) | KV cache mechanics, its two preconditions, equivalence tests, measured speedups |

Three conclusions worth calling out:

- **Sampling**: the candidate count for top-k has a standard deviation of exactly zero
  (the count is fixed), while top-p at a single setting ranges from ±1.1 to ±756 (the count
  is adaptive); temperature is the only knob that breaks the model — from `t=1.6` the EOS
  hit rate collapses.
- **KV cache**: correctness is pinned by "both paths emit token-identical output" (including
  the order in which the sampling path consumes RNG). Measured **CPU 3.85× (B=1) /
  8.33× (B=5)**; on GPU only **0.92×–1.20×**, and **conditional on compiling**. A profiler
  run explains why: per step **16.0 ms of CPU dispatch against 1.32 ms of actual GPU
  compute**, with GPU utilization averaging **18.6%** during generation — the cache can only
  reclaim part of that 1.32 ms, capping the theoretical gain at 1.05×. The dominant GPU lever
  is `torch.compile` (**3.1×** overall), which is a different layer of optimization from the
  cache.
- **tie-embeddings ablation** (same seed, same 3 epochs, only `--tie-embeddings` flipped):
  parameters 22.70M → 17.58M while best valid improves from **2.1004 to 2.0438**, bits/byte
  0.5121 → 0.4982, and ms/step 83 → 81. With the model still underfitting, the regularization
  from sharing embeddings outweighs losing 5.1M parameters. See `figures/tie_ablation.png`.

## License

The code is MIT ([LICENSE](LICENSE)). The corpus is
[TinyStories-Zh-2M](https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M) (MIT).

## Acknowledgements

[Stanford CS336](https://stanford-cs336.github.io/) Assignment 1 (component breakdown and
test baselines), Karpathy's [minbpe](https://github.com/karpathy/minbpe) (BPE implementation
ideas) and [nanoGPT](https://github.com/karpathy/nanoGPT) (pre-norm + RoPE structure and
training recipe), and [TinyStories](https://arxiv.org/abs/2305.07759) (corpus and
feasibility results).