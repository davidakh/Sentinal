---
license: cc-by-sa-4.0
library_name: pytorch
pipeline_tag: text-classification
language:
- en
tags:
- terminal
- ci
- logs
- anomaly-detection
- byte-level
- on-device
datasets:
- nvidia/Nemotron-Terminal-Corpus
- AlienKevin/SWE-ZERO-12M-trajectories
---

# Sentinal

Sentinal is a tiny model that watches a long-running terminal command and tells you if it is **Healthy**, **Failing**, or **Stuck**, plus a rough **ETA**.

It reads the last 1,024 bytes of output and three timing numbers. It is a 5.2M-parameter byte-level transformer, small enough to check every running terminal pane every second on a laptop.

## Quick start

```bash
pip install torch safetensors huggingface_hub
git clone https://huggingface.co/YOUR_HF_USERNAME/sentinal
cd sentinal
python example.py
```

```python
from sentinal import Sentinal, check

model = Sentinal.from_pretrained(".")
print(check(model, output="error: linker `cc` not found\n", elapsed=120, span=30, gap=2))
```

## Inputs and outputs

| Name | Shape | Meaning |
|---|---|---|
| `text` | int32 [B, 1024] | Last 1,024 UTF-8 bytes of output, left padded with 0 |
| `elapsed` | float [B] | Seconds since the command started |
| `span` | float [B] | Seconds covered by the recent output |
| `gap` | float [B] | Seconds since the last new output |
| `probs` | float [B, 3] | Probabilities for healthy, failing, stuck |
| `eta_seconds` | float [B] | Estimated seconds left |

Labels describe the **current** state, not the final result. Failing means an error has shown up. Stuck was trained as "silent for 5+ minutes", so only trust Stuck when `gap` is 300 or more.

## Results

Test set = repositories never seen in training.

| | Sentinal | Baseline |
|---|---|---|
| Failing caught at the keyword search's false-alarm rate (8.6%) | **85.7%** | keyword search 73.2% |
| Failing caught at ~1% false alarms | 63% | n/a |
| AUROC failing / stuck | 0.960 / 0.9985 | n/a |
| Stuck: silence ≥ 5 min AND Sentinal agrees, false alarms | **0.48%** (100% caught) | silence rule alone 0.72% |
| ETA within 2x of the truth (healthy jobs) | **41%** (median 2.55x off) | 20-21% (median 5.6-6.1x off) |

Speed: about 10.5 ms per check on an Apple M2 Max Neural Engine.

## Architecture

- Byte vocabulary (256 bytes + padding), learned position embeddings, 1,024-byte window
- 6 transformer blocks, width 256, 4 heads, MLP 1,024, pre-LayerNorm
- Mean pool plus last position, plus a projection of log(1 + elapsed, span, gap)
- Two heads: 3-way classifier and log-ETA regressor

## Training

1. **Pretraining** (masked bytes, 26k steps) on 6.5M terminal windows built from agent trajectories in [Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) and [SWE-ZERO-12M](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories).
2. **Fine-tuning** (40k steps) on windows cut from about 140k GitHub Actions runs in [GHALogs](https://zenodo.org/records/10154920). Labels come from each run's result and timestamps. Split by repository: 90% train, 5% val, 5% test.

Trained with MLX on a MacBook Pro (M2 Max).

## Limits

- Trained on CI build logs and agent terminal sessions. Works best on builds, tests, and installs. Interactive programs and full-screen TUIs are out of scope.
- Only about 23 stuck jobs in the test set, so treat the stuck numbers as promising, not proven.
- ETA is rough. Show it as a range, for example eta/2 to eta×2.
- Stuck is partly defined by silence. The claim is that Sentinal cuts the silence rule's false alarms, not that it finds stuck jobs on its own.
- Output can contain secrets. Sentinal runs locally and sends nothing anywhere, but keep that in mind if you log its inputs.

## License and data credits

The weights are released under **CC BY-SA 4.0**, because the fine-tuning data (GHALogs) is CC BY-SA 4.0.

- GHALogs: Moriconi et al., "GHALogs: Large-scale dataset of GitHub Actions runs", MSR 2025. CC BY-SA 4.0.
- Nemotron-Terminal-Corpus: NVIDIA. CC BY 4.0.
- SWE-ZERO-12M trajectories. Apache 2.0.

## Author

David Akhmedbayev ([davidakh.com](https://akhmedbayev.com), GitHub [@davidakh](https://github.com/davidakh))
