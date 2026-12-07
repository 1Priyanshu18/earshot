# Earshot

Live detection of financial scam calls. While a call is happening, Earshot scores two things
every few seconds: is the voice synthetic, and does the conversation so far look like a scam.
The two scores are fused into one financial-scam score that raises an alert within seconds.

**Headline:** time to first alert on real scam calls, and the false-alarm rate on real normal
calls, measured by replaying calls as a live stream through a phone channel (8 kHz, G.711).

Status: Phase 2 (voice models) done; Phase 3 (ASR + intent) next.

## Voice models (Phase 2)

I compared AASIST, AASIST-L and XLS-R 300M + Nes2Net-X, using the official weights and my own
fine-tunes trained on ASVspoof 2019 LA only, with half the training clips sent through the phone
channel. Each model is scored on clean audio and on the same audio after the phone channel.

VAL equal error rate (%), lower is better. TEST is held back until Phase 4.

| Model | ASVspoof dev clean | phone | In-the-Wild VAL clean | phone |
|---|---|---|---|---|
| AASIST, official | 0.51 | 0.71 | 39.7 | 43.4 |
| AASIST-L, official | 0.51 | 0.55 | 43.7 | 48.2 |
| AASIST-L, my phone fine-tune (3 epochs) | 0.55 | 0.71 | 42.9 | 46.1 |
| XLS-R + Nes2Net-X, my fine-tune (15 epochs) | 1.01 | 1.25 | 31.0 | 32.6 |
| XLS-R + Nes2Net-X, official | 0.00 | 0.04 | 10.5 | 12.4 |

What I take from it:
- ASVspoof alone says little: every model is near perfect on it. In-the-Wild (real deepfakes of
  public figures, never trained on) is where they separate.
- The AASIST models are close to chance on In-the-Wild, with or without phone fine-tuning.
  XLS-R generalises much better, and the phone line costs it only about 2 points.
- On my ~30 GPU-hour budget my XLS-R fine-tune stays well behind the official checkpoint, which
  was trained much longer and with RawBoost augmentation. So the live pipeline uses the official
  XLS-R + Nes2Net-X; my runs measure how much that choice matters.
- The official checkpoint chose its epoch on ASVspoof dev, which is my VAL, so its ASVspoof
  number is optimistic. In-the-Wild is the fair comparison.

Score files are in `results/`; every run writes its config, seed and git SHA.
