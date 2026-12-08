# Earshot

Live detection of financial scam calls. While a call is happening, Earshot scores two things
every few seconds: is the voice synthetic, and does the conversation so far look like a scam.
The two scores are fused into one financial-scam score that raises an alert within seconds.

**Headline:** time to first alert on real scam calls, and the false-alarm rate on real normal
calls, measured by replaying calls as a live stream through a phone channel (8 kHz, G.711).

Status: Phases 2 (voice) and 3 (ASR + intent) done; Phase 4 (fusion + live evaluation) next.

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

## Intent models (Phase 3)

The intent branch reads the transcript of the call so far and scores how scam-like it is.
Real scam calls are the FTC robocall recordings, transcribed with faster-whisper small after the
phone channel. Real normal calls are CallCenterEN transcripts (customer service and insurance),
cut at 3 minutes. Both are replayed by word timestamps, so a model at "25%" sees only what had
been said a quarter of the way into the call.

The models are trained only on synthetic dialogues: BothBosu scam vs casual conversations, and
BothBosu multi-agent scams vs legitimate business calls (appointments, deliveries, insurance,
wrong numbers). Each training dialogue is also used cut to its first 25% and 50%. I compared a
TF-IDF + logistic regression baseline, DistilBERT and ModernBERT-base (3 epochs each, trained
on a Kaggle T4).

Real calls, VAL (331 robocalls vs 600 normal calls), at 25 / 50 / 100% of each call. Flag
rates use a 0.5 threshold; the live alert threshold is chosen on VAL in Phase 4.

| Model | AUROC | Robocalls flagged | Normal calls flagged |
|---|---|---|---|
| TF-IDF + LR | 0.88 / 0.92 / 0.87 | 53 / 61 / 44% | 2 / 3 / 6% |
| DistilBERT | 0.98 / 0.97 / 0.99 | 93 / 99 / 97% | 7 / 11 / 12% |
| ModernBERT-base | 0.999 / 1.000 / 1.000 | 87 / 97 / 93% | 0 / 0 / 0% |

On the synthetic VAL sets every model scores 1.000, so they are reported separately and say
little on their own.

What I take from it:
- My first try trained on the casual-chat BothBosu set alone. Its normal calls never mention
  banks or accounts, so the models learned "business talk = scam": DistilBERT flagged 97% of
  real normal calls. Adding the legitimate business calls fixed that.
- TF-IDF cannot tell a scam from an ordinary business call by word counts alone and misses about
  half the robocalls. The transformers can, and ModernBERT already separates the two after a
  quarter of the call, with no false alarms on 600 normal calls.
- The live pipeline uses ModernBERT. On a laptop CPU it takes about 1 s per check, well inside
  the ~5 s between intent updates.
- The real-call numbers are an upper bound: robocalls are short recorded monologues and normal
  calls are two-way conversations, so part of what separates them is style, not intent.

Score files are in `results/`; every run writes its config, seed and git SHA. CallCenterEN
transcripts are CC BY-NC, so only scores and call IDs are committed, never text.
