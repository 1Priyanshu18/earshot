# Earshot

Live detection of financial scam calls. While a call is happening, Earshot scores two things
every few seconds: is the voice synthetic, and does the conversation so far look like a scam.
The two scores are fused into one financial-scam score that raises an alert within seconds.

**Headline:** time to first alert on real scam calls, and the false-alarm rate on real normal
calls, measured by replaying calls as a live stream through a phone channel (8 kHz, G.711).

**Demo:** [huggingface.co/spaces/1Priyanshu18/earshot](https://huggingface.co/spaces/1Priyanshu18/earshot)
(upload or record a call, or try one of three real robocalls).

**Result (TEST, read once):** 92.8% of 1,022 real robocalls raise an alert, a median 5 s into
the call, while 2.6% of 889 real normal calls ever alert.

## Voice models (Phase 2)

I compared AASIST, AASIST-L and XLS-R 300M + Nes2Net-X, using the official weights and my own
fine-tunes trained on ASVspoof 2019 LA only, with half the training clips sent through the phone
channel. Each model is scored on clean audio and on the same audio after the phone channel.

VAL equal error rate (%), lower is better. TEST numbers are in Phase 4 below.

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

## Live detection (Phase 4)

Each call is replayed as if it were happening now. Every second, the voice model scores the last
4 s of audio after the phone channel; every 5 s, ModernBERT scores the transcript so far. The
voice feature is the mean of all voice scores so far, because a single 4 s window is noisy. A
logistic regression on [voice, intent logit] gives the fused score, and an alert fires the first
second it crosses a threshold. Weights and threshold were fitted on VAL, with the threshold set
so that at most 5% of VAL normal calls ever alert, then locked and applied to TEST once.

CallCenterEN calls are text only, so their voice track is one In-the-Wild human speaker's real
clips (phone channel) played back to back.

TEST, 1,022 robocalls vs 889 normal calls:

| Alert on | Scams caught | Median time to alert | Normal calls alerted |
|---|---|---|---|
| Intent only | 92.4% | 5 s | 3.1% |
| Voice only | 51.6% | 1 s | 3.1% |
| **Fusion (live)** | **92.8%** | **5 s** | **2.6%** |
| Fusion + voice x intent term | 92.7% | 5 s | 1.7% |

On VAL the same rows were 91.5%, 68.9%, 91.8% and 91.8% caught. Requiring two alerting seconds
in a row did not help on VAL, so the live rule is one second.

![A TEST robocall replayed live](results/stream_example_test.png)

The call in the figure is the TEST robocall of median length, not hand-picked.

Voice models on TEST, equal error rate (%), clean / phone:

| Model | ASVspoof eval | In-the-Wild TEST |
|---|---|---|
| AASIST, official | 0.86 / 0.95 | 44.7 / 48.3 |
| AASIST-L, official | 0.99 / 1.13 | 45.1 / 51.2 |
| AASIST-L, my phone fine-tune | 1.26 / 1.17 | 44.2 / 48.3 |
| XLS-R + Nes2Net-X, my fine-tune | 1.19 / 1.25 | 36.4 / 36.2 |
| XLS-R + Nes2Net-X, official | 0.14 / 0.16 | 7.7 / 10.0 |

Intent models on TEST (AUROC at 25 / 50 / 100% of each call): TF-IDF 0.90 / 0.90 / 0.86,
DistilBERT 0.98 / 0.97 / 0.98, ModernBERT 0.999 / 1.000 / 0.997.

What I take from it:
- The VAL threshold held: 2.6% of TEST normal calls alert against a 5% target.
- Intent does almost all the work. Fusion adds less than a point over intent alone; the voice
  score alone catches only about half the robocalls at this false-alarm rate, and fewer than on
  VAL, so it is the weaker and less stable signal.
- The XLS-R ranking from Phase 2 holds on TEST: it is the only model that is not near chance on
  real-world deepfakes.

Limitations:
- No alert can come before 5 s. The first intent check sees an empty transcript, which ModernBERT
  scores 0.92, just under the threshold; the first real check is at 5 s.
- ModernBERT reads at most 512 tokens, so late in a long call it sees only the start.
- Robocalls are recorded monologues and normal calls are conversations, so part of the gap is
  style, as in Phase 3.
- Normal calls borrow their voice from In-the-Wild speakers, not from the callers themselves.
- The voice branch is there for voice-cloning scams, where the words can sound harmless and only
  the voice gives it away. No public labelled set of such calls exists, so that case is untested:
  on the robocalls I have, the scripts already give the scam away and voice adds little.

## Demo (Phase 5)

The [Space](https://huggingface.co/spaces/1Priyanshu18/earshot) replays a recording through the
same code as the evaluation (`src/earshot/demo.py` calls `stream.py`), with the weights and
threshold locked on VAL (`results/fusion.yaml`). Whisper runs on CPU; the voice and intent
models run on a shared ZeroGPU slot. Only the first 60 s of a recording are used. The fine-tuned
intent model is public at
[1Priyanshu18/earshot-intent-modernbert](https://huggingface.co/1Priyanshu18/earshot-intent-modernbert).

The result shows three scores next to the verdict:
- **Scam intent score:** ModernBERT's probability for the transcript so far.
- **AI voice score:** the voice score turned into a probability by a one-variable logistic fit
  on In-the-Wild VAL clips (phone channel). 50% sits at a voice score of -2.59.
- **Fused scam score:** the fused score rescaled so the locked alert threshold (0.963) sits at
  50%. It is the same decision, made easier to read: above 50% means "potential scam".

The chart shows that scam risk over the call, with a red "potential scam" and a green "looks
safe" zone, and below it the two signals behind it.

The examples illustrate the four cases: AI or real voice, with or without scam intent. The scam
cases are TEST robocalls of up to 60 s; the no-scam cases are ASVspoof 2019 TEST clips (ODC-By)
of read news sentences, 6 s or longer. Robocalls have no voice labels, so their case comes from
the model's own reading. The picks follow a fixed rule: rank by call length (robocalls) or voice
score (ASVspoof), start at fixed quantiles, and take the nearest clip whose readings match its
case clearly. That means an AI voice score of at least 80% or at most 20%, scam intent of at
least 80% (scam) or under 50% (no scam), the matching verdict, and no caller announcing itself
as a bot. So the examples show the cases; the TEST tables show how often the model gets them
right. Two things came up while picking:
- One robocall that says "I am an artificial intelligent notification bot" reads as a real
  voice (1% AI). Good synthetic voices can fool the voice model.
- On short read news sentences, which are not calls, the intent model often gives high scam
  scores: 5 of 11 candidates scored above 50%. It was trained on call dialogues.

The Space has no CallCenterEN content.

Score files are in `results/`; every run writes its config, seed and git SHA. CallCenterEN
transcripts are CC BY-NC, so only scores and call IDs are committed, never text.
