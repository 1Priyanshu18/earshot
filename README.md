# Earshot

Earshot listens to a phone call while it is happening and warns you within seconds, if it looks
like a financial scam.

**Demo:** [huggingface.co/spaces/1Priyanshu18/earshot](https://huggingface.co/spaces/1Priyanshu18/earshot)
(upload or record a call, or try one of ten examples).

**Result (TEST, read once):** 92.8% of 1,022 real scam robocalls raise an alert, a median 5 s
into the call, while 2.6% of 889 real normal calls ever alert.

## The problem

Scam calls used to be robocalls: a recorded voice reading a script to thousands of people. They
are now moving to AI voices. With a few seconds of someone's real voice, software can copy it and
make it say anything, so a scam call can sound like your bank, your boss or your son.

A warning after the call is too late, by then the card number or the OTP is gone. So Earshot has
to decide while the call is still going, from only what has been said so far.

## Why two signals

A careful person on the phone asks two questions, and Earshot asks the same two every few
seconds:

1. **What does the caller want?** The intent model (ModernBERT) reads the transcript so far and
   scores how scam-like the words are: a blocked account, a deadline, "verify your card".
2. **Is this even a real person?** The voice model (XLS-R + Nes2Net-X) listens to the last 4 s
   of audio and scores how computer-made the voice sounds.

Neither question is enough alone:
- **Words only:** a cloned voice can open with harmless words, "Hi Mum, it's me, I lost my
  phone." The words look innocent and only the voice is fake.
- **Voice only:** many honest calls use computer voices too, like a bank menu ("press 1 for your
  balance") or a delivery update. A computer voice is not a scam.

So the two scores are fused into one scam score. A fake voice makes a call more suspicious,
scam-like words confirm it, and an alert fires when the fused score crosses a threshold.

## The four cases

| | **Scam intent** | **No scam intent** |
|---|---|---|
| **AI voice** | alert | no alert |
| **Real voice** | alert | no alert |

Each case has examples in the demo; the numbers below are from Example 1 of each.

**1. AI voice with scam intent.** A robocall: "...suspended due to suspicious activity. Someone
ordered an iPhone X from your Amazon account, which will charge you $899... press 1." The voice
model hears a computer voice (AI voice 94%) and the intent model reads a scam script (100%).
Both point the same way, so the alert comes fast, at 3 s: before the first words are even
checked at 5 s, the voice alone tipped it over.

**2. AI voice with no scam intent.** A computer voice reading a news sentence. The voice model
says AI (90%), but the words are harmless (1%), so there is no alert. This is Earshot working by
staying quiet: if an AI voice alone raised an alert, every bank menu would be flagged and people
would learn to ignore the alerts. The fused score ends at 49%, just under the 50% line, so the
voice pushes the call right to the edge but not over.

**3. Real voice with scam intent.** A human-sounding caller: "Hi, this is Alex from Bank of
America calling about your existing credit..." The voice model hears a real person (AI voice
0%), which holds the score down, but the words are a scam script (100%), so the alert still
fires, at 10 s. A real voice does not fool Earshot, a voice-only detector would miss every
human scammer.

**4. Real voice with no scam intent.** A real person reading a news sentence. Both models say
safe (intent 20%, AI voice 0%, fused 27%), so there is no alert.

## When the scam words come late

Most scams start innocently on purpose, to build trust. A voice-cloning scam might go like this:

| Time | What the cloned "son" says | Words look |
|---|---|---|
| 0:05 | "Hi Mum, it's me." | innocent |
| 0:15 | "I lost my phone, this is my new number." | innocent |
| 0:40 | "I'm in a bit of trouble..." | slightly worrying |
| 1:00 | "Please send 50,000 to this account now, don't tell Dad." | scam |

The intent model only gets suspicious at 1:00, once the money request appears. The voice model
can say from the first seconds that the voice is computer-made. In the demo, that shows as the
"AI-sounding voice" line staying high from the start of the chart, while the call sits in case 2.
Once the request comes, the call moves into case 1 and the alert fires. The voice's suspicion is
already in the score, so the alert needs less from the words.

## Voice models

I compared AASIST, AASIST-L and XLS-R 300M + Nes2Net-X, using the official weights and my own
fine-tunes trained on ASVspoof 2019 LA only, with half the training clips sent through the phone
channel. Each model is scored on clean audio and on the same audio after the phone channel.

VAL equal error rate (%), lower is better.

| Model | ASVspoof dev clean | phone | In-the-Wild VAL clean | phone |
|---|---|---|---|---|
| AASIST, official | 0.51 | 0.71 | 39.7 | 43.4 |
| AASIST-L, official | 0.51 | 0.55 | 43.7 | 48.2 |
| AASIST-L, my phone fine-tune (3 epochs) | 0.55 | 0.71 | 42.9 | 46.1 |
| XLS-R + Nes2Net-X, my fine-tune (15 epochs) | 1.01 | 1.25 | 31.0 | 32.6 |
| XLS-R + Nes2Net-X, official | 0.00 | 0.04 | 10.5 | 12.4 |

Take from it:
- ASVspoof alone says little: every model is near perfect on it. In-the-Wild (real deepfakes of
  public figures, never trained on) is where they separate.
- The AASIST models are close to chance on In-the-Wild, with or without phone fine-tuning.
  XLS-R generalises much better, and the phone line costs it only about 2 points.
- On my ~30 GPU-hour budget my XLS-R fine-tune stays well behind the official checkpoint, which
  was trained much longer and with RawBoost augmentation. So the live pipeline uses the official
  XLS-R + Nes2Net-X (my runs measure how much that choice matters).

## Intent models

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
rates use a 0.5 threshold; the live alert threshold is chosen on VAL.

| Model | AUROC | Robocalls flagged | Normal calls flagged |
|---|---|---|---|
| TF-IDF + LR | 0.88 / 0.92 / 0.87 | 53 / 61 / 44% | 2 / 3 / 6% |
| DistilBERT | 0.98 / 0.97 / 0.99 | 93 / 99 / 97% | 7 / 11 / 12% |
| ModernBERT-base | 0.999 / 1.000 / 1.000 | 87 / 97 / 93% | 0 / 0 / 0% |

On the synthetic VAL sets every model scores 1.000, so they are reported separately and say
little on their own.

Take from it:
- My first try trained on the casual-chat BothBosu set alone. Its normal calls never mention
  banks or accounts, so the models learned "business talk = scam": DistilBERT flagged 97% of
  real normal calls. Adding the legitimate business calls fixed that.
- TF-IDF cannot tell a scam from an ordinary business call by word counts alone and misses about
  half the robocalls. The transformers can, and ModernBERT already separates the two after a
  quarter of the call, with no false alarms on 600 normal calls.
- The live pipeline uses ModernBERT. It takes about 1 s per check, well inside
  the ~5 s between intent updates.

## Live detection

Each call is replayed as if it were happening now. Every second, the voice model scores the last
4 s of audio after the phone channel, every 5 s, ModernBERT scores the transcript so far. The
voice feature is the mean of all voice scores so far, because a single 4 s window is noisy. A
logistic regression on [voice, intent logit] gives the fused score, and an alert fires the first
second it crosses a threshold. Weights and threshold were fitted on VAL, with the threshold set
so that at most 5% of VAL normal calls ever alert, then locked and applied to TEST once.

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

Take from it:
- The VAL threshold held: 2.6% of TEST normal calls alert against a 5% target.
- The XLS-R ranking holds on TEST: it is the only model that is not near chance on
  real-world deepfakes.

Limitations:
- Before the first words are checked at 5 s, the intent score is ModernBERT's score for an empty
  transcript, 0.92. That sits just under the threshold, so in the first 5 s a strongly AI voice
  alone can tip the call over: 128 of 1,022 TEST robocalls (and 6 of 889 normal calls) alerted
  before 5 s this way. The time-to-alert median is still set by the 5 s intent check.
- ModernBERT reads at most 512 tokens, so late in a long call it sees only the start.

## Demo

The [Space](https://huggingface.co/spaces/1Priyanshu18/earshot) replays a recording through the
same code as the evaluation (`src/earshot/demo.py` calls `stream.py`), with the weights and
threshold locked on VAL (`results/fusion.yaml`). Whisper runs on CPU, the voice and intent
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