# Earshot

Live detection of financial scam calls. While a call is happening, Earshot scores two things
every few seconds: is the voice synthetic, and does the conversation so far look like a scam.
The two scores are fused into one financial-scam score that raises an alert within seconds.

**Headline:** time to first alert on real scam calls, and the false-alarm rate on real normal
calls, measured by replaying calls as a live stream through a phone channel (8 kHz, G.711).

Status: Phase 1 (data). See `FEATURE_TRACKER.md`.
