import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SPEAKER = re.compile(r"\b(Person [AB]|caller|receiver|Suspect|Innocent):\s*")
# CallCenterEN redacts names, amounts etc. as [PERSON_NAME]; only normal calls have them
REDACTED = re.compile(r"\$?\[[A-Z_]+\]")


def strip_speakers(text):
    """Synthetic dialogues label each turn; real transcripts have no speaker labels."""
    return " ".join(SPEAKER.sub("", text).split())


def first_words(text, frac):
    words = text.split()
    return " ".join(words[: max(1, round(len(words) * frac))])


def heard_by(words, t):
    """Transcript of everything said before t seconds; words are [start_s, text] pairs."""
    return " ".join(w for start, w in words if start < t)


def synthetic_texts(df, root, column):
    src = pd.read_csv(Path(root) / df["path"].iloc[0])
    return [strip_speakers(c) for c in src[column].iloc[df["row"]]]


def callcenter_words(path, max_s):
    """CallCenterEN word timestamps (ms) as [start_s, text], cut at max_s."""
    words = json.loads(Path(path).read_text(encoding="utf-8"))["words"]
    out = [[w["start"] / 1000, REDACTED.sub("", w["text"])] for w in words]
    return [[t, w] for t, w in out if re.search(r"\w", w) and t < max_s]


def read_transcripts(path):
    with open(path, encoding="utf-8") as f:
        return {r["utt_id"]: r["words"] for r in map(json.loads, f)}


def build_tfidf(cfg):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, cfg["ngram_max"]), min_df=cfg["min_df"], sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )


def metrics(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    return {"auroc": roc_auc_score(labels, scores), "f1": f1_score(labels, scores >= 0.5)}


class TextClassifier:
    """A small pretrained transformer fine-tuned for scam (1) vs normal (0) text."""

    def __init__(self, name, max_len, device="cpu"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
        self.max_len, self.device = max_len, device
        self.model.to(device)

    def _batch(self, texts):
        enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True)
        return {k: torch.tensor(v).to(self.device) for k, v in enc.items()}

    def fit(self, texts, labels, epochs, batch_size, lr, seed):
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        labels = np.asarray(labels)
        for epoch in range(epochs):
            self.model.train()
            order, total = rng.permutation(len(texts)), 0.0
            for i in range(0, len(order), batch_size):
                idx = order[i : i + batch_size]
                out = self.model(
                    **self._batch([texts[j] for j in idx]),
                    labels=torch.tensor(labels[idx]).to(self.device),
                )
                opt.zero_grad()
                out.loss.backward()
                opt.step()
                total += out.loss.item() * len(idx)
            print(f"epoch {epoch + 1}: loss {total / len(texts):.4f}", flush=True)

    def predict_proba(self, texts, batch_size=32):
        self.model.eval()
        order = np.argsort([len(t) for t in texts])  # similar lengths per batch: less padding
        probs = np.empty(len(texts))
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                idx = order[i : i + batch_size]
                logits = self.model(**self._batch([texts[j] for j in idx])).logits
                probs[idx] = logits.float().softmax(-1)[:, 1].cpu().numpy()
        return probs
