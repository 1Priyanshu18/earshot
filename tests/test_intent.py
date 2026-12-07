import json

from earshot import intent


def test_strip_speakers_removes_turn_labels():
    text = "Person A: Hello, this is your bank.  Person B: Who is this?"
    assert intent.strip_speakers(text) == "Hello, this is your bank. Who is this?"
    assert intent.strip_speakers("Suspect: Hi. Innocent: Hello.") == "Hi. Hello."


def test_first_words_keeps_at_least_one_word():
    assert intent.first_words("a b c d", 0.5) == "a b"
    assert intent.first_words("a b c d", 0.1) == "a"


def test_heard_by_cuts_at_time():
    words = [[0.5, "your"], [1.2, "account"], [3.0, "is"], [4.1, "locked"]]
    assert intent.heard_by(words, 3.0) == "your account"
    assert intent.heard_by(words, 0.1) == ""


def test_callcenter_words_drop_redactions_and_cap(tmp_path):
    words = [
        {"text": "Hi,", "start": 500},
        {"text": "[PERSON_NAME].", "start": 900},
        {"text": "$[MONEY_AMOUNT]", "start": 1200},
        {"text": "there", "start": 2500},
    ]
    (tmp_path / "c.json").write_text(json.dumps({"words": words}), encoding="utf-8")
    assert intent.callcenter_words(tmp_path / "c.json", max_s=2) == [[0.5, "Hi,"]]
