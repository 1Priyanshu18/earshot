"""Earshot demo: replay a call and see when the live pipeline would flag a potential scam."""

from pathlib import Path

import gradio as gr
import spaces
import yaml

from earshot.demo import ai_voice, listen, load_models, plot_call, replay, scam_risk, threshold

MAX_SECONDS = 60
VOICE_URL = (
    "https://huggingface.co/SpeechAntiSpoofingBenchmarks/Nes2Net/resolve/main/nes2net_x_DF1.65.pth"
)
INTENT_MODEL = "1Priyanshu18/earshot-intent-modernbert"
EXAMPLES = Path(__file__).with_name("examples")
CASES = [
    ("AI voice with scam intent", "ai_scam"),
    ("AI voice with no scam intent", "ai_normal"),
    ("Real voice with scam intent", "real_scam"),
    ("Real voice with no scam intent", "real_normal"),
]

locked = yaml.safe_load(open(Path(__file__).with_name("fusion.yaml")))
# ZeroGPU attaches a GPU only inside @spaces.GPU calls; models are moved to "cuda" up front
models = load_models(VOICE_URL, INTENT_MODEL, whisper_size="small", max_len=512, device="cuda")


# scoring takes a few seconds; a short reservation spends less of a visitor's free GPU quota
@spaces.GPU(duration=20)
def score(x, words):
    return replay(x, words, models, locked)


def run(path):
    if path is None:
        raise gr.Error("Upload or record a call first.")
    x, words = listen(path, models, MAX_SECONDS)  # Whisper runs on CPU, outside the GPU slot
    df, alert = score(x, words)
    end = df.iloc[-1]
    verdict = (
        f"Potential scam detected at {alert:.0f} s"
        if alert is not None
        else "No scam detected so far"
    )
    result = "\n".join(
        [
            verdict,
            f"Scam intent score: {end['intent']:.0%}",
            f"AI voice score: {ai_voice(end['voice']):.0%}",
            f"Fused scam score: {scam_risk(df['fused'], threshold(locked)).max():.0%}",
        ]
    )
    fig = plot_call(df, threshold(locked), alert, locked["config"]["intent_hop_s"])
    return result, fig, " ".join(w for _, w in words)


with gr.Blocks(title="Earshot") as app:
    gr.Markdown("# Earshot")
    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Call")
    button = gr.Button("Replay the call", variant="primary")
    result = gr.Textbox(label="Result", lines=4)
    plot = gr.Plot(label="Scam risk over the call")
    transcript = gr.Textbox(label="Transcript", lines=4)
    for heading, prefix in CASES:
        files = sorted(EXAMPLES.glob(f"{prefix}_*.wav"))
        gr.Examples(
            [str(f) for f in files],
            inputs=audio,
            label=heading,
            example_labels=[f"Example {i}" for i in range(1, len(files) + 1)],
        )
    button.click(run, inputs=audio, outputs=[result, plot, transcript])

app.launch(show_error=True)
