"""Earshot demo: replay a call and see when the live pipeline would raise a scam alert."""

from pathlib import Path

import gradio as gr
import spaces
import yaml

from earshot.demo import listen, load_models, plot_call, replay, threshold

MAX_SECONDS = 60
VOICE_URL = (
    "https://huggingface.co/SpeechAntiSpoofingBenchmarks/Nes2Net/resolve/main/nes2net_x_DF1.65.pth"
)
INTENT_MODEL = "1Priyanshu18/earshot-intent-modernbert"

locked = yaml.safe_load(open(Path(__file__).with_name("fusion.yaml")))
# ZeroGPU attaches a GPU only inside @spaces.GPU calls; models are moved to "cuda" up front
models = load_models(VOICE_URL, INTENT_MODEL, whisper_size="small", max_len=512, device="cuda")


@spaces.GPU
def score(x, words):
    return replay(x, words, models, locked)


def run(path):
    if path is None:
        raise gr.Error("Upload or record a call first.")
    x, words = listen(path, models, MAX_SECONDS)  # Whisper runs on CPU, outside the GPU slot
    df, alert = score(x, words)
    transcript = " ".join(w for _, w in words)
    verdict = f"Scam alert at {alert:.0f} s" if alert is not None else "No alert"
    fig = plot_call(df, threshold(locked), alert, verdict)
    return verdict, fig, transcript


with gr.Blocks(title="Earshot") as app:
    gr.Markdown(
        "# Earshot\nLive scam-call detection. The call is replayed second by second over a "
        "simulated phone line: a voice model scores the last 4 s every second, a text model "
        "scores the transcript so far every 5 s, and the fused score alerts when it crosses a "
        f"threshold fixed on validation calls. Only the first {MAX_SECONDS} s are used. "
        "[Code and results](https://github.com/1Priyanshu18/earshot)"
    )
    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Call")
    button = gr.Button("Replay the call", variant="primary")
    verdict = gr.Textbox(label="Result")
    plot = gr.Plot(label="Scores over time")
    transcript = gr.Textbox(label="Transcript (heard over the phone line)", lines=4)
    examples = sorted(str(p) for p in Path(__file__).with_name("examples").glob("*.wav"))
    if examples:
        gr.Examples(examples, inputs=audio, label="Real robocalls (NC State, public domain)")
    button.click(run, inputs=audio, outputs=[verdict, plot, transcript])

app.launch()
