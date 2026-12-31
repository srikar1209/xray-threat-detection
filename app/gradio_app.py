"""Demo page.   python app/gradio_app.py   then open http://127.0.0.1:7860"""
import sys
import time
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xray_threat.inspector import Inspector, draw  # noqa: E402

model = Inspector(ROOT / "models")
TEXT = {"clear": "CLEAR. No threat found.", "review": "REVIEW. Not sure. A person should look.", "alarm": "ALARM. Very likely a threat."}


def run(img):
    if img is None:
        return None, "Upload an image first.", []
    t = time.perf_counter()
    r = model(img[:, :, ::-1].copy())
    ms = (time.perf_counter() - t) * 1000
    note = " This picture does not look like any scanner the model knows, so be careful." if r["unknown_scanner"] else ""
    rows = [[d["label"], "threat" if d["threat"] else "declare", f"{d['probability']:.0%}"] for d in r["detections"][:8]]
    return draw(img[:, :, ::-1].copy(), r)[:, :, ::-1], f"{TEXT[r['decision']]}{note} ({ms:.0f} ms)", rows


with gr.Blocks(title="X-ray bag screening") as demo:
    gr.Markdown("# X-ray bag screening\nUpload a baggage X-ray. The model marks threats and items to declare, draws their outline, "
                "and picks clear, review or alarm. Research demo, not for real screening.")
    with gr.Row():
        inp = gr.Image(type="numpy", label="Baggage X-ray")
        out = gr.Image(label="Result")
    dec = gr.Textbox(label="Decision")
    tab = gr.Dataframe(headers=["Item", "Type", "Probability"], label="What it found")
    btn = gr.Button("Check bag", variant="primary")
    btn.click(run, inp, [out, dec, tab])
    ex = sorted(str(p) for p in (ROOT / "assets/examples").glob("*.*"))
    if ex:
        gr.Examples(ex, inp)

if __name__ == "__main__":
    demo.launch()
