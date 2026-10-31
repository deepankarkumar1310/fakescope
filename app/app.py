"""FakeScope web demo (Gradio).

    pip install -e ".[app]"
    FAKESCOPE_CHECKPOINT=checkpoints/dualstream.pt python app/app.py

Runs on a laptop CPU, and deploys to Hugging Face Spaces as-is (add the checkpoint to the Space).
"""

import os
from pathlib import Path

import gradio as gr

from fakescope.models import load_checkpoint
from fakescope.predict import predict_image

CHECKPOINT = Path(os.environ.get("FAKESCOPE_CHECKPOINT", "checkpoints/dualstream.pt"))
if not CHECKPOINT.exists():
    raise SystemExit(f"checkpoint {CHECKPOINT} not found: train one (see README) or set FAKESCOPE_CHECKPOINT")
MODEL, META = load_checkpoint(CHECKPOINT, "cpu")


def analyse(image):
    if image is None:
        return None, None, ""
    r = predict_image(MODEL, META, image, "cpu", heatmap=True)
    p = r["fake_probability"]
    notes = [
        f"**Verdict: {r['label']}** (P(fake) = {p:.1%})",
        f"Highlighted: the regions that most supported **{r['label']}**.",
    ]
    if "spatial_weight" in r:
        w = r["spatial_weight"]
        notes.append(f"Evidence mix: {w:.0%} pixel patterns, {1 - w:.0%} frequency spectrum.")
    notes.append(f"_Model: {META['model']}, trained on {META['image_size']}×{META['image_size']} images._")
    return {"FAKE": p, "REAL": 1 - p}, r["heatmap"], "\n\n".join(notes)


examples_dir = Path(__file__).parent / "examples"
examples = sorted(str(p) for p in examples_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})

demo = gr.Interface(
    fn=analyse,
    inputs=gr.Image(type="pil", label="Image", height=384),
    outputs=[
        gr.Label(num_top_classes=2, label="Real or AI-generated?"),
        gr.Image(label="Grad-CAM: where the model looked", height=384),
        gr.Markdown(),
    ],
    title="FakeScope: real or AI-generated?",
    description=(
        "Upload an image. A dual-stream CNN looks at the pixels and at the image's frequency spectrum, "
        "then shows which regions drove its answer. It is a research demo: it only knows the kinds of "
        "generators it was trained on, so treat its verdict as a hint, not proof."
    ),
    examples=examples or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
