"""Small web page for trying the model."""
import gradio as gr

from generate import generate, load

model, tok = load()

gr.Interface(
    fn=lambda prompt, temperature, length: generate(model, tok, prompt, int(length), temperature),
    inputs=[gr.Textbox(label="Prompt"),
            gr.Slider(0.1, 2.0, value=0.8, label="Temperature"),
            gr.Slider(50, 1000, value=300, step=50, label="Length")],
    outputs=gr.Textbox(label="Generated text"),
    title="Tiny GPT",
).launch()
