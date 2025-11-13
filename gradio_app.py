import gradio as gr
from transformers import pipeline

pipe = pipeline("text-generation", model="./fine_tuned_distilgpt2")

def explain_code(code):
    prompt = f"Explain the following Python code:\n{code}"
    result = pipe(prompt, max_length=200, do_sample=True)
    return result[0]['generated_text']

demo = gr.Interface(fn=explain_code, inputs="textbox", outputs="textbox", title="💡 Code Explainer (Fine-Tuned GPT2)")
demo.launch()
