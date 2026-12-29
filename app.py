"""Hugging Face Spaces entry point. `demo` is the Gradio application."""

from leaflens.ui import build_demo

demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
