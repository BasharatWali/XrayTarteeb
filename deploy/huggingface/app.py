"""Hugging Face Spaces entry point (public demo; nothing is stored)."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("XRT_EXAMPLES_DIR", str(ROOT / "examples"))

import gradio as gr  # noqa: E402

from xraytarteeb.config import Settings  # noqa: E402
from xraytarteeb.ui.gradio_app import build  # noqa: E402

settings = Settings.load()
settings.privacy.offline = False  # the demo fetches public weights on first start
settings.model.model_dir = ROOT / "weights"
settings.storage.data_dir = Path("/tmp/xrt")
settings.privacy.pseudonym_key_file = Path("/tmp/xrt/pseudonym.key")
settings.privacy.store_previews = False

demo = build(settings, demo=True)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), max_file_size="32mb")
