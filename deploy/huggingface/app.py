"""Hugging Face Spaces entry point (public demo; nothing is stored).

Runs on CPU or ZeroGPU. On ZeroGPU the model is placed on CUDA at startup and each
batch borrows a GPU through @spaces.GPU. Hospital installs stay CPU-only.
"""

try:
    import spaces  # must be imported before torch on ZeroGPU
except ImportError:  # local run without the package
    spaces = None

import functools  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("XRT_EXAMPLES_DIR", str(ROOT / "examples"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from xraytarteeb.config import Settings  # noqa: E402
from xraytarteeb.ui.gradio_app import build  # noqa: E402

ZERO_GPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "t", "true"}
MAIN_PID = os.getpid()


def gpu_seconds(paths):
    """GPU time to request: CUDA start-up plus about 2 s per image, within the demo's 50-image cap."""
    return min(120, 20 + 2 * len(paths))


def on_gpu(fn):
    """ZeroGPU runs fn in a forked worker. Torch's CPU thread pool is not fork-safe (a forked
    child can hang in it), so a worker uses one CPU thread; the model itself runs on the GPU."""

    @functools.wraps(fn)
    def task(paths):
        if os.getpid() != MAIN_PID:
            torch.set_num_threads(1)
        return fn(paths)

    return spaces.GPU(duration=gpu_seconds)(task)


settings = Settings.load()
settings.privacy.offline = False  # the demo fetches public weights on first start
settings.model.model_dir = ROOT / "weights"
settings.model.device = "cuda" if ZERO_GPU else "cpu"
settings.storage.data_dir = Path("/tmp/xrt")
settings.privacy.pseudonym_key_file = Path("/tmp/xrt/pseudonym.key")
settings.privacy.store_previews = False

demo = build(settings, demo=True, gpu=on_gpu if spaces else None)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), max_file_size="32mb")
