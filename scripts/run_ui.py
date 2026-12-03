"""Launch the naive-AGI Clinical Nursing Tutor & Evaluation Gradio UI."""

from __future__ import annotations

import sys

from naive_agi.ui.app import launch_app

if __name__ == "__main__":
    raise SystemExit(launch_app(sys.argv[1:]))
