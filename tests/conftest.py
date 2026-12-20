"""Run offline model tests without starting ONNX Runtime's background upload thread."""

import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
