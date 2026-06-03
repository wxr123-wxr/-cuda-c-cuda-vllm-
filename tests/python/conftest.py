from __future__ import annotations

import os


# Keep nested `uv run --no-project ...` subprocesses on the project's
# expected interpreter instead of inheriting an arbitrary system default.
os.environ["UV_PYTHON"] = "3.12"
