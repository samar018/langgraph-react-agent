"""
Root entrypoint. Run from inside the project folder:

    python main.py
    uvicorn main:app --reload
"""

import sys
import os
from pathlib import Path

# ── Path fix (works on Windows, macOS, Linux) ─────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ── Sanity check: list every missing file so the user knows exactly what ──
# ── to download, rather than getting a cryptic ModuleNotFoundError.      ──
REQUIRED = [
    "agent/__init__.py",
    "agent/graph.py",
    "agent/memory.py",
    "agent/state.py",
    "agent/tools.py",
    "api/__init__.py",
    "api/server.py",
]

missing = [f for f in REQUIRED if not (ROOT / f).exists()]
if missing:
    print(f"\nERROR: The following required files are missing from:\n  {ROOT}\n")
    for f in missing:
        print(f"  MISSING: {f}")
    print(
        "\nYour folder must contain the agent\\ and api\\ sub-folders."
        "\nDownload the full project zip and copy all files into this folder."
        "\nExpected layout:"
        "\n  Multi-tool-AI-Agent-LangGraph\\"
        "\n  ├── main.py"
        "\n  ├── agent\\"
        "\n  │   ├── __init__.py"
        "\n  │   ├── graph.py"
        "\n  │   ├── memory.py"
        "\n  │   ├── state.py"
        "\n  │   └── tools.py"
        "\n  └── api\\"
        "\n      ├── __init__.py"
        "\n      └── server.py\n"
    )
    sys.exit(1)

# ── Imports (after sys.path is configured) ────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from api.server import app  # noqa: E402

# ── Dev runner ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=True,
        reload_dirs=[str(ROOT)],
    )
