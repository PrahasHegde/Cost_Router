"""Point the app at local, Docker-free infrastructure.

Import this before anything from `app`. Variables that are already set in the
shell win, but those in .env do not, because .env usually holds Docker
hostnames.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
(ROOT / "var").mkdir(exist_ok=True)

os.environ.setdefault("QDRANT_URL", str(ROOT / "var" / "qdrant"))
os.environ.setdefault("POSTGRES_URL", f"sqlite:///{(ROOT / 'var' / 'app.sqlite').as_posix()}")
os.environ.setdefault("OLLAMA_URL", "http://localhost:11434")
os.environ.setdefault("EMBEDDING_CACHE_DIR", str(ROOT / "var" / "models"))
