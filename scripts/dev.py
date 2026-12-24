"""Run the whole application locally without Docker (Ollama must be running).

    python scripts/dev.py [--port 8000]
"""

import argparse

import _local  # noqa: F401
import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    # Embedded Qdrant locks its directory, so this is a single process.
    uvicorn.run("app.main:app", host="127.0.0.1", port=parser.parse_args().port)
