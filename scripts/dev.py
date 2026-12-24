"""Run the whole application locally without Docker.

    python scripts/dev.py [--port 8000] [--build]

Needs GROQ_API_KEY in .env, and Node.js once to build the web UI. To work on the
UI itself, also run "npm run dev" in frontend/.
"""

import argparse
import shutil
import socket
import subprocess
import sys

import _local
import uvicorn

FRONTEND = _local.ROOT / "frontend"


def build_ui() -> None:
    npm = shutil.which("npm")  # npm.cmd on Windows
    if npm is None:
        sys.exit("Install Node.js (https://nodejs.org) to build the web UI.")
    if not (FRONTEND / "node_modules").exists():
        subprocess.run([npm, "ci"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--build", action="store_true", help="rebuild the web UI")
    args = parser.parse_args()
    if args.build or not (FRONTEND / "dist" / "index.html").exists():
        build_ui()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            sys.exit(
                f"Port {args.port} is in use. If the app is already running, open "
                f"http://localhost:{args.port}. Otherwise choose another --port."
            )
    from app.config import settings

    if "groq" in (settings.small_provider, settings.large_provider):
        if not settings.groq_api_key:
            sys.exit("Add GROQ_API_KEY to .env. Free key: https://console.groq.com/keys")
    # Embedded Qdrant locks its directory, so this is a single process.
    uvicorn.run("app.main:app", host="127.0.0.1", port=args.port)
