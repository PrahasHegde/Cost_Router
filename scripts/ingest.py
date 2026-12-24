"""Index a directory of PDF, Word (.docx), .txt and .md files.

    python scripts/ingest.py [directory] [--tenant default]

Stop scripts/dev.py first: embedded Qdrant allows one process at a time.
"""

import argparse

import _local  # noqa: F401

from app.infra import db
from app.infra.vector_store import vector_store
from app.knowledge.ingest import ingest_directory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="data/documents")
    parser.add_argument("--tenant", default="default")
    args = parser.parse_args()
    db.init_db()
    vector_store.ensure_all()
    for result in ingest_directory(args.directory, args.tenant):
        print(f"{result['status']:>9}  {result['chunks']:>4} chunks  {result['document']}")
        if "reason" in result:
            print(f"{'':>9}  {result['reason']}")
    vector_store.client.close()
