"""Prepare the storage: at start-up, or later if it was not reachable then."""

import threading

from app.infra import db
from app.infra.vector_store import vector_store

_lock = threading.Lock()
_ready = False


def prepare_storage(force: bool = False) -> None:
    """Create whatever is missing. Does nothing once it has succeeded."""
    global _ready
    if _ready and not force:
        return
    with _lock:
        if _ready and not force:
            return
        _ready = False
        db.init_db()
        vector_store.ensure_all()
        _ready = True
