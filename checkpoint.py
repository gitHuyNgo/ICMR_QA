from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile


@contextmanager
def worker_lock(worker_dir):
    # Use a separate file: the worker's own threads must still be able to commit.
    # SQLite releases this lock even if the OS terminates the process.
    with closing(sqlite3.connect(worker_dir / ".run.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc):
                raise
            raise ValueError(f"Another process is using {worker_dir}") from exc
        yield


@contextmanager
def open_checkpoint(path, *, recover=False):
    # After a hard stop SQLite may need to roll back a hot journal on first access.
    # Only the worker's own database may be recovered; imports are read-only.
    mode = "rw" if recover else "ro"
    uri = f"{path.resolve().as_uri()}?mode={mode}"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if db.execute("SELECT value FROM settings WHERE id = 1").fetchone() is None:
            raise ValueError(f"Missing checkpoint settings: {path}")
        yield db


def backup_checkpoint(worker_dir):
    directory = worker_dir.parent / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{worker_dir.name}-{datetime.now():%Y%m%d-%H%M%S}-"
    with open_checkpoint(worker_dir / "checkpoint.sqlite3", recover=True) as source:
        with NamedTemporaryFile(dir=directory, prefix=prefix, suffix=".tmp", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with closing(sqlite3.connect(temporary)) as snapshot:
                source.backup(snapshot)
                if snapshot.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("Checkpoint backup failed integrity check")
                count = snapshot.execute("SELECT count(*) FROM batches").fetchone()[0]
            path = temporary.with_suffix(".sqlite3")
            temporary.rename(path)
            return path, count
        finally:
            temporary.unlink(missing_ok=True)


def merge_checkpoint(db, path):
    """Import missing results atomically. Never replace a different generation or verdict."""
    with open_checkpoint(path) as source, db:
        settings = "SELECT value FROM settings WHERE id = 1"
        if source.execute(settings).fetchone() != db.execute(settings).fetchone():
            raise ValueError("Incompatible checkpoint. Check worker, seed, dataset, endpoint, models and prompts.")
        if source.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Checkpoint failed integrity check: {path}")
        changes = db.total_changes
        rows = source.execute("SELECT entity_id, image_id, prompt, input_hash, generated, verified FROM batches")
        for row in rows:
            entity, image, prompt, digest, generated, verified = row
            existing = db.execute(
                "SELECT entity_id, input_hash, generated, verified FROM batches WHERE image_id = ? AND prompt = ?",
                (image, prompt),
            ).fetchone()
            if existing is None:
                db.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?)", row)
            elif (existing[:3] != (entity, digest, generated)
                  or (existing[3] is not None and verified is not None and existing[3] != verified)):
                raise ValueError(f"Checkpoint conflict for {image} {prompt}. Nothing imported; use a separate --out.")
            elif existing[3] is None and verified is not None:
                db.execute("UPDATE batches SET verified = ? WHERE image_id = ? AND prompt = ?",
                           (verified, image, prompt))
        return db.total_changes - changes
