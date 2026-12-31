"""One SQLite connection per operation, with parameterized queries."""
from pathlib import Path
from contextlib import contextmanager
import sqlite3
from backend.schemas import ForecastResponse


class Store:
    def __init__(self,path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS predictions_created ON predictions(created_at)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path,timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self,prediction):
        with self.connect() as db:
            db.execute("INSERT INTO predictions VALUES (?,?,?)",
                (prediction.id,prediction.created_at.isoformat(),prediction.model_dump_json()))

    def get(self,identifier):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM predictions WHERE id=?",(identifier,)).fetchone()
        return ForecastResponse.model_validate_json(row[0]) if row else None

    def history(self,limit,offset):
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows = db.execute("SELECT payload FROM predictions ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",(limit,offset)).fetchall()
        return dict(items=[ForecastResponse.model_validate_json(r[0]) for r in rows],
                    total=total,limit=limit,offset=offset)
