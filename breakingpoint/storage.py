"""SQLite records for transparent, replayable experiment results."""

import json
from pathlib import Path
import sqlite3
from typing import Dict, List


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  started_at TEXT NOT NULL DEFAULT (datetime('now')),
  finished_at TEXT,
  status TEXT NOT NULL,
  config_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  seed INTEGER NOT NULL,
  repeat_index INTEGER NOT NULL,
  variant TEXT NOT NULL,
  outcome TEXT NOT NULL,
  calls INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  problem_json TEXT NOT NULL,
  final_state_json TEXT NOT NULL,
  reference_json TEXT NOT NULL,
  messages_json TEXT NOT NULL,
  answer TEXT NOT NULL,
  violations_json TEXT NOT NULL,
  error TEXT,
  UNIQUE(run_id, provider, seed, repeat_index, variant)
);
CREATE INDEX IF NOT EXISTS trials_run ON trials(run_id);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def create_run(connection: sqlite3.Connection, config: Dict[str, object]) -> int:
    cursor = connection.execute("INSERT INTO runs(status, config_json) VALUES (?, ?)",
                                ("running", json.dumps(config)))
    connection.commit()
    return cursor.lastrowid


def save_trial(connection: sqlite3.Connection, trial: Dict[str, object]) -> int:
    fields = (
        "run_id", "provider", "model", "seed", "repeat_index", "variant", "outcome",
        "calls", "input_tokens", "output_tokens", "problem_json", "final_state_json",
        "reference_json", "messages_json", "answer", "violations_json", "error"
    )
    cursor = connection.execute(
        "INSERT INTO trials (%s) VALUES (%s)" % (", ".join(fields), ", ".join("?" for _ in fields)),
        tuple(trial[field] for field in fields),
    )
    connection.commit()
    return cursor.lastrowid


def finish_run(connection: sqlite3.Connection, run_id: int, status: str) -> None:
    connection.execute("UPDATE runs SET status=?, finished_at=datetime('now') WHERE id=?",
                       (status, run_id))
    connection.commit()


def list_runs(connection: sqlite3.Connection) -> List[Dict[str, object]]:
    return [dict(row) for row in connection.execute("SELECT * FROM runs ORDER BY id DESC")]


def get_run(connection: sqlite3.Connection, run_id: int) -> Dict[str, object]:
    row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    result = dict(row)
    result["config"] = json.loads(result.pop("config_json"))
    result["trials"] = [dict(trial) for trial in connection.execute(
        "SELECT * FROM trials WHERE run_id=? ORDER BY provider, seed, repeat_index, id", (run_id,))]
    for trial in result["trials"]:
        for field in ("problem_json", "final_state_json", "reference_json", "messages_json", "violations_json"):
            trial[field[:-5]] = json.loads(trial.pop(field))
    return result
