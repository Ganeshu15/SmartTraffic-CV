"""SQLite storage for runs, per-interval counts and raw tripwire crossings.

WAL journal mode lets the dashboard read while the pipeline is writing.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from smarttraffic.counting import CountRow, CrossingEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id    TEXT NOT NULL,
    source       TEXT NOT NULL,
    started_at   TEXT NOT NULL,          -- wall-clock time the run started (ISO 8601)
    base_time    TEXT NOT NULL,          -- real time corresponding to video t=0
    model        TEXT,
    imgsz        INTEGER,
    interval_s   INTEGER NOT NULL,
    config_json  TEXT,
    video_path   TEXT,
    finished_at  TEXT,
    frames       INTEGER
);
CREATE TABLE IF NOT EXISTS counts (
    run_id         INTEGER NOT NULL REFERENCES runs(run_id),
    camera_id      TEXT NOT NULL,
    interval_start TEXT NOT NULL,
    interval_s     INTEGER NOT NULL,
    tripwire_id    TEXT NOT NULL,
    direction      TEXT NOT NULL,
    class_name     TEXT NOT NULL,
    count          INTEGER NOT NULL,
    PRIMARY KEY (run_id, interval_start, tripwire_id, direction, class_name)
);
CREATE TABLE IF NOT EXISTS crossings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(run_id),
    camera_id    TEXT NOT NULL,
    track_id     INTEGER NOT NULL,
    tripwire_id  TEXT NOT NULL,
    direction    TEXT NOT NULL,
    class_name   TEXT NOT NULL,
    frame_index  INTEGER NOT NULL,
    video_ts     REAL NOT NULL,
    ts           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_counts_cam_time ON counts(camera_id, interval_start);
CREATE INDEX IF NOT EXISTS idx_crossings_run ON crossings(run_id);
"""


class Storage:
    """Thin wrapper around a SQLite database file."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    def start_run(
        self, camera_id: str, source: str, base_time: datetime, interval_s: int,
        model: str | None = None, imgsz: int | None = None,
        config: dict[str, Any] | None = None, video_path: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (camera_id, source, started_at, base_time, model, imgsz, interval_s,"
            " config_json, video_path) VALUES (?,?,?,?,?,?,?,?,?)",
            (camera_id, source, datetime.now().astimezone().isoformat(timespec="seconds"),
             base_time.isoformat(timespec="seconds"), model, imgsz, interval_s,
             json.dumps(config, default=str) if config else None, video_path),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_crossings(self, run_id: int, camera_id: str, base_time: datetime,
                      events: Iterable[CrossingEvent]) -> None:
        rows = [
            (run_id, camera_id, e.track_id, e.tripwire_id, e.direction, e.class_name, e.frame_index,
             e.video_ts, (base_time + timedelta(seconds=e.video_ts)).isoformat(timespec="milliseconds"))
            for e in events
        ]
        if rows:
            self.conn.executemany(
                "INSERT INTO crossings (run_id, camera_id, track_id, tripwire_id, direction, class_name,"
                " frame_index, video_ts, ts) VALUES (?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def upsert_counts(self, run_id: int, camera_id: str, interval_s: int, rows: Iterable[CountRow]) -> None:
        data = [
            (run_id, camera_id, r.interval_start.isoformat(timespec="seconds"), interval_s,
             r.tripwire_id, r.direction, r.class_name, r.count)
            for r in rows
        ]
        if data:
            self.conn.executemany(
                "INSERT INTO counts (run_id, camera_id, interval_start, interval_s, tripwire_id, direction,"
                " class_name, count) VALUES (?,?,?,?,?,?,?,?)"
                " ON CONFLICT(run_id, interval_start, tripwire_id, direction, class_name)"
                " DO UPDATE SET count = count + excluded.count", data)
            self.conn.commit()

    def finish_run(self, run_id: int, frames: int) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ?, frames = ? WHERE run_id = ?",
            (datetime.now().astimezone().isoformat(timespec="seconds"), frames, run_id))
        self.conn.commit()

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        return self.conn.execute(sql, params).fetchall()

    def close(self) -> None:
        self.conn.close()
