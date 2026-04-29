"""
SQLiteMoodLog
- Lightweight local storage using SQLite + aiosqlite
- No Docker needed — works right out of the box
- Stores per-session emotion events for later analysis
"""
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Optional

import aiosqlite

from eids.config import SQLITE_PATH
from eids.models.fusion_engine import EmotionState

logger = logging.getLogger(__name__)

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS mood_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    emotion     TEXT NOT NULL,
    confidence  REAL NOT NULL,
    arousal     REAL,
    valence     REAL,
    speed_kmh   REAL,
    scores_json TEXT,
    response_tier INTEGER
);

CREATE INDEX IF NOT EXISTS idx_mood_session ON mood_log(session_id, timestamp);
"""


class SQLiteMoodLog:

    def __init__(self, path: str = SQLITE_PATH):
        self._path = path
        self._db: Optional[aiosqlite.Connection] = None

    async def open(self) -> None:
        self._db = await aiosqlite.connect(self._path)
        await self._db.executescript(CREATE_SQL)
        await self._db.commit()
        logger.info(f"[MoodLog] SQLite opened: {self._path}")

    async def log(self, session_id: str, state: EmotionState, response_tier: int = 0) -> None:
        if not self._db:
            return
        await self._db.execute(
            """INSERT INTO mood_log
               (session_id, timestamp, emotion, confidence, arousal, valence, speed_kmh, scores_json, response_tier)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                state.timestamp,
                state.emotion,
                state.confidence,
                state.arousal,
                state.valence,
                state.speed_kmh,
                json.dumps(state.scores),
                response_tier,
            ),
        )
        await self._db.commit()

    async def summary(self, session_id: str) -> dict:
        """Return emotion distribution + average arousal/valence for a session."""
        if not self._db:
            return {}
        async with self._db.execute(
            """SELECT emotion, COUNT(*) as cnt, AVG(confidence) as conf,
                      AVG(arousal) as arl, AVG(valence) as val
               FROM mood_log WHERE session_id=?
               GROUP BY emotion ORDER BY cnt DESC""",
            (session_id,),
        ) as cur:
            rows = await cur.fetchall()
        total = sum(r[1] for r in rows)
        return {
            "session_id": session_id,
            "total_events": total,
            "emotions": [
                {
                    "emotion":    r[0],
                    "count":      r[1],
                    "pct":        round(r[1] / total * 100, 1) if total else 0,
                    "avg_conf":   round(r[2], 3),
                    "avg_arousal":round(r[3], 3),
                    "avg_valence":round(r[4], 3),
                }
                for r in rows
            ],
        }

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            logger.info("[MoodLog] SQLite closed")
