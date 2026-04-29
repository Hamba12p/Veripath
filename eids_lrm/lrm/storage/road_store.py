"""
RoadAnomalyStore
- Async writes to PostGIS via asyncpg
- Spatial deduplication: merges new observation if within DEDUP_RADIUS_M of existing
- Confidence decay job runs every hour
"""
import asyncio
import json
import logging
import os
import time
from typing import Optional

import asyncpg

logger = logging.getLogger(__name__)

DATABASE_URL   = os.getenv("DATABASE_URL", "postgresql://eids_user:eids_pass@localhost:5432/eids_lrm")
DEDUP_RADIUS_M = float(os.getenv("DEDUP_RADIUS_M", "10"))
CONFIRM_COUNT  = int(os.getenv("OBSERVATION_CONFIRM_COUNT", "3"))


class RoadAnomalyStore:

    def __init__(self):
        self._pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        try:
            self._pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=10)
            logger.info("[RoadStore] PostgreSQL pool connected")
        except Exception as e:
            logger.error(f"[RoadStore] connection failed: {e} — running without PostGIS")
            self._pool = None

    async def upsert(self, lat: float, lon: float, anomaly: dict, vehicle_hash: str, speed_kmh: float) -> Optional[str]:
        """
        Insert new anomaly or increment existing nearby one.
        Returns the anomaly UUID.
        """
        if not self._pool:
            logger.warning("[RoadStore] no DB — anomaly dropped")
            return None

        async with self._pool.acquire() as conn:
            # Look for existing anomaly within dedup radius
            existing = await conn.fetchrow(
                """SELECT id, observation_count, confidence
                   FROM road_anomalies
                   WHERE is_active = TRUE
                     AND anomaly_type = $1
                     AND ST_DWithin(
                           location::geography,
                           ST_MakePoint($2, $3)::geography,
                           $4
                         )
                   ORDER BY ST_Distance(location::geography, ST_MakePoint($2,$3)::geography)
                   LIMIT 1""",
                anomaly["anomaly_type"], lon, lat, DEDUP_RADIUS_M
            )

            if existing:
                # Merge: increment count + update confidence (weighted average)
                new_count = existing["observation_count"] + 1
                new_conf  = min(0.99, (existing["confidence"] * existing["observation_count"]
                                       + anomaly["confidence"]) / new_count)
                confirmed = new_count >= CONFIRM_COUNT
                row = await conn.fetchrow(
                    """UPDATE road_anomalies
                       SET observation_count = $1,
                           confidence        = $2,
                           last_confirmed    = NOW(),
                           is_confirmed      = $3,
                           road_speed_kmh    = $4
                       WHERE id = $5
                       RETURNING id""",
                    new_count, new_conf, confirmed, speed_kmh, existing["id"]
                )
                anomaly_id = str(row["id"])
            else:
                # Insert new
                row = await conn.fetchrow(
                    """INSERT INTO road_anomalies
                       (location, anomaly_type, severity, confidence, z_axis_peak_g, road_speed_kmh, raw_metadata)
                       VALUES (
                           ST_MakePoint($1, $2)::geography,
                           $3, $4, $5, $6, $7, $8
                       )
                       RETURNING id""",
                    lon, lat,
                    anomaly["anomaly_type"],
                    anomaly["severity"],
                    anomaly["confidence"],
                    anomaly.get("z_axis_peak_g", 0),
                    speed_kmh,
                    json.dumps(anomaly),
                )
                anomaly_id = str(row["id"])

            # Log crowd observation
            await conn.execute(
                """INSERT INTO crowd_observations (anomaly_id, vehicle_hash, confidence, speed_kmh)
                   VALUES ($1, $2, $3, $4)""",
                anomaly_id, vehicle_hash, anomaly["confidence"], speed_kmh
            )

        logger.info(f"[RoadStore] upserted anomaly {anomaly_id} ({anomaly['anomaly_type']})")
        return anomaly_id

    async def nearby(self, lat: float, lon: float, radius_m: float = 500) -> list[dict]:
        """Return confirmed anomalies within radius."""
        if not self._pool:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, anomaly_type, severity, confidence, observation_count,
                          road_name, z_axis_peak_g,
                          ST_Y(location::geometry) as lat,
                          ST_X(location::geometry) as lon,
                          ST_Distance(location::geography, ST_MakePoint($1,$2)::geography) as dist_m
                   FROM road_anomalies
                   WHERE is_active = TRUE
                     AND ST_DWithin(location::geography, ST_MakePoint($1,$2)::geography, $3)
                   ORDER BY dist_m
                   LIMIT 50""",
                lon, lat, radius_m
            )
        return [dict(r) for r in rows]

    async def run_decay_job(self) -> None:
        """Reduce confidence of old unconfirmed anomalies. Run hourly."""
        if not self._pool:
            return
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                """UPDATE road_anomalies
                   SET confidence = GREATEST(0.0, confidence - 0.05),
                       is_active  = (confidence - 0.05 > 0.1)
                   WHERE is_confirmed = FALSE
                     AND last_confirmed < NOW() - INTERVAL '24 hours'"""
            )
        logger.info(f"[RoadStore] decay job: {result}")

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
