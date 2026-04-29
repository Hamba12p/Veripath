"""
OBD-II Bridge
- Tries to connect to a real ELM327 adapter via serial
- Falls back to realistic simulation when OBD_SIMULATE=true or no adapter found
"""
import asyncio
import logging
import math
import random
import time
from typing import Optional

from eids.config import OBD_PORT, OBD_BAUD, OBD_SIMULATE

logger = logging.getLogger(__name__)


class OBDSimulator:
    """Generates realistic vehicle telemetry for demo purposes."""

    def __init__(self):
        self._t = 0.0
        self._speed = 60.0
        self._rpm   = 2000.0

    def read(self) -> dict:
        self._t += 0.5
        # Sinusoidal speed variation to simulate city driving
        self._speed = 40 + 30 * abs(math.sin(self._t / 20))
        self._rpm   = 800 + (self._speed / 120) * 4200 + random.gauss(0, 50)
        return {
            "speed_kmh":        round(self._speed, 1),
            "rpm":              round(self._rpm),
            "throttle_pct":     round(25 + (self._speed / 120) * 60 + random.gauss(0, 3), 1),
            "engine_load_pct":  round(20 + (self._rpm / 6000) * 70 + random.gauss(0, 2), 1),
            "coolant_temp_c":   round(85 + random.gauss(0, 2), 1),
            "fuel_level_pct":   round(65.0, 1),
            "simulated":        True,
        }


class OBDBridge:

    def __init__(self):
        self._sim    = OBDSimulator()
        self._real   = None
        self._use_sim = OBD_SIMULATE

    async def connect(self) -> None:
        if OBD_SIMULATE:
            logger.info("[OBD] Simulation mode")
            return
        try:
            import obd
            conn = obd.OBD(portstr=OBD_PORT, baudrate=OBD_BAUD, timeout=5)
            if conn.is_connected():
                self._real   = conn
                self._use_sim = False
                logger.info(f"[OBD] Connected to {OBD_PORT}")
            else:
                logger.warning("[OBD] Adapter not responding — fallback to simulation")
                self._use_sim = True
        except ImportError:
            logger.warning("[OBD] python-obd not installed — simulation mode")
            self._use_sim = True
        except Exception as e:
            logger.warning(f"[OBD] Connection error ({e}) — simulation mode")
            self._use_sim = True

    async def read(self) -> dict:
        if self._use_sim:
            await asyncio.sleep(0.5)
            return self._sim.read()
        # Real ELM327 path
        import obd
        cmds = [obd.commands.SPEED, obd.commands.RPM,
                obd.commands.THROTTLE_POS, obd.commands.ENGINE_LOAD,
                obd.commands.COOLANT_TEMP]
        out = {}
        for cmd in cmds:
            resp = self._real.query(cmd)
            if not resp.is_null():
                out[cmd.name.lower()] = resp.value.magnitude
        return {**out, "simulated": False}

    async def disconnect(self) -> None:
        if self._real:
            self._real.close()
