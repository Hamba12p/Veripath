"""
AccelerometerSensor
- In simulation mode: reads G-force spikes from keyboard input
- Real path: reads from serial IMU (MPU-6050 via /dev/ttyUSB*)
- Emits raw G-force sample dicts at ~20Hz
"""
import asyncio
import logging
import random
import time
from typing import AsyncGenerator, Optional

logger = logging.getLogger(__name__)


class SimulatedAccelerometer:
    """
    Simulated IMU that generates realistic road noise.
    Press 'p' (in simulate_drive.py) to inject a pothole spike.
    """

    def __init__(self):
        self._spike_queue: asyncio.Queue = asyncio.Queue()

    def inject_spike(self, magnitude_g: float = 3.5) -> None:
        self._spike_queue.put_nowait(magnitude_g)

    async def read_loop(self) -> AsyncGenerator[dict, None]:
        while True:
            await asyncio.sleep(0.05)   # 20 Hz
            # Background road noise (0.1–0.3g)
            z = random.gauss(0.05, 0.08)

            # Drain spike queue
            try:
                spike = self._spike_queue.get_nowait()
                z += spike
            except asyncio.QueueEmpty:
                pass

            yield {
                "x_g":      round(random.gauss(0, 0.03), 4),
                "y_g":      round(random.gauss(0, 0.03), 4),
                "z_g":      round(abs(z), 4),
                "timestamp": time.time(),
                "simulated": True,
            }


class RealIMUSensor:
    """Reads MPU-6050 via serial (when real hardware available)."""

    def __init__(self, port: str = "/dev/ttyUSB1", baud: int = 115200):
        self._port = port
        self._baud = baud
        self._ser  = None

    async def connect(self) -> bool:
        try:
            import serial
            self._ser = serial.Serial(self._port, self._baud, timeout=1)
            logger.info(f"[IMU] connected to {self._port}")
            return True
        except Exception as e:
            logger.warning(f"[IMU] {e} — use SimulatedAccelerometer")
            return False

    async def read_loop(self) -> AsyncGenerator[dict, None]:
        import serial
        loop = asyncio.get_event_loop()
        while True:
            line = await loop.run_in_executor(None, self._ser.readline)
            try:
                parts = line.decode().strip().split(",")
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                yield {"x_g": x, "y_g": y, "z_g": abs(z), "timestamp": time.time(), "simulated": False}
            except Exception:
                await asyncio.sleep(0.05)
