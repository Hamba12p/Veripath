"""
scripts/simulate_drive.py
Simulates a drive through Kampala:
 - Fake GPS coords moving along Kampala Road
 - Sends pothole reports to LRM API via HTTP
 - Press SPACE to inject a pothole manually
 - Press Q to quit

Run the LRM server first:
  uvicorn lrm.api.server:app --reload --port 8000
"""
import asyncio
import json
import math
import random
import sys
import time

import httpx

API_BASE = "http://localhost:8000/api/v1"
DEVICE_ID = "simulate-driver-001"

# Kampala Road GPS waypoints (lat, lon)
ROUTE = [
    (-0.3136, 32.5811),
    (-0.3120, 32.5840),
    (-0.3100, 32.5870),
    (-0.3080, 32.5900),
    (-0.3060, 32.5930),
]


def lerp(a, b, t):
    return a + (b - a) * t


async def get_token(client: httpx.AsyncClient) -> str:
    resp = await client.post(f"{API_BASE}/auth/token", json={"device_id": DEVICE_ID, "secret": "eids-dev"})
    return resp.json()["access_token"]


async def report_pothole(client: httpx.AsyncClient, token: str, lat: float, lon: float, speed: float):
    g_force = round(random.uniform(2.5, 4.5), 2)
    payload = {
        "latitude":      lat,
        "longitude":     lon,
        "anomaly_type":  "pothole",
        "severity":      random.randint(3, 5),
        "confidence":    round(random.uniform(0.70, 0.95), 2),
        "z_axis_peak_g": g_force,
        "speed_kmh":     speed,
    }
    headers = {"Authorization": f"Bearer {token}"}
    resp = await client.post(f"{API_BASE}/events", json=payload, headers=headers)
    data = resp.json()
    print(f"  🕳️  Pothole reported! id={data.get('anomaly_id','?')[:8]}... "
          f"({lat:.4f}, {lon:.4f}) {g_force}g @ {speed:.0f}km/h")


async def main():
    print("═" * 55)
    print("  LRM Drive Simulator — Kampala Road Route")
    print("  API must be running: uvicorn lrm.api.server:app")
    print("═" * 55)

    async with httpx.AsyncClient(timeout=10) as client:
        # Health check
        try:
            h = await client.get(f"{API_BASE}/health")
            print(f"\n✅ LRM API online | DB: {h.json().get('db', False)}\n")
        except Exception:
            print("\n⚠️  LRM API not reachable — running in offline demo mode\n")
            token = "offline"
            client = None

        if client:
            token = await get_token(client)
            print(f"🔑 Token issued\n")

        waypoint_idx = 0
        t = 0.0
        tick = 0

        print("Driving... (auto-potholes every ~15s, Ctrl-C to stop)\n")

        try:
            while True:
                # Interpolate position along route
                wp_a = ROUTE[waypoint_idx % len(ROUTE)]
                wp_b = ROUTE[(waypoint_idx + 1) % len(ROUTE)]
                lat  = lerp(wp_a[0], wp_b[0], t)
                lon  = lerp(wp_a[1], wp_b[1], t)
                speed = 40 + 30 * abs(math.sin(tick / 20)) + random.gauss(0, 3)

                print(f"\r  📍 ({lat:.4f}, {lon:.4f}) | {speed:.0f} km/h | tick={tick:04d}", end="", flush=True)

                # Auto-inject pothole randomly
                if random.random() < 0.04 and client:   # ~4% chance per tick = ~every 25 ticks
                    print()
                    await report_pothole(client, token, lat, lon, speed)

                t += 0.05
                if t >= 1.0:
                    t = 0.0
                    waypoint_idx += 1

                tick += 1
                await asyncio.sleep(0.5)

        except KeyboardInterrupt:
            print("\n\n  Simulation ended.")

        if client:
            headers = {"Authorization": f"Bearer {token}"}
            nearby = await client.get(
                f"{API_BASE}/events/nearby",
                params={"lat": ROUTE[0][0], "lon": ROUTE[0][1], "radius_m": 2000},
                headers=headers,
            )
            data = nearby.json()
            print(f"\n  Road anomalies logged in DB: {data.get('count', 0)}")
            for a in data.get("anomalies", []):
                print(f"    {a.get('anomaly_type','?'):12s} sev={a.get('severity','?')} "
                      f"conf={a.get('confidence',0):.2f} obs={a.get('observation_count','?')}")


if __name__ == "__main__":
    asyncio.run(main())
