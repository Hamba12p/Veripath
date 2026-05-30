"""
EIDS Main Orchestrator
- Starts FaceMesh, Audio, OBD pipelines concurrently
- Fuses results every 500ms
- Runs FatigueCascade + AdaptiveResponseMatrix
- Logs to SQLite + streams via WebSocket
- Graceful shutdown on Ctrl-C
"""
import asyncio
import json
import logging
import time
import uuid

import websockets

from eids.camera.face_mesh import FaceMeshPipeline
from eids.audio.audio_pipeline import AudioPipeline
from eids.models.obd_bridge import OBDBridge
from eids.models.fusion_engine import FusionEngine
from eids.models.fatigue_cascade import FatigueCascade
from eids.response.response_matrix import AdaptiveResponseMatrix
from eids.storage.mood_log import SQLiteMoodLog
from eids.config import WS_HOST, WS_PORT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("EIDS")

SESSION_ID = str(uuid.uuid4())
_ws_clients: set = set()


async def ws_server(ws) -> None:
    """WebSocket server — Flutter app / dashboard connects here."""
    _ws_clients.add(ws)
    logger.info(f"[WS] client connected (total={len(_ws_clients)})")
    try:
        await ws.wait_closed()
    finally:
        _ws_clients.discard(ws)


async def broadcast(payload: dict) -> None:
    if not _ws_clients:
        return
    msg = json.dumps(payload)
    await asyncio.gather(*[ws.send(msg) for ws in _ws_clients], return_exceptions=True)


async def main() -> None:
    logger.info(f"EIDS starting — session {SESSION_ID}")

    # Initialise components
    face_pipe = FaceMeshPipeline()
    audio_pipe = AudioPipeline()
    obd        = OBDBridge()
    fusion     = FusionEngine()
    fatigue    = FatigueCascade(on_level_change=lambda lvl, msg: logger.warning(f"FATIGUE L{lvl}: {msg}"))
    response   = AdaptiveResponseMatrix()
    mood_log   = SQLiteMoodLog()

    await mood_log.open()
    await obd.connect()

    # Start sensor pipelines
    await face_pipe.start()
    await audio_pipe.start()

    # Start WebSocket server
    ws_srv = await websockets.serve(ws_server, WS_HOST, WS_PORT)
    logger.info(f"[WS] listening on ws://{WS_HOST}:{WS_PORT}")

    print(f"\n{'='*60}")
    print(f"  EIDS running | session: {SESSION_ID[:8]}...")
    print(f"  WebSocket: ws://localhost:{WS_PORT}")
    print(f"  Press Ctrl-C to stop")
    print(f"{'='*60}\n")

    try:
        while True:
            await asyncio.sleep(0.5)   # 2 Hz fusion tick

            face_result  = await face_pipe.buffer.latest()
            audio_result = await audio_pipe.buffer.latest()
            obd_result   = await obd.read()

            state = fusion.fuse(face_result, audio_result, obd_result)

            fatigue_score = state.scores.get("fatigued", 0.0)
            eye_closed_ms = (face_result or {}).get("metrics", {}).get("eye_closed_ms", 0.0)
            cascade_info  = fatigue.update(fatigue_score, eye_closed_ms)

            resp = response.evaluate(state, cascade_info)

            await mood_log.log(SESSION_ID, state, resp.tier)

            payload = {
                **state.to_dict(),
                "fatigue_cascade": cascade_info,
                "response_tier":   resp.tier,
                "response_actions": resp.actions,
            }
            await broadcast(payload)

            # Console heartbeat (every 5s)
            if int(time.time()) % 5 == 0:
                logger.info(
                    f"[Fusion] {state.emotion.upper()} "
                    f"conf={state.confidence:.2f} "
                    f"speed={state.speed_kmh:.0f}km/h "
                    f"fatigue_L{cascade_info['fatigue_level']}"
                )

    except KeyboardInterrupt:
        print("\n\nShutting down EIDS…")

    finally:
        await face_pipe.stop()
        await audio_pipe.stop()
        await obd.disconnect()
        ws_srv.close()
        await ws_srv.wait_closed()

        summary = await mood_log.summary(SESSION_ID)
        await mood_log.close()

        print(f"\n-- Session Summary ----------------------------------")
        print(f"Session: {SESSION_ID[:8]}...")
        print(f"Events:  {summary.get('total_events', 0)}")
        for e in summary.get("emotions", []):
            print(f"  {e['emotion']:12s}: {e['pct']:5.1f}%  (arousal={e['avg_arousal']:.2f}, valence={e['avg_valence']:.2f})")
        print(f"--------------------------------------------------\n")


if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
