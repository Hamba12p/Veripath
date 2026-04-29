"""
scripts/ws_test_client.py
Connects to the EIDS WebSocket server and pretty-prints
the real-time emotion stream — exactly as the Flutter app would see it.

Run EIDS first: python -m eids.main
"""
import asyncio
import json

import websockets

WS_URL = "ws://localhost:8765"

EMOTION_ICONS = {
    "calm":       "😌",
    "focused":    "🎯",
    "stressed":   "😰",
    "angry":      "😠",
    "fatigued":   "😴",
    "distracted": "👀",
    "fearful":    "😨",
    "neutral":    "😐",
    "unknown":    "❓",
}

TIER_ICONS = {0: "✅", 1: "ℹ️ ", 2: "⚠️ ", 3: "🔶", 4: "🔴", 5: "🚨"}


async def main():
    print(f"Connecting to EIDS WebSocket at {WS_URL}...")
    print("(Run `python -m eids.main` first)\n")

    try:
        async with websockets.connect(WS_URL) as ws:
            print("✅ Connected!\n")
            async for msg in ws:
                data = json.loads(msg)
                emotion = data.get("emotion", "unknown")
                conf    = data.get("confidence", 0)
                speed   = data.get("speed_kmh", 0)
                tier    = data.get("response_tier", 0)
                fl      = data.get("fatigue_cascade", {}).get("fatigue_level", 0)
                actions = data.get("response_actions", [])

                icon  = EMOTION_ICONS.get(emotion, "❓")
                ticon = TIER_ICONS.get(tier, "❓")

                print(
                    f"{icon} {emotion.upper():12s} | conf={conf:.2f} | "
                    f"speed={speed:5.1f}km/h | "
                    f"fatigue=L{fl} | "
                    f"{ticon} T{tier}"
                    + (f" | {', '.join(actions)}" if actions else "")
                )

    except ConnectionRefusedError:
        print("❌ Could not connect — is EIDS running? (python -m eids.main)")
    except KeyboardInterrupt:
        print("\nDisconnected.")


if __name__ == "__main__":
    asyncio.run(main())
