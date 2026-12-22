"""Control server for RPPG service - enables start/stop via HTTP."""

from fastapi import FastAPI, HTTPException
import uvicorn
import threading
import os
import sys

from .room_workers import ROOM_ID_RE, RoomWorkers

app = FastAPI(title="RPPG Control")

# Global state
_streaming_enabled: bool = False
_state_lock = threading.Lock()


@app.post("/start")
def start_streaming():
    """Enable RPPG streaming."""
    global _streaming_enabled
    with _state_lock:
        _streaming_enabled = True
    room_workers.sync()
    return {"status": "ok", "message": "RPPG streaming started"}


@app.post("/stop")
def stop_streaming():
    """Disable RPPG streaming."""
    global _streaming_enabled
    with _state_lock:
        _streaming_enabled = False
    room_workers.sync()
    return {"status": "ok", "message": "RPPG streaming stopped"}


@app.get("/status")
def get_status():
    """Get current streaming status."""
    with _state_lock:
        enabled = _streaming_enabled
    return {"enabled": enabled}


def is_streaming_enabled() -> bool:
    """Return whether streaming is currently enabled."""
    with _state_lock:
        return _streaming_enabled


# Extra patient rooms: one rPPG process per room, running only while streaming is enabled.
room_workers = RoomWorkers(
    "rppg", lambda room_id: [sys.executable, "-m", "src.app", *sys.argv[1:]], is_streaming_enabled)


def _check_room_id(room_id: str) -> None:
    if not ROOM_ID_RE.match(room_id):
        raise HTTPException(status_code=400, detail="invalid room id")


@app.get("/rooms")
def list_rooms():
    return {"rooms": room_workers.rooms()}


@app.post("/rooms/{room_id}")
def add_room(room_id: str):
    _check_room_id(room_id)
    room_workers.add(room_id)
    return {"room_id": room_id}


@app.delete("/rooms/{room_id}")
def remove_room(room_id: str):
    _check_room_id(room_id)
    room_workers.remove(room_id)
    return {"room_id": room_id}


def start_control_server() -> None:
    """Start the RPPG control server.

    Runs a FastAPI app exposing /start, /stop, /status for the
    aggregator-service to control streaming.
    """
    port = int(os.getenv("RPPG_CONTROL_PORT", "8084"))
    room_workers.clear_snapshots()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    start_control_server()
