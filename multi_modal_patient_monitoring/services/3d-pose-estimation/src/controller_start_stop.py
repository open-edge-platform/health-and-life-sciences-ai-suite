"""
Control server for 3D Pose service - enables start/stop via HTTP
"""
from fastapi import FastAPI, HTTPException
import uvicorn
import threading
import os
import sys

from room_workers import ROOM_ID_RE, RoomWorkers

app = FastAPI(title="3D Pose Control")

# Global state
processing_enabled = False
processing_lock = threading.Lock()

@app.post("/start")
def start_processing():
    """Enable pose processing"""
    global processing_enabled
    with processing_lock:
        processing_enabled = True
    room_workers.sync()
    return {"status": "ok", "message": "3D Pose processing started"}

@app.post("/stop")
def stop_processing():
    """Disable pose processing"""
    global processing_enabled
    with processing_lock:
        processing_enabled = False
    room_workers.sync()
    return {"status": "ok", "message": "3D Pose processing stopped"}

@app.get("/status")
def get_status():
    """Get current processing status"""
    return {"enabled": processing_enabled}

def is_processing_enabled():
    """Check if processing is enabled"""
    with processing_lock:
        return processing_enabled


# Extra patient rooms: one pose process per room, running only while processing is enabled.
room_workers = RoomWorkers(
    "3d-pose", lambda room_id: [sys.executable, *sys.argv, "--source-id", room_id], is_processing_enabled)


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


def start_control_server():
    """Start the control server in a background thread"""
    port = int(os.getenv("CONTROL_PORT", "8083"))
    room_workers.clear_snapshots()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")

if __name__ == "__main__":
    start_control_server()