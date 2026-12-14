# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keeps one AI worker set (rPPG, 3D pose, AI-ECG) running on the model services for every extra AI room."""

from __future__ import annotations

import logging
import threading
from urllib.parse import urlsplit

import requests

from .ai_ecg_poller import AiEcgPoller
from .devices import DeviceManager, UnknownDevice

log = logging.getLogger(__name__)

AI_ECG = "ai-ecg"


class RoomAi:
    def __init__(self, manager: DeviceManager, service_urls: dict[str, str], ecg_poll_s: float = 1.0,
                 interval_s: float = 5.0):
        self._manager = manager
        self._urls = {name: url.rstrip("/") for name, url in service_urls.items()}
        self._ecg_poll_s = ecg_poll_s
        self._interval = interval_s
        self._unreachable: set[str] = set()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="room-ai")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=10)

    def wake(self) -> None:
        self._wake.set()

    def _run(self) -> None:
        # Periodic, not only on change: the model services start after the gateway and may restart.
        while not self._stop.is_set():
            wanted = {bed.id for bed in self._manager.ai_rooms()}
            for name, url in self._urls.items():
                try:
                    self._sync(name, url, wanted)
                    self._unreachable.discard(name)
                except Exception as exc:
                    if name not in self._unreachable:
                        log.warning("cannot sync room workers on %s (%s): %s", name, url, exc)
                        self._unreachable.add(name)
            self._wake.wait(self._interval)
            self._wake.clear()

    def _sync(self, name: str, url: str, wanted: set[str]) -> None:
        resp = requests.get(f"{url}/rooms", timeout=3)
        resp.raise_for_status()
        current = resp.json()["rooms"]
        for room_id in sorted(wanted - current.keys()):
            resp = requests.post(f"{url}/rooms/{room_id}", timeout=3)
            resp.raise_for_status()
            current[room_id] = resp.json()
            log.info("%s worker requested for %s", name, room_id)
        for room_id in sorted(current.keys() - wanted):
            requests.delete(f"{url}/rooms/{room_id}", timeout=10).raise_for_status()
            log.info("%s worker removed for %s", name, room_id)
        if name == AI_ECG:
            host = urlsplit(url).hostname
            for room_id in wanted:
                self._ensure_poller(room_id, f"http://{host}:{current[room_id]['port']}/predict_stream_next")

    def _ensure_poller(self, room_id: str, url: str) -> None:
        # AI-ECG runs one inference per poll, so this poller is what drives the room's AI-ECG load.
        if self._manager.has_poller(room_id):
            return
        try:
            writer = self._manager.get(room_id).writer
        except UnknownDevice:
            return
        poller = AiEcgPoller(writer, url, self._ecg_poll_s)
        poller.start()
        if not self._manager.attach_poller(room_id, poller):
            poller.stop()
