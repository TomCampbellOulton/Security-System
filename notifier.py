"""
This module is intentionally isolated from the rest of the app so that
OUTBOUND network traffic is confined here and can be disabled entirely.
If you do not import or call anything here, the app is fully offline.
"""
from __future__ import annotations
import json
from typing import Optional


try:
    import requests # If you don't want any network capability, uninstall this package.
except Exception: # pragma: no cover
    requests = None


class Notifier:
    def __init__(self, webhook_url: str|None = None, token: str|None = None):
        self.webhook_url = webhook_url
        self.token = token


    def enabled(self) -> bool:
        return bool(self.webhook_url) and requests is not None


    def send(self, person: str, camera_id: str, timestamp: str):
        if not self.enabled():
            return False
        payload = {"person": person, "camera_id": camera_id, "timestamp": timestamp}
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            resp = requests.post(self.webhook_url, data=json.dumps(payload), headers=headers, timeout=4)
            return 200 <= resp.status_code < 300
        except Exception:
            return False
