#!/usr/bin/env python3
"""gpu-operator-sim: spielt im Übungscluster das, was GPU-Operator und Device-Plugin auf echten
Nodes tun.

Für jeden Node mit Label `node-role/gpu=true`:
  - meldet `nvidia.com/gpu` als Kapazität (Anzahl aus Label `sim.probearbeit/gpu-count`, Default 1)
  - setzt den Taint `nvidia.com/gpu=present:NoSchedule`
  - meldet eine Karte als defekt ab, wenn `sim.probearbeit/gpu-fault` gesetzt ist (Kapazität 0),
    so wie das Device-Plugin bei einem Xid-Fehler die Karte als unhealthy meldet

Nur Standardbibliothek.
"""
import json
import os
import ssl
import time
import urllib.request
from datetime import datetime

SA = "/var/run/secrets/kubernetes.io/serviceaccount"
BASE = f"https://{os.environ['KUBERNETES_SERVICE_HOST']}:{os.environ.get('KUBERNETES_SERVICE_PORT', '443')}"
CTX = ssl.create_default_context(cafile=f"{SA}/ca.crt")
TAINT = {"key": "nvidia.com/gpu", "value": "present", "effect": "NoSchedule"}
INTERVAL = float(os.environ.get("SYNC_INTERVAL", "3"))


def log(msg):
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def api(method, path, body=None, ctype="application/json"):
    with open(f"{SA}/token") as f:
        token = f.read().strip()
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": ctype})
    with urllib.request.urlopen(req, context=CTX, timeout=10) as r:
        return json.load(r)


def desired_gpus(labels):
    if labels.get("sim.probearbeit/gpu-fault"):
        return 0
    try:
        return int(labels.get("sim.probearbeit/gpu-count", "1"))
    except ValueError:
        return 1


def sync(node):
    name = node["metadata"]["name"]
    labels = node["metadata"].get("labels", {})
    want = desired_gpus(labels)
    have = node["status"].get("capacity", {}).get("nvidia.com/gpu")
    if have != str(want):
        api("PATCH", f"/api/v1/nodes/{name}/status",
            [{"op": "add", "path": "/status/capacity/nvidia.com~1gpu", "value": str(want)}],
            "application/json-patch+json")
        reason = f" (Xid {labels['sim.probearbeit/gpu-fault']}, Karte unhealthy)" if want == 0 else ""
        log(f"{name}: nvidia.com/gpu {have} auf {want}{reason}")

    taints = node["spec"].get("taints") or []
    if not any(t.get("key") == TAINT["key"] and t.get("effect") == TAINT["effect"] for t in taints):
        api("PATCH", f"/api/v1/nodes/{name}", {"spec": {"taints": taints + [TAINT]}},
            "application/strategic-merge-patch+json")
        log(f"{name}: Taint {TAINT['key']}={TAINT['value']}:{TAINT['effect']} gesetzt")


def main():
    log("gpu-operator-sim gestartet")
    while True:
        try:
            for node in api("GET", "/api/v1/nodes?labelSelector=node-role%2Fgpu%3Dtrue")["items"]:
                sync(node)
        except Exception as e:  # noqa: BLE001
            log(f"Fehler: {e}")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
