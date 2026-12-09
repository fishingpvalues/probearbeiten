# Lokaler Cluster

Voraussetzungen: Docker Desktop (unter Windows mit WSL2), `kind` und `kubectl`. Auf dem Laptop für
heute ist alles installiert und vorbereitet.

```powershell
.\setup\setup.ps1          # Windows PowerShell
.\setup\teardown.ps1       # Cluster löschen
```

```bash
./setup/setup.sh           # WSL, Linux, macOS
./setup/teardown.sh
```

Falls PowerShell das Skript blockiert: `Set-ExecutionPolicy -Scope Process Bypass`.

Das Setup legt den Cluster `probearbeit` an (Kontext `kind-probearbeit`) und kann jederzeit erneut
laufen. Mit `-Vorbereiten` bzw. `--vorbereiten` lädt es Images und Modell aus dem Internet, das ist
auf diesem Laptop schon passiert.

| Node | Rolle |
|---|---|
| `probearbeit-control-plane` | Control Plane |
| `probearbeit-worker` | Node für allgemeine Dienste, ohne GPU |
| `probearbeit-worker2`, `probearbeit-worker3` | GPU-Nodes, je 4x RTX PRO 6000 Blackwell (simuliert) |

Bereit liegen:

- `/models/Qwen3.5-2B-Q4_K_M.gguf` auf jedem Worker (lokal im Ordner `models/`), Quelle:
  https://huggingface.co/unsloth/Qwen3.5-2B-GGUF
- Images im Cluster: `probearbeit/vllm-sim:0.1` und `curlimages/curl:8.11.1`. Alles Weitere
  ziehst du aus dem Internet.
- mittwald AI-Hosting: `https://llm.aihosting.mittwald.de/v1`

Ein metrics-server ist nicht installiert, `kubectl top` funktioniert also nicht.
