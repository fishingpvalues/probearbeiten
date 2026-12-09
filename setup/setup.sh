#!/usr/bin/env bash
# Legt das lokale Übungscluster an und simuliert zwei GPU-Nodes mit je 1x nvidia.com/gpu.
# macOS, Linux und Windows (WSL2 oder Git Bash). Für PowerShell gibt es setup.ps1.
#
#   ./setup/setup.sh --vorbereiten   # einmal mit Internet: Images ziehen, Modell laden
#   ./setup/setup.sh                 # Cluster anlegen/prüfen, danach offline nutzbar
set -euo pipefail

cd "$(dirname "$0")/.."   # Repo-Wurzel
CLUSTER=probearbeit
SIM_IMAGE=probearbeit/vllm-sim:0.1
BUILD_BASE=python:3.12-slim
MODEL_FILE=models/Qwen3-0.6B-Q8_0.gguf
MODEL_URL=https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf

images() { grep -v '^#' setup/images.txt | tr -d '\r' | sed '/^[[:space:]]*$/d'; }

for bin in docker kind kubectl; do
  command -v "$bin" >/dev/null || { echo "fehlt: $bin" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "Docker läuft nicht" >&2; exit 1; }

if [ "${1:-}" = "--vorbereiten" ]; then
  for img in $BUILD_BASE $(images); do docker pull -q "$img"; done
  if [ ! -s "$MODEL_FILE" ]; then
    echo "lade $MODEL_FILE ..."
    curl -fL --retry 3 -o "$MODEL_FILE.part" "$MODEL_URL" && mv "$MODEL_FILE.part" "$MODEL_FILE"
  fi
  echo "Vorbereitung fertig. Jetzt ohne Argument starten."
  exit 0
fi

[ -s "$MODEL_FILE" ] || { echo "Modell fehlt: $MODEL_FILE (erst mit --vorbereiten laufen lassen)" >&2; exit 1; }

if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  # absoluter Pfad für extraMounts, relative Pfade verhalten sich je nach Plattform unterschiedlich
  cfg=$(mktemp)
  sed "s#hostPath: ./models#hostPath: $PWD/models#" setup/kind-config.yaml > "$cfg"
  kind create cluster --config "$cfg" --wait 120s
  rm -f "$cfg"
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

# Simulationsschicht: vllm-sim und gpu-operator-sim (ein Image). Der Operator meldet die
# simulierten GPUs an den Nodes an und setzt die Taints, wie GPU-Operator/Device-Plugin.
docker build -q -t "$SIM_IMAGE" sim/ >/dev/null
kind load docker-image --name "$CLUSTER" "$SIM_IMAGE" >/dev/null
echo "geladen: $SIM_IMAGE"
kubectl apply -f setup/simulation.yaml >/dev/null
kubectl -n gpu-operator rollout restart deploy/gpu-operator-sim >/dev/null
kubectl -n gpu-operator rollout status deploy/gpu-operator-sim --timeout=120s >/dev/null
for _ in $(seq 1 60); do
  n=$(kubectl get nodes -l node-role/gpu=true -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' | grep -c '^[1-9]' || true)
  [ "$n" -ge 2 ] && break
  sleep 1
done

# Vorab gezogene Images ins Cluster laden, damit am Tag kein Registry-Zugriff nötig ist.
for img in $(images); do
  if docker image inspect "$img" >/dev/null 2>&1; then
    kind load docker-image --name "$CLUSTER" "$img" >/dev/null
    echo "geladen: $img"
  else
    echo "nicht lokal vorhanden, wird bei Bedarf gezogen: $img"
  fi
done

echo
kubectl get nodes \
  -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,CPU:.status.allocatable.cpu,MEM:.status.allocatable.memory'
echo
echo "Modelle unter /models auf den Workern:"
docker exec "$CLUSTER-worker" ls -lh /models | grep -v '^total'
