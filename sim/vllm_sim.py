#!/usr/bin/env python3
"""vllm-sim: simulierter `vllm serve` für ein Cluster ohne echte GPUs.

Rechnet beim Start wie vLLM aus, ob Gewichte und KV-Cache in den (simulierten) GPU-Speicher
passen, und bricht mit den gleichen Fehlermeldungen ab wie vLLM. Läuft der Start durch, leitet
der Dienst OpenAI-Requests an SIM_BACKEND_URL weiter (z. B. euren llama.cpp-Service).

Was simuliert wird:
  - sichtbare GPUs: Limit `nvidia.com/gpu` des Containers, oder NVIDIA_VISIBLE_DEVICES auf GPU-Node
  - GPU-Speicher: Node-Label `nvidia.com/gpu.memory` (MiB), geteilt mit anderen vllm-sim-Pods
  - Gewichte, KV-Cache, Tensor-Parallel, Quantisierung, `--max-model-len`
  - Ladezeit abhängig von Modellgröße (Server lauscht erst danach, wie bei vLLM)
  - GPU-Fehler: Node-Label `sim.probearbeit/gpu-fault` lässt laufende Pods abstürzen

Nur Standardbibliothek, damit das Image offline gebaut werden kann.
"""
import argparse
import http.client
import http.server
import json
import os
import socketserver
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from typing import NoReturn

GIB = 1024**3
FAULT_LABEL = "sim.probearbeit/gpu-fault"

# Öffentliche Werte aus den config.json der Modelle auf Hugging Face.
# params: Gesamtparameter, embed: Parameter in Embedding + LM-Head (bleiben bei Quantisierung BF16)
MODELS = {
    "Qwen/Qwen3-0.6B": dict(params=0.596e9, layers=28, kv_heads=8, head_dim=128, hidden=1024, vocab=151936, tied=True, max_pos=40960),
    "Qwen/Qwen3-8B": dict(params=8.19e9, layers=36, kv_heads=8, head_dim=128, hidden=4096, vocab=151936, tied=False, max_pos=40960),
    "Qwen/Qwen3-32B": dict(params=32.8e9, layers=64, kv_heads=8, head_dim=128, hidden=5120, vocab=151936, tied=False, max_pos=40960),
    "Qwen/Qwen3-30B-A3B": dict(params=30.5e9, layers=48, kv_heads=4, head_dim=128, hidden=2048, vocab=151936, tied=False, max_pos=40960),
    "Qwen/Qwen3-235B-A22B": dict(params=235e9, layers=94, kv_heads=4, head_dim=128, hidden=4096, vocab=151936, tied=False, max_pos=40960),
    "meta-llama/Llama-3.1-8B-Instruct": dict(params=8.03e9, layers=32, kv_heads=8, head_dim=128, hidden=4096, vocab=128256, tied=False, max_pos=131072),
}
QUANT_SUFFIX = {"-FP8": "fp8", "-AWQ": "awq", "-GPTQ-Int4": "gptq"}
BYTES_PER_PARAM = {"bf16": 2.0, "fp8": 1.02, "awq": 0.53, "gptq": 0.53}

# Speicher, den vLLM außerhalb von Gewichten und KV-Cache belegt (Aktivierungen, CUDA-Graphs, NCCL)
OVERHEAD_GIB = 1.8
CUDA_GRAPH_GIB = 0.5
DRIVER_RESERVED_GIB = 0.5


def log(level, msg):
    ts = datetime.now().strftime("%m-%d %H:%M:%S")
    print(f"{level} {ts} [vllm-sim] {msg}", flush=True)


def fail(exc, msg, code=1) -> NoReturn:
    print("Traceback (most recent call last):\n  ...", file=sys.stderr)
    print(f"{exc}: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


# ---------------------------------------------------------------- Kubernetes

class Kube:
    SA = "/var/run/secrets/kubernetes.io/serviceaccount"

    def __init__(self):
        host = os.environ.get("KUBERNETES_SERVICE_HOST")
        if not host or not os.path.exists(f"{self.SA}/token"):
            self.ok = False
            return
        self.ok = True
        self.base = f"https://{host}:{os.environ.get('KUBERNETES_SERVICE_PORT', '443')}"
        self.ctx = ssl.create_default_context(cafile=f"{self.SA}/ca.crt")
        with open(f"{self.SA}/namespace") as f:
            self.namespace = f.read().strip()

    def get(self, path):
        with open(f"{self.SA}/token") as f:
            token = f.read().strip()
        req = urllib.request.Request(self.base + path, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, context=self.ctx, timeout=5) as r:
            return json.load(r)


def parse_quantity(q):
    try:
        return int(q)
    except (TypeError, ValueError):
        return 0


def gpu_view(kube, util_of_args, only_earlier=True):
    """Liefert (sichtbare GPUs, GPU-Speicher GiB, belegt GiB durch andere, node, pod)."""
    if not kube.ok:
        fail("RuntimeError", "vllm-sim braucht Zugriff auf die Kubernetes-API (ServiceAccount fehlt?)")
    pod_name = os.environ.get("HOSTNAME")
    try:
        pod = kube.get(f"/api/v1/namespaces/{kube.namespace}/pods/{pod_name}")
        node = kube.get(f"/api/v1/nodes/{pod['spec']['nodeName']}")
    except Exception as e:  # noqa: BLE001
        fail("RuntimeError", f"Kubernetes-API nicht lesbar ({e}). setup/simulation.yaml angewendet?")

    labels = node["metadata"].get("labels", {})
    gpu_mem_gib = parse_quantity(labels.get("nvidia.com/gpu.memory")) / 1024
    node_gpus = parse_quantity(node["status"].get("capacity", {}).get("nvidia.com/gpu"))

    me = container_of(pod)
    limit = parse_quantity((me.get("resources", {}).get("limits") or {}).get("nvidia.com/gpu"))
    env = {e["name"]: e.get("value") for e in me.get("env", []) or []}
    if limit > 0:
        visible = limit
    elif env.get("NVIDIA_VISIBLE_DEVICES") not in (None, "", "void", "none") and node_gpus > 0:
        # Ohne Device-Plugin-Zuteilung sieht der Container alle Karten des Nodes (echtes Verhalten
        # der NVIDIA Container Runtime, und ein bekanntes Sicherheitsproblem).
        visible = node_gpus
    else:
        visible = 0

    # Speicher, den andere vllm-sim-Pods auf derselben Karte schon belegen
    used = 0.0
    others = kube.get(f"/api/v1/pods?fieldSelector=spec.nodeName={node['metadata']['name']}")
    for p in others.get("items", []):
        if p["metadata"]["uid"] == pod["metadata"]["uid"]:
            continue
        if p["metadata"].get("deletionTimestamp") or p["status"].get("phase") != "Running":
            continue
        # nur Pods, die vor uns gestartet sind (bei gleicher Sekunde entscheidet der Name)
        if only_earlier and (p["metadata"]["creationTimestamp"], p["metadata"]["name"]) > \
                (pod["metadata"]["creationTimestamp"], pod["metadata"]["name"]):
            continue
        c = container_of(p)
        if not c or not is_sim(c):
            continue
        cst = {s["name"]: s for s in p["status"].get("containerStatuses", [])}
        if "running" not in cst.get(c["name"], {}).get("state", {}):
            continue
        used += util_of_args(c.get("args", []) + c.get("command", [])) * gpu_mem_gib
    return visible, gpu_mem_gib, used, node, pod


def is_sim(c):
    return "vllm-sim" in c.get("image", "")


def container_of(pod):
    for c in pod["spec"]["containers"]:
        if is_sim(c):
            return c
    return pod["spec"]["containers"][0]


def node_fault(node):
    return node["metadata"].get("labels", {}).get(FAULT_LABEL)


# ---------------------------------------------------------------- vLLM-Argumente

def build_parser():
    p = argparse.ArgumentParser(prog="vllm serve", allow_abbrev=False)
    p.add_argument("model_tag", nargs="?")
    p.add_argument("--model")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--served-model-name", nargs="+")
    p.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
    p.add_argument("--pipeline-parallel-size", "-pp", type=int, default=1)
    p.add_argument("--data-parallel-size", "-dp", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--max-model-len", type=str)
    p.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "fp8", "fp8_e4m3", "fp8_e5m2", "bfloat16"])
    p.add_argument("--quantization", "-q")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--api-key")
    # akzeptiert, aber ohne Wirkung in der Simulation
    for flag in ["--enable-prefix-caching", "--no-enable-prefix-caching", "--enable-chunked-prefill",
                 "--no-enable-chunked-prefill", "--enable-auto-tool-choice", "--trust-remote-code",
                 "--disable-log-requests", "--enable-log-requests", "--disable-log-stats",
                 "--enable-expert-parallel", "--async-scheduling"]:
        p.add_argument(flag, action="store_true")
    for flag in ["--tool-call-parser", "--reasoning-parser", "--chat-template", "--generation-config",
                 "--download-dir", "--swap-space", "--block-size", "--seed", "--uvicorn-log-level",
                 "--limit-mm-per-prompt", "--compilation-config", "--speculative-config"]:
        p.add_argument(flag)
    return p


def normalize_argv(argv):
    # Container kann `vllm serve <model> ...` oder `python -m vllm... ` oder nur Flags bekommen
    argv = [a for a in argv if a not in ("vllm", "serve")]
    out = []
    for a in argv:  # --flag=value
        if a.startswith("--") and "=" in a:
            out.extend(a.split("=", 1))
        else:
            out.append(a)
    return out


def util_of_args(argv):
    argv = normalize_argv(argv)
    for i, a in enumerate(argv):
        if a == "--gpu-memory-utilization" and i + 1 < len(argv):
            try:
                return float(argv[i + 1])
            except ValueError:
                pass
    return 0.9


def resolve_model(name, quant_flag):
    base, quant = name, "bf16"
    for suffix, q in QUANT_SUFFIX.items():
        if name.endswith(suffix):
            base, quant = name[: -len(suffix)], q
    if quant_flag:
        quant = {"awq": "awq", "awq_marlin": "awq", "gptq": "gptq", "gptq_marlin": "gptq", "fp8": "fp8"}.get(quant_flag, quant_flag)
        if quant not in BYTES_PER_PARAM:
            fail("ValueError", f"Unknown quantization method: {quant_flag}.")
    if base not in MODELS:
        fail("OSError", f"We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them "
                        f"in the cached files. Check your internet connection or see how to run the library in offline "
                        f"mode.\n(vllm-sim kennt nur: {', '.join(sorted(MODELS))} plus Varianten -FP8, -AWQ, -GPTQ-Int4)")
    return base, quant, MODELS[base]


def parse_len(s, default):
    if s is None:
        return default
    s = s.lower()
    mult = 1024 if s.endswith("k") else 1
    return int(float(s.rstrip("k")) * mult)


# ---------------------------------------------------------------- Startsimulation

def simulate(args, kube):
    name = args.model or args.model_tag
    if not name:
        fail("ValueError", "No model specified.")
    base, quant, m = resolve_model(name, args.quantization)
    served = (args.served_model_name or [name])[0]
    tp, pp = args.tensor_parallel_size, args.pipeline_parallel_size

    log("INFO", f"vllm-sim: simulierter vLLM-Start, keine echte GPU. model={name} quant={quant} tp={tp}")
    if pp > 1 or args.data_parallel_size > 1:
        fail("NotImplementedError", "vllm-sim simuliert keine Pipeline- oder Data-Parallelität über mehrere Pods/Nodes.")

    visible, gpu_mem, used_by_others, node, _ = gpu_view(kube, util_of_args)
    if visible == 0:
        fail("RuntimeError", "Failed to infer device type")
    if node_fault(node):
        fail("RuntimeError", "CUDA error: unknown error\nCUDA kernel errors might be asynchronously reported at some other API call.")
    if tp > visible:
        fail("ValueError", f"The number of required GPUs exceeds the total number of available GPUs in the placement "
                           f"group. (tensor_parallel_size={tp}, available GPUs={visible})")
    if m["kv_heads"] % tp and tp % m["kv_heads"]:
        fail("ValueError", f"Total number of key-value heads ({m['kv_heads']}) must be divisible by tensor parallel size ({tp}).")

    util = args.gpu_memory_utilization
    if not 0 < util <= 1:
        fail("ValueError", f"GPU memory utilization must be within (0, 1]. Got {util}.")
    requested = util * gpu_mem
    free = gpu_mem - used_by_others - DRIVER_RESERVED_GIB
    log("INFO", f"Node {node['metadata']['name']}: {visible}x GPU mit je {gpu_mem:.1f} GiB, frei {free:.2f} GiB")
    if free < requested:
        fail("ValueError", f"Free memory on device ({free:.2f}/{gpu_mem:.2f} GiB) on startup is less than desired GPU "
                           f"memory utilization ({util}, {requested:.2f} GiB). Decrease GPU memory utilization or "
                           f"reduce GPU memory used by other processes.")

    embed = m["vocab"] * m["hidden"] * (1 if m["tied"] else 2)
    weights = ((m["params"] - embed) * BYTES_PER_PARAM[quant] + embed * 2) / GIB
    weights_per_gpu = weights / tp

    load_s = min(30.0, 2 + weights_per_gpu / 2)
    log("INFO", f"Starting to load model {name}...")
    time.sleep(load_s)
    # zweiter Blick nach dem Laden: Pods, die gleichzeitig gestartet sind, belegen jetzt auch Speicher
    _, _, used_now, _, _ = gpu_view(kube, util_of_args, only_earlier=False)
    if used_now + requested > gpu_mem - DRIVER_RESERVED_GIB:
        fail("torch.OutOfMemoryError", f"CUDA out of memory. Tried to allocate {requested:.2f} GiB. GPU 0 has a total "
                                       f"capacity of {gpu_mem:.2f} GiB of which {max(0.0, gpu_mem - used_now):.2f} GiB "
                                       f"is free. Process has {used_now:.2f} GiB memory in use by other processes.")
    if weights_per_gpu > requested:
        fail("torch.OutOfMemoryError", f"CUDA out of memory. Tried to allocate {weights_per_gpu - requested + 0.5:.2f} GiB. "
                                       f"GPU 0 has a total capacity of {gpu_mem:.2f} GiB of which "
                                       f"{max(0.0, requested - weights_per_gpu):.2f} GiB is free.")
    log("INFO", f"Loading weights took {load_s:.2f} seconds")
    log("INFO", f"Model loading took {weights_per_gpu:.4f} GiB memory and {load_s + 1.2:.6f} seconds")

    overhead = OVERHEAD_GIB + (0 if args.enforce_eager else CUDA_GRAPH_GIB)
    kv_gib = requested - weights_per_gpu - overhead
    if kv_gib <= 0:
        fail("ValueError", "No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when "
                           "initializing the engine.")
    kv_bytes = 1 if args.kv_cache_dtype.startswith("fp8") else 2
    per_token = 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * kv_bytes / tp
    kv_tokens = int(kv_gib * GIB / per_token) // 16 * 16
    log("INFO", f"Available KV cache memory: {kv_gib:.2f} GiB")
    log("INFO", f"GPU KV cache size: {kv_tokens:,} tokens")

    max_len = parse_len(args.max_model_len, m["max_pos"])
    if max_len > m["max_pos"]:
        fail("ValueError", f"User-specified max_model_len ({max_len}) is greater than the derived max_model_len "
                           f"(max_position_embeddings={m['max_pos']} in model's config.json).")
    if max_len > kv_tokens:
        need = max_len * per_token / GIB
        fail("ValueError", f"To serve at least one request with the models's max seq len ({max_len}), ({need:.2f} GiB "
                           f"KV cache is needed, which is larger than the available KV cache memory ({kv_gib:.2f} GiB). "
                           f"Based on the available memory, the estimated maximum model length is {kv_tokens}. Try "
                           f"increasing `gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine.")
    log("INFO", f"Maximum concurrency for {max_len:,} tokens per request: {kv_tokens / max_len:.2f}x")
    if not args.enforce_eager:
        time.sleep(2)
        log("INFO", "Graph capturing finished in 2 secs, took 0.50 GiB")
    return served, max_len, node["metadata"]["name"]


# ---------------------------------------------------------------- HTTP

class Proxy(http.server.BaseHTTPRequestHandler):
    served = "model"
    max_len = 0
    api_key = None
    backend = os.environ.get("SIM_BACKEND_URL", "").rstrip("/")
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        log("INFO", f'{self.client_address[0]} "{self.requestline}" {a[1] if len(a) > 1 else ""}')

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        if not self.api_key or self.path in ("/health", "/ping", "/version"):
            return True
        if self.headers.get("Authorization") == f"Bearer {self.api_key}":
            return True
        self.send_json(401, {"error": "Unauthorized"})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path in ("/health", "/ping"):
            return self.send_json(200, {})
        if self.path == "/version":
            return self.send_json(200, {"version": "sim"})
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [
                {"id": self.served, "object": "model", "owned_by": "vllm", "max_model_len": self.max_len}]})
        self.send_json(404, {"detail": "Not Found"})

    def do_POST(self):
        if not self.authorized():
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return self.send_json(400, {"error": {"message": "invalid JSON", "type": "BadRequestError", "code": 400}})
        if body.get("model") not in (None, self.served):
            return self.send_json(404, {"error": {"message": f"The model `{body.get('model')}` does not exist.",
                                                  "type": "NotFoundError", "param": None, "code": 404}})
        if not self.backend:
            return self.send_json(503, {"error": {"message": "vllm-sim: SIM_BACKEND_URL ist nicht gesetzt, "
                                                             "kein Backend für die Antwort."}})
        u = urllib.parse.urlparse(self.backend)
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        try:
            conn = conn_cls(u.hostname or "", u.port, timeout=600)
            headers = {"Content-Type": "application/json"}
            if os.environ.get("SIM_BACKEND_API_KEY"):
                headers["Authorization"] = f"Bearer {os.environ.get('SIM_BACKEND_API_KEY')}"
            conn.request("POST", u.path + self.path, body=raw, headers=headers)
            r = conn.getresponse()
        except OSError as e:
            return self.send_json(502, {"error": {"message": f"vllm-sim: Backend {self.backend} nicht erreichbar: {e}"}})
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        conn.close()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def watch_faults(kube, node_name):
    while True:
        time.sleep(5)
        try:
            node = kube.get(f"/api/v1/nodes/{node_name}")
        except Exception:  # noqa: BLE001
            continue
        fault = node_fault(node)
        if fault:
            log("ERROR", f"NVRM: Xid (PCI:0000:41:00): {fault}, GPU has fallen off the bus.")
            print("RuntimeError: CUDA error: unspecified launch failure", file=sys.stderr, flush=True)
            os._exit(1)


def main():
    args = build_parser().parse_args(normalize_argv(sys.argv[1:]))
    kube = Kube()
    served, max_len, node_name = simulate(args, kube)
    threading.Thread(target=watch_faults, args=(kube, node_name), daemon=True).start()
    Proxy.served, Proxy.max_len, Proxy.api_key = served, max_len, args.api_key or os.environ.get("VLLM_API_KEY")
    if not Proxy.backend:
        log("WARNING", "SIM_BACKEND_URL nicht gesetzt, Completions antworten mit 503")
    log("INFO", f"Starting vLLM API server on http://{args.host}:{args.port}")
    Server((args.host, args.port), Proxy).serve_forever()


if __name__ == "__main__":
    main()
