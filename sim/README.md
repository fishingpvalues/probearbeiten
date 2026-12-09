# GPU-Simulation

Der Laptop hat keine GPUs. Damit Kubernetes und vLLM trotzdem so reagieren wie auf echter
Hardware, laufen zwei kleine Programme mit. Beide stehen hier im Quellcode.

## gpu-operator-sim

Läuft im Namespace `gpu-operator` und übernimmt, was auf echten Nodes GPU Operator und
Device-Plugin tun: Es meldet an jedem Node mit `nvidia.com/gpu.present=true` die Ressource
`nvidia.com/gpu` an, in der Anzahl aus `nvidia.com/gpu.count`.

Labels der GPU-Nodes:

```text
nvidia.com/gpu.present=true
nvidia.com/gpu.product=NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition
nvidia.com/gpu.memory=97887      # MiB je Karte, wie nvidia-smi sie meldet
nvidia.com/gpu.count=4
```

## vllm-sim

Image `probearbeit/vllm-sim:0.1`, Entrypoint `vllm serve`, lauscht wie vLLM auf Port 8000. Es nimmt die Argumente von `vllm serve`,
rechnet aus, ob Gewichte und KV-Cache in den Speicher der zugeteilten Karten passen, und bricht mit
den Meldungen ab, die auch vLLM ausgeben würde. Läuft der Start durch, beantwortet es
OpenAI-Requests, indem es sie an `SIM_BACKEND_URL` weiterleitet.

```text
Client ──> vllm-sim "Qwen/Qwen3.5-122B-A10B-FP8"   (GPU-Node: Speicher, Start, Fehler wie echt)
               │
               └──> kleines Modell auf der CPU      (liefert die eigentlichen Antworten)
```

Die Simulation sagt dir, ob ein Modell auf die Karten passt und wie viel KV-Cache bleibt. Sie sagt
nichts über Durchsatz, Latenz oder Antwortqualität des großen Modells: Die kommen vom kleinen
Stellvertreter.

```yaml
containers:
  - name: vllm
    image: probearbeit/vllm-sim:0.1
    args: ["Qwen/Qwen3.5-35B-A3B-FP8", "--max-model-len", "32K"]
    env:
      - name: SIM_BACKEND_URL           # Basis-URL eines OpenAI-kompatiblen Servers, ohne /v1
        value: http://mein-modell:8080
      - name: SIM_BACKEND_API_KEY       # optional, falls das Backend einen Key braucht
        valueFrom: {secretKeyRef: {name: ..., key: ...}}
    resources:
      limits:
        nvidia.com/gpu: 1
```

Was simuliert wird:

- **Sichtbare Karten:** so viele, wie der Container über `nvidia.com/gpu` zugeteilt bekommt. Die
  Karten eines Nodes sind 0 bis 3, Pods mit Limit bekommen sie von oben (3, 2, ...) in
  Startreihenfolge. Ohne
  Limit, aber mit `NVIDIA_VISIBLE_DEVICES` sieht er die genannten Karten (`all` = alle des Nodes),
  ohne dass der Scheduler davon weiß. Das ist auch auf echter Hardware so.
- **Speicher pro Karte:** Gewichte, KV-Cache und Overhead von vLLM. Teilen sich mehrere Pods eine
  Karte, zählt, was die anderen schon belegen.
- **Vereinfachung:** Bei Qwen3.5 (hybride Attention) zählt nur der KV-Cache der Attention-Schichten.
  Den Zustand der linearen Schichten pro Sequenz rechnet die Simulation nicht mit, echte Werte
  liegen also etwas darunter.
- **Startverhalten:** Laden dauert je nach Modellgröße, der Server lauscht erst danach.
- Flags, die für die Speicherrechnung keine Rolle spielen, werden angenommen und im Log als
  „ohne Wirkung in der Simulation“ gemeldet.

Bekannte Modelle, jeweils auch mit den Endungen `-FP8`, `-AWQ` und `-GPTQ-Int4`:

```text
Qwen/Qwen3.5-2B   Qwen/Qwen3.5-35B-A3B   Qwen/Qwen3.5-122B-A10B
Qwen/Qwen3-0.6B   Qwen/Qwen3-8B   Qwen/Qwen3-32B   Qwen/Qwen3-30B-A3B   Qwen/Qwen3-235B-A22B
meta-llama/Llama-3.1-8B-Instruct
```

Endpunkte: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/metrics`.
