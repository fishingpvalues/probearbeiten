# Probearbeit: AI Platform Engineer bei mittwald

Schön, dass du da bist!

## Die Aufgabe

Eine Agentur möchte Open-Source-LLMs über eine OpenAI-kompatible API nutzen. Sie braucht stabile
Antwortzeiten, auch wenn mehrere Leute gleichzeitig arbeiten, und eine Ausweichlösung, falls ein
Modell ausfällt. Baue dafür in deinem lokalen Kubernetes-Cluster eine kleine Plattform und finde
heraus, was sie leistet.

Was uns interessiert:

- **Modell im Cluster:** ein LLM, das im Cluster läuft und über eine OpenAI-kompatible API
  erreichbar ist, zum Beispiel mit llama.cpp.
- **Gateway:** ein Proxy davor, der ein lokales Modell und ein Modell aus unserer öffentlichen API
  unter eigenen Namen anbietet und bei einem Ausfall ausweicht, zum Beispiel mit LiteLLM.
- **Messen:** Wie entwickeln sich Time to First Token und Durchsatz bei mehreren parallelen
  Nutzern? Was passiert, wenn jemand nebenbei einen sehr langen Prompt schickt?
- **GPU-Planung:** Die Agentur möchte `Qwen/Qwen3-32B` (laut Doku mit
  `--tensor-parallel-size 2`) und zweimal `Qwen/Qwen3-8B` auf den beiden GPU-Nodes betreiben.
  Geht das? Und reicht eine 48-GB-Karte für `Qwen/Qwen3-32B` mit 32k Kontext und rund 20
  gleichzeitigen Nutzern?

Wie du vorgehst, welche Werkzeuge du nimmst und womit du anfängst, entscheidest du. Du musst nicht
alles schaffen. Eine gut begründete Teillösung ist uns lieber als eine vollständige, die du nicht
erklären kannst. Nutze alles, was du sonst auch nutzt, KI-Assistenten eingeschlossen, und frag uns
jederzeit.

## Umgebung

Alles läuft lokal auf diesem Laptop in einem [kind](https://kind.sigs.k8s.io/)-Cluster. Auf unsere
Cluster hast du keinen Zugriff, und du brauchst ihn auch nicht. Internet hast du.

```bash
./setup/setup.sh        # macOS, Linux, WSL, Git Bash
.\setup\setup.ps1       # PowerShell
```

Das Setup kannst du jederzeit erneut laufen lassen. `teardown` löscht den Cluster.

| Node | Rolle | Labels |
|---|---|---|
| `probearbeit-worker` | CPU | `node-role/cpu=true` |
| `probearbeit-worker2`, `probearbeit-worker3` | je 1x `nvidia.com/gpu`, 48 GB, simuliert | `node-role/gpu=true`, `nvidia.com/gpu.product`, `nvidia.com/gpu.memory` |

Echte GPUs gibt es hier nicht. Damit sich der Cluster trotzdem wie ein GPU-Cluster verhält, laufen
zwei Simulationen mit (Quellcode unter `sim/`):

- **`gpu-operator-sim`** meldet `nvidia.com/gpu` an den GPU-Nodes an und setzt den Taint
  `nvidia.com/gpu=present:NoSchedule`, so wie GPU-Operator und Device-Plugin auf echter Hardware.
- **`probearbeit/vllm-sim:0.1`** verhält sich beim Start wie `vllm serve`: gleiche Argumente,
  gleiche Speicherrechnung für Gewichte und KV-Cache, gleiche Fehlermeldungen. Läuft der Start
  durch, leitet es Requests an `SIM_BACKEND_URL` weiter (Basis-URL ohne `/v1`), zum Beispiel an
  dein lokales Modell. Es kennt `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B`,
  `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-235B-A22B` und `meta-llama/Llama-3.1-8B-Instruct`, jeweils
  auch mit `-FP8`, `-AWQ` und `-GPTQ-Int4`.

Außerdem bereit:

- `Qwen3-0.6B-Q8_0.gguf` unter `/models` auf jedem Worker
- Images im Cluster: `ghcr.io/ggml-org/llama.cpp:server-b13119`, `ghcr.io/berriai/litellm:v1.113.0`,
  `curlimages/curl:8.11.1`, andere kannst du aus dem Internet ziehen
- unsere öffentliche AI-Hosting-API unter `https://llm.aihosting.mittwald.de/v1`. Den API-Key
  bekommst du von uns. Er gilt nur heute und gehört nicht ins Repo, in kein Image und in kein
  Manifest im Klartext. Bitte schick darüber keine personenbezogenen Daten.

## Zum Schluss

Leg deine Ergebnisse unter `arbeit/` ab. Danach zeigst du uns, was du gebaut und herausgefunden
hast, wie du vorgegangen bist und was du als Nächstes machen würdest. Folien brauchst du nicht.
