# Probearbeit: AI Platform Engineer bei mittwald

Hallo und schön, dass du da bist!

Heute arbeitest du ca. 4,5 Stunden an einer Aufgabe aus unserem Alltag im AI-Hosting:
ein LLM in Kubernetes bereitstellen, ein Gateway davorsetzen, messen und GPU-Kapazität planen.
Am Ende stellst du uns in 30 Minuten vor, was du gemacht hast.

Du musst nicht alles schaffen. Uns interessiert, wie du vorgehst, was du priorisierst und wie du
Entscheidungen begründest. Eine sauber begründete halbe Lösung ist mehr wert als eine ganze, die du nicht verstehst.

## Ablauf

| Zeit | Was |
|---|---|
| 0:00 | Begrüßung, Umgebung starten (ca. 15 min) |
| 0:15 | Teil A: Modell bereitstellen (ca. 60 min) |
| 1:15 | Teil B: Gateway (ca. 45 min) |
| 2:00 | Pause |
| 2:15 | Teil C: Messen (ca. 60 min) |
| 3:15 | Teil D: GPU-Planung (ca. 45 min) |
| 4:00 | Vorstellung und Gespräch (ca. 30 min) |

Die Zeiten sind Richtwerte. Wenn du hängen bleibst, frag uns oder mach weiter.
Die Teile bauen aufeinander auf. Arbeite sie der Reihe nach ab.

## Spielregeln

- Erlaubt ist alles, was du im Alltag auch nutzen würdest: Doku, Suchmaschine, Hugging Face,
  KI-Assistenten. Jede Zeile, die du abgibst, solltest du erklären können.
- Fragen sind ausdrücklich erwünscht. Wir sitzen in der Nähe und helfen, wenn etwas an der
  Umgebung klemmt.
- Für echte GPU-Inferenz bekommst du einen API-Key für unsere öffentliche AI-Hosting-API. Er gilt
  nur heute. Bitte nicht ins Repo, nicht in ein Image und nicht im Klartext in ein Manifest.
- Schick über die API keine personenbezogenen oder vertraulichen Daten. Die Anfragen laufen über
  unsere normale Produktinfrastruktur.

## Worauf wir achten

- **Kubernetes:** Ressourcen, Probes, Platzierung, Umgang mit Secrets
- **Inferenz:** Verständnis davon, was Modellgröße, Quantisierung, Kontext und Parallelität kosten
- **Messen:** belastbare Zahlen statt Bauchgefühl
- **GPU-Planung:** selbst rechnen können, Grenzen erkennen, Alternativen vorschlagen
- **Vorgehen:** priorisieren, Annahmen aufschreiben, Fehler systematisch eingrenzen
- **Kommunikation:** verständlich erklären, was läuft, was nicht und warum

## Umgebung

Alles läuft lokal auf diesem Laptop in einem Kubernetes-Cluster mit [kind](https://kind.sigs.k8s.io/).
Zugriff auf unsere eigenen Cluster hast du nicht und brauchst du nicht. Internet steht dir zur Verfügung.
Es gibt keine echten GPUs. Damit sich der Cluster trotzdem wie ein GPU-Cluster verhält, läuft eine kleine Simulationsschicht mit:

| Node | Rolle | Labels |
|---|---|---|
| `probearbeit-control-plane` | Control Plane | |
| `probearbeit-worker` | CPU-Node | `node-role/cpu=true` |
| `probearbeit-worker2` | GPU-Node, 1x `nvidia.com/gpu` (48 GB, simuliert) | `node-role/gpu=true`, `nvidia.com/gpu.product`, `nvidia.com/gpu.memory` |
| `probearbeit-worker3` | GPU-Node, 1x `nvidia.com/gpu` (48 GB, simuliert) | wie `probearbeit-worker2` |

Eine 48-GB-Karte meldet `nvidia.com/gpu.memory: 46068` (MiB), so viel zeigt auch `nvidia-smi` an.
Ein metrics-server ist nicht installiert, `kubectl top` funktioniert also nicht.

**`gpu-operator-sim`** (Namespace `gpu-operator`) macht, was auf echten Nodes GPU-Operator und
Device-Plugin tun: Er meldet `nvidia.com/gpu` als Ressource an und setzt den Taint
`nvidia.com/gpu=present:NoSchedule`.

**`probearbeit/vllm-sim:0.1`** ist ein Image, das sich beim Start wie `vllm serve` verhält.
Es nimmt die gleichen Argumente, rechnet aus, ob Gewichte und KV-Cache in den (simulierten)
GPU-Speicher passen, und bricht mit den gleichen Fehlermeldungen ab wie vLLM. Es berücksichtigt
auch, wenn mehrere Pods auf dieselbe Karte zugreifen. Läuft der Start durch, leitet es Requests an
`SIM_BACKEND_URL` weiter, zum Beispiel an dein Modell aus Teil A. vLLM-Flags, die für die
Speicherrechnung keine Rolle spielen, nimmt es an und meldet sie im Log als „ohne Wirkung in der
Simulation“.

```yaml
containers:
  - name: vllm
    image: probearbeit/vllm-sim:0.1
    args: ["Qwen/Qwen3-8B", "--max-model-len", "16384"]
    env:
      - name: SIM_BACKEND_URL
        value: http://<dein-llama-service>:<port>   # Basis-URL, ohne /v1
    resources:
      limits:
        nvidia.com/gpu: 1
```

vllm-sim kennt diese Modelle, jeweils auch mit den Endungen `-FP8`, `-AWQ` und `-GPTQ-Int4`:
`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B`, `Qwen/Qwen3-30B-A3B`,
`Qwen/Qwen3-235B-A22B`, `meta-llama/Llama-3.1-8B-Instruct`. Der Quellcode liegt unter `sim/`, falls
du nachsehen willst, was genau simuliert wird.

Außerdem stehen bereit:

- unter `/models` auf jedem Worker: `Qwen3-0.6B-Q8_0.gguf` (610 MB, lokal im Ordner `models/`)
- Images im Cluster: `ghcr.io/ggml-org/llama.cpp:server-b13119`, `ghcr.io/berriai/litellm:v1.113.0`,
  `curlimages/curl:8.11.1`
- öffentliche AI-Hosting-API: `https://llm.aihosting.mittwald.de/v1` (OpenAI-kompatibel)

### Starten

Voraussetzungen: Docker (Docker Desktop, OrbStack, Colima oder Docker Engine), `kind`, `kubectl`.
Auf dem Laptop für heute ist alles vorbereitet.

macOS, Linux, Windows mit WSL2 oder Git Bash:

```bash
./setup/setup.sh       # Cluster anlegen bzw. prüfen
./setup/teardown.sh    # Cluster löschen
```

Windows PowerShell:

```powershell
.\setup\setup.ps1
.\setup\teardown.ps1
```

Falls PowerShell das Skript blockiert: `Set-ExecutionPolicy -Scope Process Bypass`.

Das Setup ist idempotent, du kannst es jederzeit erneut laufen lassen. Mit `--vorbereiten`
(bzw. `-Vorbereiten`) lädt es Images und Modell aus dem Internet, das ist auf diesem Laptop schon
passiert.

## Teil A: Modell bereitstellen

1. Stelle das Modell aus `/models` mit `llama.cpp` als OpenAI-kompatiblen Dienst im Cluster bereit
   (Deployment, Service).
2. Wähle Ressourcen-Requests und -Limits, Probes und den Node bewusst und begründe die Wahl kurz.
3. Zeige mit einem Request auf `/v1/chat/completions`, dass es funktioniert.

## Teil B: Gateway

1. Setze [LiteLLM](https://docs.litellm.ai/) als Proxy vor die Modelle.
2. Nach außen sollen zwei Modellnamen sichtbar sein:
   - `lokal`: dein Modell aus Teil A
   - `gross`: ein Chat-Modell deiner Wahl aus der öffentlichen API (`GET /v1/models` listet auch
     Embedding-, Audio- und OCR-Modelle)
3. Der API-Key für die öffentliche API darf nicht im Repo oder im Image landen.
4. Wenn `gross` nicht erreichbar ist, sollen Anfragen auf `lokal` ausweichen. Zeige, dass das
   funktioniert. Wie du den Ausfall herbeiführst, entscheidest du.

## Teil C: Messen

1. Schreibe ein kleines Lasttest-Skript (Sprache frei), das parallele Streaming-Requests schickt
   und pro Request Time to First Token (TTFT) und Decode-Tokens/s (generierte Tokens nach dem
   ersten Token geteilt durch die Zeit dafür) misst. Ausgabe: jeweils p50 und p95, dazu der
   Gesamtdurchsatz in Tokens/s über alle Requests.
2. Miss `lokal` mit 1, 4 und 8 parallelen Nutzern.
3. Schicke während eines Laufs mit kurzen Prompts zusätzlich einen sehr langen Prompt (mehrere
   tausend Tokens). Was passiert mit der TTFT der kurzen Requests? Warum?
4. Welche Stellschrauben hättest du dafür in vLLM auf einer echten GPU?

## Teil D: GPU-Planung

**Scheduling.** Eine Agentur möchte drei Modelle auf den beiden simulierten GPU-Nodes deines lokalen Clusters:

- Modell X: `Qwen/Qwen3-32B` in BF16, laut Doku mit `--tensor-parallel-size 2`
- Modell Y und Modell Z: je `Qwen/Qwen3-8B`

Schreibe die Deployments mit `vllm-sim` und bring sie im Cluster zum Laufen, soweit das geht.
Was geht nicht? Warum? Welche Optionen gibt es? Wie könnten sich Y und Z eine Karte teilen,
und was spricht dafür oder dagegen?

**Sizing.** Die Agentur möchte `Qwen/Qwen3-32B` mit 32k Kontext für ca. 20 gleichzeitige Nutzer
auf einer 48-GB-Karte.

1. Wie viel Speicher brauchen die Gewichte bei BF16, FP8 und 4-Bit (AWQ/GPTQ)?
2. Wie viel KV-Cache braucht ein Token, wie viel eine volle 32k-Sequenz? Die `config.json` des Modells auf Hugging Face hilft dir weiter.
3. Passt das? Wenn nicht, was schlägst du der Agentur vor?
4. Wie sähe dein `vllm serve`-Aufruf aus?

Rechne zuerst selbst und prüfe dann mit `vllm-sim`. Wenn deine Rechnung und die Simulation auseinanderliegen, woran könnte das liegen?

## Abgabe

Leg alles unter `arbeit/` ab: Manifeste, Skripte, Messergebnisse. Halte in `arbeit/NOTIZEN.md`
fest, was du gemacht hast, welche Annahmen du getroffen hast und was offen ist. Stichpunkte reichen.

## Vorstellung

Zeig uns, was läuft, was nicht und was du als Nächstes machen würdest. Folien brauchst du nicht. Das Terminal und deine Notizen reichen völlig.

Viel Erfolg und viel Spaß!
