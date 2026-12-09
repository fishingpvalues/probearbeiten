# Legt das lokale Übungscluster an und simuliert zwei GPU-Nodes mit je 1x nvidia.com/gpu.
# Windows (PowerShell 5.1 oder 7, Docker Desktop). Gleiche Schritte wie setup.sh.
#
#   .\setup\setup.ps1 -Vorbereiten   # einmal mit Internet: Images ziehen, Modell laden
#   .\setup\setup.ps1                # Cluster anlegen/prüfen, danach offline nutzbar
param([switch]$Vorbereiten)
$ErrorActionPreference = 'Stop'

Set-Location (Join-Path $PSScriptRoot '..')   # Repo-Wurzel
$Cluster   = 'probearbeit'
$SimImage  = 'probearbeit/vllm-sim:0.1'
$BuildBase = 'python:3.12-slim'
$ModelFile = 'models/Qwen3-0.6B-Q8_0.gguf'
$ModelUrl  = 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf'

# Bewusst ohne param()-Block: so landen Flags wie -o unverändert in $args
function Invoke-Checked {
  $exe, $rest = $args
  $out = & $exe @rest
  if ($LASTEXITCODE -ne 0) { throw "$exe $rest fehlgeschlagen (exit $LASTEXITCODE)" }
  $out
}

function Get-Images {
  Get-Content 'setup/images.txt' | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') }
}

foreach ($bin in 'docker', 'kind', 'kubectl') {
  if (-not (Get-Command $bin -ErrorAction SilentlyContinue)) { throw "fehlt: $bin" }
}
docker info *> $null
if ($LASTEXITCODE -ne 0) { throw 'Docker läuft nicht' }

if ($Vorbereiten) {
  foreach ($img in @($BuildBase) + @(Get-Images)) { Invoke-Checked docker pull -q $img | Out-Null; "gezogen: $img" }
  if (-not (Test-Path $ModelFile) -or (Get-Item $ModelFile).Length -eq 0) {
    "lade $ModelFile ..."
    $ProgressPreference = 'SilentlyContinue'   # sonst ist Invoke-WebRequest in PS 5.1 sehr langsam
    Invoke-WebRequest -Uri $ModelUrl -OutFile "$ModelFile.part"
    Move-Item -Force "$ModelFile.part" $ModelFile
  }
  'Vorbereitung fertig. Jetzt ohne -Vorbereiten starten.'
  return
}

if (-not (Test-Path $ModelFile)) { throw "Modell fehlt: $ModelFile (erst mit -Vorbereiten laufen lassen)" }

$clusters = @(kind get clusters 2>$null)
if ($clusters -notcontains $Cluster) {
  # absoluter Pfad für extraMounts, mit / statt \ (Docker Desktop versteht C:/...)
  $models = (Resolve-Path 'models').Path -replace '\\', '/'
  $cfg = New-TemporaryFile
  (Get-Content 'setup/kind-config.yaml') -replace 'hostPath: ./models', "hostPath: $models" | Set-Content -Path $cfg -Encoding ascii
  Invoke-Checked kind create cluster --config $cfg.FullName --wait 120s
  Remove-Item $cfg
}
Invoke-Checked kubectl config use-context "kind-$Cluster" | Out-Null

# Simulationsschicht: vllm-sim und gpu-operator-sim (ein Image). Der Operator meldet die
# simulierten GPUs an den Nodes an und setzt die Taints, wie GPU-Operator/Device-Plugin.
Invoke-Checked docker build -q -t $SimImage sim/ | Out-Null
Invoke-Checked kind load docker-image --name $Cluster $SimImage | Out-Null
"geladen: $SimImage"
Invoke-Checked kubectl apply -f setup/simulation.yaml | Out-Null
Invoke-Checked kubectl -n gpu-operator rollout restart deploy/gpu-operator-sim | Out-Null
Invoke-Checked kubectl -n gpu-operator rollout status deploy/gpu-operator-sim --timeout=120s | Out-Null
for ($i = 0; $i -lt 60; $i++) {
  $alloc = kubectl get nodes -l node-role/gpu=true -o 'jsonpath={range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
  if (@($alloc | Where-Object { $_ -match '^[1-9]' }).Count -ge 2) { break }
  Start-Sleep -Seconds 1
}

foreach ($img in Get-Images) {
  docker image inspect $img *> $null
  if ($LASTEXITCODE -eq 0) {
    Invoke-Checked kind load docker-image --name $Cluster $img | Out-Null
    "geladen: $img"
  } else {
    "nicht lokal vorhanden, wird bei Bedarf gezogen: $img"
  }
}

''
kubectl get nodes -o 'custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,CPU:.status.allocatable.cpu,MEM:.status.allocatable.memory'
''
'Modelle unter /models auf den Workern:'
docker exec "$Cluster-worker" ls -lh /models
