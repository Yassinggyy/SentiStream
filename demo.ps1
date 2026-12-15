<#
SentiStream : démonstration en une commande (soutenance).
  1. ouvre le tableau de bord Streamlit dans le navigateur (http://localhost:8501) ;
  2. lance le flux temps réel avec un « bad buzz » simulé ; l'onglet « Temps réel » se met à jour seul.

Usage :
  .\demo.ps1                     # source fichiers JSON, 5 minutes, bad buzz à 90 s
  .\demo.ps1 -Kafka              # même démo avec Kafka (Docker Desktop doit être lancé)
  .\demo.ps1 -Duration 180 -BuzzAt 60
Si PowerShell refuse le script : powershell -ExecutionPolicy Bypass -File .\demo.ps1
#>
param(
    [int]$Duration = 300,
    [int]$BuzzAt = 90,
    [switch]$Kafka
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Url($url) {
    try { Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

# 1. tableau de bord (réutilisé s'il tourne déjà)
if (Test-Url "http://localhost:8501") {
    Write-Host "[demo] tableau de bord déjà lancé"
} else {
    Write-Host "[demo] lancement du tableau de bord..."
    Start-Process python -ArgumentList "-m", "streamlit", "run", "dashboard/app.py",
        "--server.port", "8501", "--server.headless", "true" -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
    for ($i = 0; $i -lt 30 -and -not (Test-Url "http://localhost:8501"); $i++) { Start-Sleep 1 }
}
Start-Process "http://localhost:8501"

# 2. Kafka (optionnel)
$source = "file"
if ($Kafka) {
    $source = "kafka"
    Write-Host "[demo] démarrage du broker Kafka (docker compose)..."
    # docker écrit ses messages d'état sur stderr : PowerShell 5.1 les prendrait pour des erreurs
    $ErrorActionPreference = "Continue"
    docker compose up -d 2>&1 | ForEach-Object { "$_" }
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) { throw "Docker ne répond pas : lancez Docker Desktop puis relancez la démo." }
    for ($i = 0; $i -lt 30; $i++) {
        if ((Test-NetConnection localhost -Port 9092 -WarningAction SilentlyContinue).TcpTestSucceeded) { break }
        Start-Sleep 2
    }
}

# 3. flux temps réel
Write-Host "[demo] flux $source : $Duration s, bad buzz à $BuzzAt s. Ouvrez l'onglet « Temps réel »."
Write-Host "[demo] le premier lot prend environ 1 minute (chargement du modèle)."
$env:SPARK_MASTER = "local[4]"
python run_streaming.py --source $source --duration $Duration --buzz-at $BuzzAt
Write-Host "[demo] terminé. Le tableau de bord reste ouvert ; fermez sa fenêtre Python pour l'arrêter."
if ($Kafka) { Write-Host "[demo] pour arrêter Kafka : docker compose down" }
