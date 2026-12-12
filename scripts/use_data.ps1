<#
.SYNOPSIS
    Переключение версии данных DVC: теги data-v1 (3 выгрузки) и data-v2 (5 выгрузок).

.DESCRIPTION
    git checkout data-v1 -- data.dvc возвращает описание датасета для тега,
    dvc pull data.dvc забирает сами выгрузки из хранилища dvcstore, а ключ
    -Repro сразу пересобирает пайплайн: preprocess -> train -> MLflow.
    На старых данных метрики хуже — это видно в MLflow и в отчёте train.

.EXAMPLE
    powershell -File scripts\use_data.ps1 -Version v1 -Repro
#>
param(
    [Parameter(Mandatory)]
    [ValidateSet('v1', 'v2')]
    [string]$Version,
    [switch]$Repro
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Стадии DVC вызывают `python ...`: это должен быть Python из .venv, а не системный.
$env:VIRTUAL_ENV = Join-Path $Root '.venv'
$env:Path = (Join-Path $Root '.venv\Scripts') + ';' + $env:Path

$tag = "data-$Version"
$dvc = Join-Path $Root '.venv\Scripts\dvc.exe'
if (-not (Test-Path $dvc)) {
    throw 'Проект не развёрнут: сначала demo.cmd setup или задача «1. Развернуть проект».'
}

Write-Host "==> версия данных $tag" -ForegroundColor Cyan
git checkout $tag -- data.dvc
if ($LASTEXITCODE -ne 0) { throw "Нет тега ${tag}: он создаётся в ветке dvc" }

& $dvc pull data.dvc
if ($LASTEXITCODE -ne 0) { throw "dvc pull не смог забрать данные версии $tag из хранилища dvcstore" }

$files = @(Get-ChildItem -Path (Join-Path $Root 'data') -Filter '*.xlsx' -ErrorAction SilentlyContinue)
Write-Host "выгрузок в data\: $($files.Count)" -ForegroundColor Green

if ($Repro) {
    Write-Host '==> переобучение на этих данных (preprocess -> train -> MLflow)' -ForegroundColor Cyan
    & $dvc repro --force
    if ($LASTEXITCODE -ne 0) { throw 'dvc repro завершился с ошибкой' }
}

Write-Host "готово: данные $tag" -ForegroundColor Green
