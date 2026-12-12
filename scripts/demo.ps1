<#
.SYNOPSIS
    Развёртывание и показ проекта MLOps на Windows одной командой.

.DESCRIPTION
    Запуск без аргументов (двойной щелчок по demo.cmd) открывает меню.
    Действия можно вызвать и напрямую:

        demo.cmd setup     развернуть проект: Python 3.12, .venv, пакеты, .env,
                           данные из DVC, обучение модели и запуск в MLflow,
                           база описаний для RAG, Ollama, проверки как в CI
        demo.cmd start     запустить сервис (5500), MLflow UI (5000) и Ollama,
                           открыть браузер
        demo.cmd traffic   отправить квартиры из обучающей выборки, чтобы ожил дашборд
        demo.cmd drift     отправить запросы со сдвигом данных (PSI на дашборде)
        demo.cmd check     ruff + pytest, как в GitHub Actions
        demo.cmd stop      остановить всё, что запустил этот скрипт
        demo.cmd kit -To E:\mlops_kit [-WithOllama] [-LlmModel qwen3:4b]
                           (дома) собрать комплект для компьютера без интернета

    Права администратора не нужны: Python ставится для текущего пользователя,
    Ollama из комплекта запускается без установки.
    Комплект (папка с wheelhouse, python, ollama рядом с проектом) находится сам.
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet('menu', 'setup', 'start', 'traffic', 'drift', 'check', 'stop', 'kit')]
    [string]$Action = 'menu',
    [string]$To,
    [string]$Kit,
    [switch]$WithOllama,
    [string]$LlmModel,
    [string]$Token = 'mlops-demo',
    [int]$Count = 40,
    [switch]$Offline,
    [switch]$SkipTests,
    [switch]$NoBrowser,
    [switch]$Background,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:DVC_NO_ANALYTICS = '1'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvDir = Join-Path $Root '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
# Стадии DVC вызывают `python ...`: это должен быть Python из .venv, а не системный.
$env:VIRTUAL_ENV = $VenvDir
$env:Path = (Join-Path $VenvDir 'Scripts') + ';' + $env:Path
$EnvFile = Join-Path $Root '.env'
$EnvExample = Join-Path $Root '.env.example'
$StateDir = Join-Path $Root '.demo'
# Хранилище DVC (remote) лежит за пределами папки проекта, рядом с ней: см. .dvc/config.
$DvcStore = Join-Path (Split-Path -Parent $Root) 'dvcstore'

$PythonVersion = '3.12.10'
$PythonInstaller = "python-$PythonVersion-amd64.exe"
$PythonUrl = "https://www.python.org/ftp/python/$PythonVersion/$PythonInstaller"
$OllamaZipUrl = 'https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip'

$ServicePort = 5500
$MlflowPort = 5000
$KitOllamaPort = 11435
$EmbedModel = 'nomic-embed-text'
$KitDefaultLlm = 'qwen3:4b,qwen3:1.7b'

$script:IsOnline = $null
$script:OllamaReady = $false

# ---------------------------------------------------------------------------
# Вывод и запуск команд
# ---------------------------------------------------------------------------

function Write-Step([string]$Text) {
    Write-Host ''
    Write-Host "==> $Text" -ForegroundColor Cyan
}

function Write-Ok([string]$Text) { Write-Host "    [ok] $Text" -ForegroundColor Green }

function Write-Warn([string]$Text) { Write-Host "    [!] $Text" -ForegroundColor Yellow }

function Write-Info([string]$Text) { Write-Host "    $Text" }

function Stop-WithError([string]$Text) {
    throw $Text
}

function Invoke-Native {
    # Запускает программу с выводом прямо в консоль и падает при ненулевом коде.
    param([string]$Exe, [string[]]$Arguments, [string]$What)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Stop-WithError "$What (код возврата $LASTEXITCODE)" }
}

function Invoke-Probe {
    # Тихий запуск для проверок: вывод программы или $null, если она упала.
    param([string]$Exe, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Exe @Arguments 2>$null
        if ($LASTEXITCODE -eq 0) { return (($output | Out-String).Trim()) }
        return $null
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Test-Online {
    if ($Offline) { return $false }
    if ($null -ne $script:IsOnline) { return $script:IsOnline }
    try {
        Invoke-WebRequest -Uri 'https://pypi.org/simple/pip/' -Method Head -UseBasicParsing -TimeoutSec 8 | Out-Null
        $script:IsOnline = $true
    } catch {
        $script:IsOnline = $false
    }
    return $script:IsOnline
}

function Save-Download([string]$Url, [string]$Target) {
    $folder = Split-Path -Parent $Target
    if (-not (Test-Path $folder)) { New-Item -ItemType Directory -Path $folder | Out-Null }
    $partial = "$Target.part"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L --fail --retry 3 -o $partial $Url
        if ($LASTEXITCODE -ne 0) { Stop-WithError "Не удалось скачать $Url" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
    }
    Move-Item -Force $partial $Target
}

function Invoke-Json {
    # HTTP-запрос с JSON; ответ декодируется как UTF-8 (в PowerShell 5.1 это не по умолчанию).
    param([string]$Method = 'GET', [string]$Url, [string]$Body, [hashtable]$Headers = @{}, [int]$TimeoutSec = 30)
    $request = @{ Uri = $Url; Method = $Method; UseBasicParsing = $true; TimeoutSec = $TimeoutSec; Headers = $Headers }
    if ($Body) {
        $request.Body = [Text.Encoding]::UTF8.GetBytes($Body)
        $request.ContentType = 'application/json; charset=utf-8'
    }
    $response = Invoke-WebRequest @request
    $text = [Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray())
    if (-not $text) { return $null }
    return ($text | ConvertFrom-Json)
}

function Get-HttpStatus($ErrorRecord) {
    try { return [int]$ErrorRecord.Exception.Response.StatusCode } catch { return 0 }
}

function Test-Port([int]$Port) {
    $client = New-Object Net.Sockets.TcpClient
    try {
        $attempt = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $attempt.AsyncWaitHandle.WaitOne(400)) { return $false }
        $client.EndConnect($attempt)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Wait-Http([string]$Url, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 | Out-Null
            return $true
        } catch {
            Start-Sleep -Milliseconds 700
        }
    }
    return $false
}

function Convert-ToLf([string]$Path) {
    if (-not (Test-Path $Path)) { return }
    $text = [IO.File]::ReadAllText($Path, [Text.Encoding]::UTF8)
    if ($text.Contains("`r`n")) {
        [IO.File]::WriteAllText($Path, $text.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding($false)))
    }
}

function Get-FolderSizeMb([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    $sum = (Get-ChildItem -Path $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    return [math]::Round(($sum / 1MB), 0)
}

# ---------------------------------------------------------------------------
# Настройки .env
# ---------------------------------------------------------------------------

function Get-EnvValue([string]$Key) {
    $pattern = '^\s*' + [regex]::Escape($Key) + '\s*=(.*)$'
    foreach ($file in @($EnvFile, $EnvExample)) {
        if (-not (Test-Path $file)) { continue }
        foreach ($line in [IO.File]::ReadAllLines($file, [Text.Encoding]::UTF8)) {
            if ($line -match $pattern) { return $Matches[1].Trim() }
        }
    }
    return $null
}

function Set-EnvValue([string]$Key, [string]$Value) {
    $lines = New-Object System.Collections.Generic.List[string]
    if (Test-Path $EnvFile) { $lines.AddRange([IO.File]::ReadAllLines($EnvFile, [Text.Encoding]::UTF8)) }
    $pattern = '^\s*' + [regex]::Escape($Key) + '\s*='
    $found = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $pattern) { $lines[$i] = "$Key=$Value"; $found = $true }
    }
    if (-not $found) { $lines.Add("$Key=$Value") }
    # Без BOM: иначе python-dotenv прочитает первый ключ с невидимым символом.
    [IO.File]::WriteAllLines($EnvFile, $lines, (New-Object Text.UTF8Encoding($false)))
}

# ---------------------------------------------------------------------------
# Комплект, Python и пакеты
# ---------------------------------------------------------------------------

function Find-Kit {
    if ($Kit) {
        if (-not (Test-Path $Kit)) { Stop-WithError "Комплект не найден: $Kit" }
        return (Resolve-Path $Kit).Path
    }
    $parent = Split-Path -Parent $Root
    if (Test-Path (Join-Path $parent 'wheelhouse')) { return $parent }
    return $null
}

function Get-PythonInfo([string]$Exe, [string[]]$Prefix) {
    $code = 'import sys; print(sys.version_info[0], sys.version_info[1], sys.executable, sep=''|'')'
    $output = Invoke-Probe $Exe ($Prefix + @('-c', $code))
    if (-not $output) { return $null }
    $parts = ($output -split "`r?`n")[-1].Split('|')
    if ($parts.Count -lt 3) { return $null }
    return [pscustomobject]@{ Major = [int]$parts[0]; Minor = [int]$parts[1]; Path = $parts[2] }
}

function Find-Python312 {
    $candidates = New-Object System.Collections.Generic.List[object]
    $candidates.Add(@{ Exe = 'py'; Prefix = @('-3.12') })
    foreach ($path in @(
            (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'),
            'C:\Program Files\Python312\python.exe',
            'C:\Python312\python.exe')) {
        if (Test-Path $path) { $candidates.Add(@{ Exe = $path; Prefix = @() }) }
    }
    foreach ($command in @(Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
        # Заглушка Microsoft Store открывает магазин вместо запуска Python.
        if ($command.Source -notmatch 'WindowsApps') { $candidates.Add(@{ Exe = $command.Source; Prefix = @() }) }
    }
    foreach ($candidate in $candidates) {
        $info = Get-PythonInfo $candidate.Exe $candidate.Prefix
        if ($info -and $info.Major -eq 3 -and $info.Minor -eq 12) { return $info.Path }
    }
    return $null
}

function Install-Python([string]$KitRoot) {
    $installer = $null
    if ($KitRoot) {
        $fromKit = Join-Path $KitRoot "python\$PythonInstaller"
        if (Test-Path $fromKit) { $installer = $fromKit }
    }
    if (-not $installer) {
        if (-not (Test-Online)) {
            Stop-WithError ("Python 3.12 не найден, интернета нет. Положите $PythonInstaller в папку python " +
                "комплекта или установите Python 3.12 вручную.")
        }
        $installer = Join-Path $env:TEMP $PythonInstaller
        Write-Info "скачиваю $PythonUrl"
        Save-Download $PythonUrl $installer
    }
    $target = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312'
    Write-Info "ставлю Python $PythonVersion для текущего пользователя (без прав администратора): $target"
    $arguments = @('/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=0', 'Include_test=0',
        'Include_doc=0', 'Shortcuts=0', "TargetDir=`"$target`"")
    $process = Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru
    if ($process.ExitCode -ne 0) { Stop-WithError "Установщик Python завершился с кодом $($process.ExitCode)" }
    $exe = Join-Path $target 'python.exe'
    if (-not (Test-Path $exe)) { Stop-WithError "Python не появился в $target" }
    return $exe
}

function Initialize-Venv([string]$Python) {
    if (Test-Path $VenvPython) {
        $minor = Invoke-Probe $VenvPython @('-c', 'import sys; print(sys.version_info[1])')
        if ($minor -eq '12') { Write-Ok '.venv уже есть'; return }
        Write-Warn '.venv скопировано с другого компьютера или повреждено — создаю заново'
        Remove-Item -Recurse -Force $VenvDir
    }
    Invoke-Native $Python @('-m', 'venv', $VenvDir) 'Не удалось создать .venv'
    Write-Ok ".venv создано: $VenvDir"
}

function Install-Packages([string]$KitRoot) {
    $requirements = Join-Path $Root 'requirements-dev.txt'
    $lock = Join-Path $Root 'requirements.lock'
    $wheelhouse = $null
    if ($KitRoot) {
        $candidate = Join-Path $KitRoot 'wheelhouse'
        if (Test-Path $candidate) { $wheelhouse = $candidate }
    }
    $common = @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $requirements)
    if ($wheelhouse) {
        Write-Info "ставлю пакеты из комплекта без интернета: $wheelhouse"
        Invoke-Native $VenvPython ($common + @('--no-index', '--find-links', $wheelhouse)) 'Не удалось поставить пакеты из wheelhouse'
    } elseif (Test-Online) {
        Write-Info 'ставлю пакеты из интернета с точными версиями из requirements.lock'
        Invoke-Native $VenvPython ($common + @('-c', $lock)) ('Не удалось поставить пакеты. Если в сети есть прокси, ' +
            'задайте его: $env:HTTPS_PROXY = ''http://адрес:порт''')
    } else {
        Stop-WithError 'Нет интернета и нет папки wheelhouse из комплекта: пакеты взять неоткуда.'
    }
    Write-Ok 'пакеты установлены'
}

# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

function Get-OllamaUrl {
    $url = Get-EnvValue 'OLLAMA_URL'
    if (-not $url) { $url = 'http://localhost:11434' }
    return $url.TrimEnd('/')
}

function Get-OllamaModels([string]$Url) {
    try {
        $tags = Invoke-Json -Url "$Url/api/tags" -TimeoutSec 3
        return , @($tags.models | ForEach-Object { $_.name })
    } catch {
        return $null
    }
}

function Get-NormalizedModel([string]$Name) {
    if ($Name -notmatch ':') { return "${Name}:latest" }
    return $Name
}

function Test-HasModel($Models, [string]$Name) {
    if ($null -eq $Models) { return $false }
    return ($Models -contains (Get-NormalizedModel $Name))
}

function Find-OllamaExe([string]$KitRoot) {
    if ($KitRoot) {
        $fromKit = Join-Path $KitRoot 'ollama\ollama.exe'
        if (Test-Path $fromKit) { return $fromKit }
    }
    $installed = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path $installed) { return $installed }
    $command = Get-Command ollama.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    return $null
}

function Start-OllamaServer([string]$Exe, [string]$HostPort, [string]$ModelsDir) {
    if (-not (Test-Path $StateDir)) { New-Item -ItemType Directory -Path $StateDir | Out-Null }
    $env:OLLAMA_HOST = $HostPort
    if ($ModelsDir) { $env:OLLAMA_MODELS = $ModelsDir }
    $process = Start-Process -FilePath $Exe -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $StateDir 'ollama.out.log') `
        -RedirectStandardError (Join-Path $StateDir 'ollama.log')
    Set-Content -Path (Join-Path $StateDir 'ollama.pid') -Value $process.Id
    if (-not (Wait-Http "http://$HostPort/api/tags" 45)) {
        Stop-WithError "Ollama не запустилась, см. $(Join-Path $StateDir 'ollama.log')"
    }
}

function Get-RamGb {
    try {
        return [math]::Round(((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB), 0)
    } catch {
        return 8
    }
}

function Select-LlmModel($Models) {
    # Явный выбор (-LlmModel) важнее всего; дальше — модель из .env, если она есть,
    # иначе самая подходящая по объёму памяти из уже скачанных.
    if ($LlmModel) { return $LlmModel }
    $configured = Get-EnvValue 'OLLAMA_LLM_MODEL'
    if (Test-HasModel $Models $configured) { return $configured }
    $ram = Get-RamGb
    if ($ram -ge 16) { $order = @('qwen3:8b', 'qwen3:4b', 'qwen3:1.7b') }
    elseif ($ram -ge 8) { $order = @('qwen3:4b', 'qwen3:1.7b', 'qwen3:8b') }
    else { $order = @('qwen3:1.7b', 'qwen3:4b') }
    foreach ($name in $order) { if (Test-HasModel $Models $name) { return $name } }
    if ($Models) {
        foreach ($name in $Models) { if ($name -notmatch 'embed') { return $name } }
    }
    return $configured
}

function Initialize-Ollama([string]$KitRoot, [switch]$NoPull) {
    # Готова ли Ollama считать эмбеддинги: от этого зависит, строить ли векторную базу.
    $script:OllamaReady = $false
    $exe = Find-OllamaExe $KitRoot
    $kitModels = $null
    if ($KitRoot) {
        $candidate = Join-Path $KitRoot 'ollama_models'
        if (Test-Path $candidate) { $kitModels = $candidate }
    }
    $kitExe = $KitRoot -and $exe -and ($exe -like "$KitRoot*")

    if ($kitExe) {
        # Своя копия на отдельном порту: не мешает Ollama, если она уже стоит на компьютере.
        $url = "http://127.0.0.1:$KitOllamaPort"
        if ($null -eq (Get-OllamaModels $url)) {
            Write-Info "запускаю Ollama из комплекта на порту $KitOllamaPort"
            Start-OllamaServer $exe "127.0.0.1:$KitOllamaPort" $kitModels
        }
        Set-EnvValue 'OLLAMA_URL' $url
    } else {
        $url = Get-OllamaUrl
        if ($null -eq (Get-OllamaModels $url)) {
            if (-not $exe) {
                Write-Warn 'Ollama не найдена: чат ответит 503, прогноз, MLflow и дашборд работают.'
                Write-Warn 'Чтобы чат работал без интернета, соберите комплект с ключом -WithOllama.'
                return
            }
            $hostPort = ($url -replace '^https?://', '')
            Write-Info "запускаю Ollama: $exe"
            Start-OllamaServer $exe $hostPort $null
        }
    }
    $env:OLLAMA_HOST = ($url -replace '^https?://', '')
    $models = Get-OllamaModels $url

    foreach ($required in @($EmbedModel)) {
        if (Test-HasModel $models $required) { continue }
        if (-not $NoPull -and $exe -and (Test-Online)) {
            Write-Info "скачиваю модель $required"
            Invoke-Native $exe @('pull', $required) "Не удалось скачать $required"
        } else {
            Write-Warn "нет модели эмбеддингов ${required}: чат работать не будет"
        }
    }
    $models = Get-OllamaModels $url
    $llm = Select-LlmModel $models
    if (-not (Test-HasModel $models $llm)) {
        if (-not $NoPull -and $exe -and (Test-Online)) {
            Write-Info "скачиваю модель $llm (несколько гигабайт, это надолго)"
            Invoke-Native $exe @('pull', $llm) "Не удалось скачать $llm"
        } else {
            Write-Warn "модели $llm нет в Ollama: чат ответит 503"
        }
    }
    Set-EnvValue 'OLLAMA_LLM_MODEL' $llm
    $models = Get-OllamaModels $url
    $script:OllamaReady = Test-HasModel $models $EmbedModel
    Write-Ok "Ollama: $url, эмбеддинги $EmbedModel, ответы $llm"
}

function Update-VectorIndex([switch]$Soft) {
    # extract_descriptions.py: тексты объявлений -> SQLite, эмбеддинги nomic-embed-text -> sqlite-vec.
    # Повторный запуск векторизует только новые и изменённые объявления.
    $extract = Join-Path $Root 'extract_descriptions.py'
    if (-not $script:OllamaReady) {
        Write-Warn "Ollama или модель $EmbedModel недоступны: сохраняю только тексты, без векторной базы (чат ответит 503)"
        Invoke-Native $VenvPython @($extract, '--no-embed') 'extract_descriptions.py завершился с ошибкой'
        return
    }
    if ($Soft) {
        & $VenvPython $extract
        if ($LASTEXITCODE -ne 0) { Write-Warn 'векторная база не обновилась: чат может ответить 503' }
        return
    }
    Invoke-Native $VenvPython @($extract) 'extract_descriptions.py: не удалось построить векторную базу'
}

function Invoke-OllamaWarmup {
    $url = Get-OllamaUrl
    $models = Get-OllamaModels $url
    if ($null -eq $models) { return }
    $llm = Get-EnvValue 'OLLAMA_LLM_MODEL'
    if (-not (Test-HasModel $models $llm)) { return }
    Write-Info "загружаю $llm в память, чтобы первый ответ чата был быстрее"
    try {
        $body = @{ model = $llm; prompt = ''; keep_alive = '30m' } | ConvertTo-Json -Compress
        Invoke-Json -Method 'POST' -Url "$url/api/generate" -Body $body -TimeoutSec 240 | Out-Null
        Write-Ok "модель $llm загружена"
    } catch {
        Write-Warn "не удалось заранее загрузить $llm — первый ответ будет дольше"
    }
}

# ---------------------------------------------------------------------------
# Действия
# ---------------------------------------------------------------------------

function Invoke-Setup {
    $started = Get-Date
    $kitRoot = Find-Kit
    if ($kitRoot) { Write-Ok "найден комплект: $kitRoot" }

    try {
        $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Root))
        if ($drive.DriveType -eq 'Removable') {
            Write-Warn 'Проект открыт прямо с флешки: скопируйте папку комплекта на диск компьютера, так в разы быстрее.'
        }
    } catch { }

    Write-Step '1/7 Python 3.12'
    $python = Find-Python312
    if ($python) { Write-Ok "найден $python" } else { $python = Install-Python $kitRoot; Write-Ok "установлен $python" }

    Write-Step '2/7 Виртуальное окружение и пакеты'
    Initialize-Venv $python
    Install-Packages $kitRoot

    Write-Step '3/7 Настройки .env'
    if (-not (Test-Path $EnvFile)) {
        Copy-Item $EnvExample $EnvFile
        Set-EnvValue 'APP_TOKEN' $Token
        Write-Ok ".env создан из .env.example, токен доступа: $Token"
    } else {
        $current = Get-EnvValue 'APP_TOKEN'
        if (-not $current -or $current -eq 'change_me') { Set-EnvValue 'APP_TOKEN' $Token; $current = $Token }
        Write-Ok ".env уже есть, токен доступа: $current"
    }

    Write-Step '4/7 Данные из DVC и пайплайн preprocess -> train'
    $dvc = Join-Path $VenvDir 'Scripts\dvc.exe'
    if (-not (Test-Path (Join-Path $Root '.git'))) {
        Write-Warn 'папки .git нет (проект скачан архивом): включаю режим DVC без git'
        Invoke-Native $dvc @('config', '--local', 'core.no_scm', 'true') 'dvc config'
    }
    if (Test-Path $DvcStore) {
        Write-Info "хранилище DVC: $DvcStore"
        & $dvc pull
        if ($LASTEXITCODE -ne 0) { Write-Warn 'dvc pull получил не все файлы — недостающее пересчитает dvc repro' }
    } else {
        Write-Warn "нет хранилища DVC ${DvcStore}: папка dvcstore из комплекта должна лежать рядом с папкой проекта"
    }
    $xlsx = @(Get-ChildItem -Path (Join-Path $Root 'data') -Filter '*.xlsx' -ErrorAction SilentlyContinue)
    if ($xlsx.Count -eq 0) { Stop-WithError 'В data\ нет выгрузок .xlsx: без них модель не обучить.' }
    Write-Ok "выгрузок в data\: $($xlsx.Count)"
    # --force: пайплайн проходит целиком, и в MLflow появляется свежий запуск с моделью-чемпионом.
    Invoke-Native $dvc @('repro', '--force') 'dvc repro завершился с ошибкой'
    # DVC на Windows пишет YAML с CRLF; содержимое то же, но git показал бы файлы изменёнными.
    foreach ($name in @('dvc.lock', 'data.dvc')) { Convert-ToLf (Join-Path $Root $name) }
    Write-Ok 'модель обучена, запуск записан в MLflow (mlflow.db), алиас champion назначен'

    Write-Step '5/7 Ollama'
    Initialize-Ollama $kitRoot

    Write-Step '6/7 База описаний и векторная база для RAG-чата'
    Update-VectorIndex

    if ($SkipTests) {
        Write-Step '7/7 Проверки пропущены (-SkipTests)'
    } else {
        Write-Step '7/7 Проверки как в CI: ruff + pytest'
        Invoke-Check
    }

    $minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    Write-Host ''
    Write-Host "Готово за $minutes мин. Дальше: пункт 2 меню или demo.cmd start" -ForegroundColor Green
}

function Invoke-Check {
    Invoke-Native $VenvPython @('-m', 'ruff', 'check', '.') 'ruff нашёл замечания'
    Invoke-Native $VenvPython @('-m', 'pytest', '-q') 'pytest: есть упавшие тесты'
    Write-Ok 'ruff и pytest прошли'
}

function Start-Tracked([string]$Name, [string]$Exe, [string[]]$Arguments, [switch]$Visible) {
    if (-not (Test-Path $StateDir)) { New-Item -ItemType Directory -Path $StateDir | Out-Null }
    if ($Visible) {
        $process = Start-Process -FilePath $Exe -ArgumentList $Arguments -WorkingDirectory $Root -PassThru
    } else {
        $process = Start-Process -FilePath $Exe -ArgumentList $Arguments -WorkingDirectory $Root -PassThru `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $StateDir "$Name.out.log") `
            -RedirectStandardError (Join-Path $StateDir "$Name.log")
    }
    Set-Content -Path (Join-Path $StateDir "$Name.pid") -Value $process.Id
}

function Stop-Tracked([string]$Name) {
    $pidFile = Join-Path $StateDir "$Name.pid"
    if (-not (Test-Path $pidFile)) { return $false }
    $processId = (Get-Content $pidFile | Select-Object -First 1).Trim()
    if ($processId) { Invoke-Probe 'taskkill.exe' @('/PID', $processId, '/T', '/F') | Out-Null }
    Remove-Item -Force $pidFile
    return $true
}

function Invoke-Start {
    if (-not (Test-Path $VenvPython) -or -not (Test-Path $EnvFile)) {
        Stop-WithError 'Проект ещё не развёрнут: сначала пункт 1 меню (demo.cmd setup).'
    }
    $kitRoot = Find-Kit

    Write-Step 'Ollama'
    Initialize-Ollama $kitRoot -NoPull
    if ($script:OllamaReady) {
        # После смены версии данных (data-v1/data-v2) векторизуются только новые объявления.
        Write-Step 'Векторная база описаний'
        Update-VectorIndex -Soft
    }

    Write-Step 'MLflow UI и сервис'
    Stop-Tracked 'service' | Out-Null
    Stop-Tracked 'mlflow' | Out-Null
    Start-Sleep -Milliseconds 500
    foreach ($port in @($ServicePort, $MlflowPort)) {
        if (Test-Port $port) { Stop-WithError "Порт $port занят другой программой. Закройте её или перезагрузите компьютер." }
    }
    $mlflow = Join-Path $VenvDir 'Scripts\mlflow.exe'
    Start-Tracked 'mlflow' $mlflow @('ui', '--backend-store-uri', 'sqlite:///mlflow.db', '--host', '127.0.0.1',
        '--port', "$MlflowPort")
    $serviceArgs = @('service\app.py', '--port', "$ServicePort")
    if ($Background) {
        Start-Tracked 'service' $VenvPython $serviceArgs
    } else {
        # Отдельное окно с логами Flask: в нём видно каждый запрос и прогноз.
        Start-Tracked 'service' $VenvPython $serviceArgs -Visible
    }

    if (-not (Wait-Http "http://127.0.0.1:$ServicePort/health" 60)) {
        Stop-WithError 'Сервис не ответил за минуту: посмотрите ошибку в его окне.'
    }
    Write-Ok "сервис: http://127.0.0.1:$ServicePort/"
    if (Wait-Http "http://127.0.0.1:$MlflowPort/" 90) {
        Write-Ok "MLflow UI: http://127.0.0.1:$MlflowPort/"
    } else {
        Write-Warn "MLflow UI не ответил, см. $(Join-Path $StateDir 'mlflow.log')"
    }

    Invoke-OllamaWarmup

    if (-not $NoBrowser) {
        Start-Process "http://127.0.0.1:$ServicePort/"
        Start-Process "http://127.0.0.1:$ServicePort/dashboard"
        Start-Process "http://127.0.0.1:$MlflowPort/"
    }
    Write-Host ''
    Write-Host 'Всё запущено:' -ForegroundColor Green
    Write-Info "форма прогноза и чат   http://127.0.0.1:$ServicePort/"
    Write-Info "дашборд мониторинга    http://127.0.0.1:$ServicePort/dashboard"
    Write-Info "метрики Prometheus     http://127.0.0.1:$ServicePort/metrics"
    Write-Info "MLflow UI              http://127.0.0.1:$MlflowPort/"
    Write-Info "токен доступа          $(Get-EnvValue 'APP_TOKEN')"
}

function Get-NormalListings {
    # Обычный трафик — квартиры из той же выгрузки, на которой училась модель:
    # распределение совпадает с эталоном, и PSI на дашборде остаётся «stable».
    $path = Join-Path $Root 'features\raw_features.csv'
    if (-not (Test-Path $path)) { return @() }
    $rows = Import-Csv -Path $path -Encoding UTF8 | Where-Object {
        $area = [double]$_.area; $price = [double]$_.price
        $area -ge 10 -and $area -le 500 -and $price -ge 500000 -and $price -le 1000000000 -and
        [int]$_.floor -ge 1 -and [int]$_.floor -le [int]$_.total_floors -and [int]$_.rooms -le 10
    }
    return @($rows | Sort-Object { Get-Random } | ForEach-Object {
            @{ area = [double]$_.area; rooms = [int]$_.rooms; floor = [int]$_.floor; total_floors = [int]$_.total_floors }
        })
}

function Invoke-Traffic([switch]$Shifted) {
    $token = Get-EnvValue 'APP_TOKEN'
    $url = "http://127.0.0.1:$ServicePort/api/numbers"
    if (-not (Wait-Http "http://127.0.0.1:$ServicePort/health" 3)) {
        Stop-WithError 'Сервис не запущен: сначала пункт 2 меню (demo.cmd start).'
    }
    $headers = @{ Authorization = "Bearer $token" }
    $payloads = New-Object System.Collections.Generic.List[hashtable]
    if ($Shifted) {
        for ($i = 1; $i -le $Count; $i++) {
            # Огромные квартиры в высотках: распределение далеко от обучающей выборки.
            $total = Get-Random -Minimum 35 -Maximum 60
            $payloads.Add(@{
                    area         = [math]::Round((Get-Random -Minimum 160.0 -Maximum 320.0), 1)
                    rooms        = Get-Random -Minimum 4 -Maximum 7
                    floor        = Get-Random -Minimum 1 -Maximum ($total + 1)
                    total_floors = $total
                })
        }
    } else {
        foreach ($item in (Get-NormalListings)) { $payloads.Add($item) }
        if ($payloads.Count -eq 0) { Stop-WithError 'Нет features\raw_features.csv: сначала пункт 1 меню (demo.cmd setup).' }
    }

    $prices = New-Object System.Collections.Generic.List[double]
    $failed = 0
    foreach ($payload in $payloads) {
        $body = $payload | ConvertTo-Json -Compress
        try {
            $answer = Invoke-Json -Method 'POST' -Url $url -Body $body -Headers $headers
            $prices.Add([double]$answer.data)
        } catch {
            $failed++
        }
    }
    # Пара заведомо плохих запросов: 401 и 400 видны в логах, но не считаются ошибками 5xx.
    try { Invoke-Json -Method 'POST' -Url $url -Body '{"area": 50}' | Out-Null } catch { }
    try { Invoke-Json -Method 'POST' -Url $url -Body '{"area": -5, "rooms": 2, "floor": 1, "total_floors": 5}' -Headers $headers | Out-Null } catch { }

    $kind = 'обычных'
    if ($Shifted) { $kind = 'со сдвигом данных' }
    Write-Ok "отправлено $($payloads.Count) запросов $kind, ошибок: $failed"
    if ($prices.Count -gt 0) {
        $stats = $prices | Measure-Object -Minimum -Maximum -Average
        Write-Info ("цены: от {0:N0} до {1:N0} руб., в среднем {2:N0}" -f $stats.Minimum, $stats.Maximum, $stats.Average)
    }
    try {
        $snapshot = Invoke-Json -Url "http://127.0.0.1:$ServicePort/api/monitoring"
        $latency = $snapshot.service.latency_ms
        Write-Info ("запросов: {0}, доля 5xx: {1}, p95: {2} мс" -f $snapshot.service.requests_total,
            $snapshot.service.error_rate, $latency.p95)
        if ($snapshot.drift.available) {
            Write-Info ("дрейф: статус {0}, max PSI = {1} (пороги 0.1 и 0.25)" -f $snapshot.drift.status, $snapshot.drift.max_psi)
        }
    } catch {
        Write-Warn 'не удалось прочитать /api/monitoring'
    }
    Write-Info "дашборд: http://127.0.0.1:$ServicePort/dashboard"
}

function Invoke-Stop {
    $stopped = @()
    foreach ($name in @('service', 'mlflow', 'ollama')) {
        if (Stop-Tracked $name) { $stopped += $name }
    }
    if ($stopped.Count -gt 0) { Write-Ok "остановлено: $($stopped -join ', ')" } else { Write-Ok 'ничего не было запущено' }
}

# ---------------------------------------------------------------------------
# Сборка комплекта (дома)
# ---------------------------------------------------------------------------

function Invoke-Kit {
    if (-not $To) { Stop-WithError 'Укажите папку комплекта: demo.cmd kit -To E:\mlops_kit' }
    if (-not (Test-Path $VenvPython)) { Stop-WithError 'Сначала разверните проект на этом компьютере (demo.cmd setup).' }
    $git = Get-Command git.exe -ErrorAction SilentlyContinue
    if (-not $git) { Stop-WithError 'Для сборки комплекта нужен git.' }
    if (-not (Test-Online)) { Stop-WithError 'Для сборки комплекта нужен интернет.' }

    if (-not (Test-Path $To)) { New-Item -ItemType Directory -Path $To | Out-Null }
    $kitRoot = (Resolve-Path $To).Path
    $project = Join-Path $kitRoot 'mlops'

    Write-Step '1/6 Проверяю, что в хранилище DVC есть все версии данных и модели'
    Invoke-Native (Join-Path $VenvDir 'Scripts\dvc.exe') @('push') 'dvc push завершился с ошибкой'

    Write-Step '2/6 Копия репозитория со всеми ветками'
    $branch = (Invoke-Probe $git.Source @('-C', $Root, 'rev-parse', '--abbrev-ref', 'HEAD'))
    if ($branch -ne 'main') { Write-Warn "текущая ветка $branch, а не main: в комплект попадёт она" }
    $dirty = Invoke-Probe $git.Source @('-C', $Root, 'status', '--porcelain', '--untracked-files=no')
    if ($dirty) { Write-Warn 'есть незакоммиченные изменения: в комплект попадёт только закоммиченное' }
    if (Test-Path $project) {
        if (-not $Force) { Stop-WithError "Папка $project уже есть. Удалите её или добавьте -Force." }
        Remove-Item -Recurse -Force $project
    }
    Invoke-Native $git.Source @('clone', '--quiet', '--no-hardlinks', '--branch', $branch, $Root, $project) 'git clone'
    $origin = Invoke-Probe $git.Source @('-C', $Root, 'remote', 'get-url', 'origin')
    if ($origin) { Invoke-Native $git.Source @('-C', $project, 'remote', 'set-url', 'origin', $origin) 'git remote' }
    # В комплекте хранилище лежит рядом с mlops\, как и на машине разработки: .dvc/config ссылается на ../../dvcstore.
    $kitStore = Join-Path $kitRoot 'dvcstore'
    if ((Resolve-Path $DvcStore).Path -ne $kitStore) {
        if (Test-Path $kitStore) { Remove-Item -Recurse -Force $kitStore }
        Copy-Item -Recurse -Force $DvcStore $kitStore
    }
    Write-Ok "репозиторий: $project, хранилище DVC: $kitStore"

    Write-Step '3/6 Пакеты Python для установки без интернета (wheelhouse)'
    $wheelhouse = Join-Path $kitRoot 'wheelhouse'
    Invoke-Native $VenvPython @('-m', 'pip', 'wheel', '--disable-pip-version-check', '-q',
        '-r', (Join-Path $Root 'requirements-dev.txt'), '-c', (Join-Path $Root 'requirements.lock'),
        '-w', $wheelhouse) 'pip wheel завершился с ошибкой'
    Write-Ok "wheelhouse: $(@(Get-ChildItem $wheelhouse -Filter *.whl).Count) пакетов"

    Write-Step "4/6 Установщик Python $PythonVersion"
    $installer = Join-Path $kitRoot "python\$PythonInstaller"
    if (-not (Test-Path $installer)) { Save-Download $PythonUrl $installer }
    Write-Ok $installer

    Write-Step '5/6 Ollama и модели'
    if ($WithOllama) {
        Add-KitOllama $kitRoot
    } else {
        Write-Warn 'пропущено: без -WithOllama чат в институте заработает, только если там есть интернет и Ollama'
    }

    Write-Step '6/6 Инструкция и отчёт'
    foreach ($document in @(Get-ChildItem -Path $Root -Filter '*.docx' -File -ErrorAction SilentlyContinue)) {
        Copy-Item -Force $document.FullName $kitRoot
        Write-Ok "скопирован $($document.Name)"
    }
    Write-KitReadme $kitRoot

    Write-Host ''
    Write-Host "Комплект собран: $kitRoot ($(Get-FolderSizeMb $kitRoot) МБ)" -ForegroundColor Green
    Write-Info 'Скопируйте эту папку целиком на флешку.'
}

function Add-KitOllama([string]$KitRoot) {
    $target = Join-Path $KitRoot 'ollama'
    $exe = Join-Path $target 'ollama.exe'
    if (-not (Test-Path $exe)) {
        $installed = Join-Path $env:LOCALAPPDATA 'Programs\Ollama'
        if (Test-Path (Join-Path $installed 'ollama.exe')) {
            Write-Info "копирую установленную Ollama: $installed"
            Copy-Item -Recurse -Force $installed $target
        } else {
            $zip = Join-Path $KitRoot 'ollama-windows-amd64.zip'
            Write-Info 'скачиваю переносную Ollama (около 1,7 ГБ)'
            if (-not (Test-Path $zip)) { Save-Download $OllamaZipUrl $zip }
            Write-Info 'распаковываю'
            Expand-Archive -Path $zip -DestinationPath $target -Force
            Remove-Item -Force $zip
        }
    }
    if (-not (Test-Path $exe)) { Stop-WithError "ollama.exe не найден в $target" }

    $modelsDir = Join-Path $KitRoot 'ollama_models'
    if (-not (Test-Path $modelsDir)) { New-Item -ItemType Directory -Path $modelsDir | Out-Null }
    $hostPort = "127.0.0.1:$KitOllamaPort"
    $previousHost = $env:OLLAMA_HOST
    $previousModels = $env:OLLAMA_MODELS
    try {
        Start-OllamaServer $exe $hostPort $modelsDir
        $wanted = @($EmbedModel)
        $llmList = $KitDefaultLlm
        if ($LlmModel) { $llmList = $LlmModel }
        $wanted += @($llmList.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        foreach ($model in $wanted) {
            Write-Info "скачиваю модель $model в комплект"
            Invoke-Native $exe @('pull', $model) "Не удалось скачать $model"
        }
        Write-Ok "модели в комплекте: $($wanted -join ', ') ($(Get-FolderSizeMb $modelsDir) МБ)"
    } finally {
        Stop-Tracked 'ollama' | Out-Null
        $env:OLLAMA_HOST = $previousHost
        $env:OLLAMA_MODELS = $previousModels
    }
}

function Write-KitReadme([string]$KitRoot) {
    $text = @"
Комплект для показа проекта MLOps на компьютере без интернета
=============================================================

Состав:
  mlops\                 репозиторий со всеми ветками
  dvcstore\              хранилище DVC (remote) со всеми версиями данных: лежит рядом с mlops\
  wheelhouse\            пакеты Python для установки без интернета
  python\                установщик Python $PythonVersion (ставится без прав администратора)
  ollama\, ollama_models\  переносная Ollama и модели для чата (если комплект собран с -WithOllama)
  *.docx                 отчёт для защиты

На месте:
  1. Скопируйте папку комплекта целиком на диск компьютера (например, на рабочий стол).
     С флешки всё работает в разы медленнее.
  2. Откройте mlops\ и дважды щёлкните demo.cmd.
  3. Пункт 1 - развернуть (5-10 минут, один раз). Пункт 2 - запустить и открыть браузер.
  4. Пункт 3 - оживить дашборд запросами, пункт 4 - показать дрейф данных.
  5. Токен доступа для формы и API: $Token

Если Windows спросит, разрешить ли запуск: "Подробнее" -> "Выполнить в любом случае".
Если demo.cmd не запускается совсем, откройте PowerShell в папке mlops и выполните:
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\demo.ps1
"@
    $path = Join-Path $KitRoot 'README.txt'
    [IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding($true)))
    Write-Ok $path
}

# ---------------------------------------------------------------------------
# Меню и точка входа
# ---------------------------------------------------------------------------

function Invoke-Action([string]$Name) {
    switch ($Name) {
        'setup' { Invoke-Setup }
        'start' { Invoke-Start }
        'traffic' { Invoke-Traffic }
        'drift' { Invoke-Traffic -Shifted }
        'check' { Invoke-Check }
        'stop' { Invoke-Stop }
        'kit' { Invoke-Kit }
    }
}

function Show-Menu {
    while ($true) {
        Write-Host ''
        Write-Host 'Проект MLOps: прогноз стоимости квартиры' -ForegroundColor Cyan
        Write-Host '  1  Развернуть проект (один раз, 5-10 минут)'
        Write-Host '  2  Запустить сервис, MLflow UI и Ollama, открыть браузер'
        Write-Host '  3  Отправить обычные запросы: квартиры из выборки (дашборд оживёт, дрейфа нет)'
        Write-Host "  4  Отправить $Count запросов со сдвигом данных (показать дрейф)"
        Write-Host '  5  Проверки как в CI: ruff + pytest'
        Write-Host '  6  Остановить всё (после этого счётчики и дрейф начнутся с нуля)'
        Write-Host '  0  Выход'
        $choice = Read-Host 'Пункт'
        $map = @{ '1' = 'setup'; '2' = 'start'; '3' = 'traffic'; '4' = 'drift'; '5' = 'check'; '6' = 'stop' }
        if ($choice -eq '0') { return }
        if (-not $map.ContainsKey($choice)) { continue }
        try {
            Invoke-Action $map[$choice]
        } catch {
            Write-Host ''
            Write-Host "ОШИБКА: $($_.Exception.Message)" -ForegroundColor Red
        }
    }
}

if ($Action -eq 'menu') {
    Show-Menu
    exit 0
}

try {
    Invoke-Action $Action
    exit 0
} catch {
    Write-Host ''
    Write-Host "ОШИБКА: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
