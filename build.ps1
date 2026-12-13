[CmdletBinding()]
param(
    [ValidateSet('CPU', 'CUDA')]
    [string]$Backend = 'CPU',
    [ValidateSet('Release', 'Debug')]
    [string]$Configuration = 'Release'
)

$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$logDirectory = Join-Path $repoRoot '.logs'
$buildName = if ($Backend -eq 'CUDA') {
    'cuda-' + $Configuration.ToLowerInvariant()
}
else {
    $Configuration.ToLowerInvariant()
}
$buildDirectory = Join-Path (Join-Path $repoRoot '.builds') $buildName
$installDirectory = Join-Path (Join-Path $repoRoot '.dist') 'install'

try {
    $null = New-Item -ItemType Directory -Path $logDirectory -Force -ErrorAction Stop
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $buildDirectory) -Force -ErrorAction Stop
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $installDirectory) -Force -ErrorAction Stop
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not prepare build directories: $($_.Exception.Message)")
    exit 1
}

$started = [DateTimeOffset]::Now
$timestamp = $started.ToString('yyyy-MM-dd_HH-mm-ss')
$logPath = Join-Path $logDirectory "${timestamp}_build_${Backend}.log"
$suffix = 1
while (Test-Path -LiteralPath $logPath) {
    $logPath = Join-Path $logDirectory "${timestamp}_build_${Backend}_$suffix.log"
    $suffix++
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
try {
    $script:LogWriter = New-Object System.IO.StreamWriter($logPath, $false, $utf8)
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not create build log '$logPath': $($_.Exception.Message)")
    exit 1
}
$script:LogWriter.AutoFlush = $true

function Write-BuildLog {
    param(
        [string]$Level,
        [string]$Stage,
        [string]$Message
    )

    $now = [DateTimeOffset]::Now
    $line = "[$($now.ToString('yyyy-MM-dd HH:mm:ss.fffzzz'))] [$Level] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    Write-Host $Message
}

function Invoke-LoggedCommand {
    param(
        [string]$Executable,
        [string]$Stage,
        [string[]]$Arguments
    )

    Write-BuildLog -Level 'INFO' -Stage $Stage -Message (
        $Executable + ' ' + ($Arguments -join ' ')
    )
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Executable @Arguments 2>&1 | ForEach-Object {
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $_.Exception.Message
            }
            else {
                $_.ToString()
            }
            $level = 'INFO'
            if ($line -match '(?i)(fatal error|cmake error|errors while running ctest|error [A-Z]+\d+)') {
                $level = 'ERROR'
            }
            elseif ($line -match '(?i)(warning [A-Z]+\d+|cmake warning|^\s*--\s*warning:)') {
                $level = 'WARN'
            }
            Write-BuildLog -Level $level -Stage $Stage -Message $line
        }
        $commandExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($commandExitCode -ne 0) {
        throw "$Executable $Stage failed with exit code $commandExitCode."
    }
}

$exitCode = 0
$stage = 'configure'
$script:LogWriter.WriteLine('============================================================================')
$script:LogWriter.WriteLine(' Nemotron ASR Build Log')
$script:LogWriter.WriteLine(" Backend:      $Backend")
$script:LogWriter.WriteLine(" Configuration: $Configuration")
$script:LogWriter.WriteLine(' Encoding:     UTF-8')
$script:LogWriter.WriteLine('============================================================================')
Write-BuildLog -Level 'START' -Stage 'build' -Message 'Build started'

try {
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        throw 'CMake was not found on PATH.'
    }

    $cuda = if ($Backend -eq 'CUDA') { 'ON' } else { 'OFF' }
    $configureArguments = @(
        '-S', $repoRoot,
        '-B', $buildDirectory,
        "-DCMAKE_INSTALL_PREFIX=$installDirectory",
        "-DCMAKE_BUILD_TYPE=$Configuration",
        '-DBUILD_TESTING=ON',
        '-DGGML_BUILD_TESTS=OFF',
        "-DGGML_CUDA=$cuda"
    )
    Write-BuildLog -Level 'INFO' -Stage 'build' -Message "Build directory: $buildDirectory"
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'configure' -Arguments $configureArguments

    $stage = 'build'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'build' -Arguments @(
        '--build', $buildDirectory,
        '--config', $Configuration,
        '--parallel'
    )

    $stage = 'test'
    Invoke-LoggedCommand -Executable 'ctest' -Stage 'test' -Arguments @(
        '--test-dir', $buildDirectory,
        '-C', $Configuration,
        '--output-on-failure'
    )

    $stage = 'install'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'install' -Arguments @(
        '--install', $buildDirectory,
        '--config', $Configuration,
        '--prefix', $installDirectory
    )

    $stage = 'package-configure'
    $consumerBuildDirectory = Join-Path (Join-Path $repoRoot '.builds') 'package-consumer'
    Invoke-LoggedCommand -Executable 'cmake' -Stage $stage -Arguments @(
        '-S', (Join-Path $repoRoot 'tests/package-consumer'),
        '-B', $consumerBuildDirectory,
        "-DCMAKE_PREFIX_PATH=$installDirectory"
    )

    $stage = 'package-build'
    Invoke-LoggedCommand -Executable 'cmake' -Stage $stage -Arguments @(
        '--build', $consumerBuildDirectory,
        '--config', $Configuration,
        '--parallel'
    )
}
catch {
    $exitCode = 1
    Write-BuildLog -Level 'ERROR' -Stage $stage -Message $_.Exception.Message
}
finally {
    $duration = [DateTimeOffset]::Now - $started
    $result = if ($exitCode -eq 0) { 'SUCCESS' } else { 'FAILED' }
    $elapsed = '{0:00}:{1:00}:{2:00}' -f [math]::Floor($duration.TotalHours), $duration.Minutes, $duration.Seconds
    Write-BuildLog -Level $result -Stage 'build' -Message "Build finished [Duration: $elapsed] [exit=$exitCode]"
    $script:LogWriter.Dispose()
}

Write-Host "[INFO] Build log saved to: $logPath"
exit $exitCode
