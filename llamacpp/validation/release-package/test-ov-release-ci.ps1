# test-ov-release-ci.ps1
#
# Local validation for the windows-openvino release packaging in
# llama.cpp/.github/workflows/release.yml. Mirrors the CI job:
#   1. Configure llama.cpp with -DGGML_OPENVINO=ON -DGGML_BACKEND_DL=ON
#      -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DLLAMA_BUILD_BORINGSSL=ON using the
#      VS 17 2022 generator + vcpkg toolchain (same flags as CI).
#   2. Build ONLY the ggml-openvino target, into a SEPARATE build dir
#      (build\ReleaseOV-CI) so the existing build\ReleaseOV from
#      llamacpp_openvino_build.bat is left intact.
#   3. Run the EXACT pack-step PowerShell from release.yml (copies the OpenVINO
#      + TBB DLLs, cache.json, docs\licensing as openvino-licensing and LICENSE
#      into bin\Release\) and zip the CONTENTS of bin\Release.
#   4. Extract the zip to a clean test folder and check that the package is
#      self-contained:
#        a. the expected files are in it;
#        b. ggml-openvino.dll and the OpenVINO plugins import only DLLs that are
#           in the package or in the Windows system directory
#           (dumpbin /dependents);
#        c. ggml-openvino.dll loads in a child PowerShell with a sanitised PATH
#           (System32 only, no setupvars, no vcpkg, no OpenVINO).
#   5. Optional (-CpuPackageDir): merge the package with an extracted
#      windows-cpu release package the way the "Merge artifacts" step of
#      release-publish.yml does, and run llama-cli.exe --list-devices there
#      with the same sanitised PATH.
#
# The zip has NO llama-cli.exe: the job builds only the backend DLL. llama-server,
# the tools and the CPU backend come from the windows-cpu zip, which the
# "Merge artifacts" step injects into this zip when the release is published.
#
# Last synced with release.yml and release-publish.yml at commit 7258196bf
# (ravi9/llama.cpp, branch dev_backend_openvino).
#
# Pass: exit code 0 -> package is self-contained.
# Fail: exit code 1 -> the verdict lists each missing file or DLL.

[CmdletBinding()]
param(
    [string]$RepoRoot = "C:\llamacpp-bench\llama.cpp",
    [string]$OvRoot   = "C:\Intel\openvino",
    [string]$VcpkgDir = "C:\vcpkg",
    [string]$BuildDir = "build\ReleaseOV-CI",
    [string]$ZipPath  = "C:\llamacpp-bench\test-llama-bin-win-openvino-x64.zip",
    [string]$TestDir  = "C:\llamacpp-bench\test-openvino-extracted",
    # Optional: folder with an extracted llama-<tag>-bin-win-cpu-x64.zip, built
    # from the same llama.cpp commit. Enables step 5; the merge goes to "$TestDir-merged".
    [string]$CpuPackageDir = "",
    [switch]$SkipBuild   # rerun only Pack + Test against an existing $BuildDir
)

$ErrorActionPreference = 'Stop'

function Section($msg) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " $msg" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
}

# The DLL names in the "Image has the following dependencies" block of
# dumpbin /dependents. The delay-load block is skipped: Windows resolves a
# delay-loaded DLL only on first use, so it is not needed to load the image.
function Get-DllImport($dumpbin, $dll) {
    $names   = @()
    $inBlock = $false
    foreach ($line in (& $dumpbin /nologo /dependents $dll)) {
        if     ($line -match 'Image has the following dependencies')                         { $inBlock = $true  }
        elseif ($line -match 'Image has the following delay load dependencies|^\s*Summary')  { $inBlock = $false }
        elseif ($inBlock -and $line -match '^\s+(\S+)\s*$')                                  { $names += $matches[1] }
    }
    if ($LASTEXITCODE -ne 0) { throw "dumpbin /dependents failed on $dll (exit $LASTEXITCODE)" }
    return $names
}

# Walk the import tables from $roots through every imported DLL that is in $dir.
# An import is resolved when the DLL is in $dir (Bundled), is a Windows API set
# (api-ms-win-* / ext-ms-*: a virtual name with no file on disk) or is in
# $systemDir (System). Everything else is Missing.
function Test-DllImport($dumpbin, $dir, $systemDir, [string[]]$roots) {
    $bundled = @{}
    $system  = @{}
    $missing = @()
    $queue   = New-Object System.Collections.Queue
    foreach ($root in $roots) { $bundled[$root.ToLower()] = $true; $queue.Enqueue($root) }
    while ($queue.Count -gt 0) {
        $dll = $queue.Dequeue()
        foreach ($dep in (Get-DllImport $dumpbin (Join-Path $dir $dll))) {
            $key = $dep.ToLower()
            if (Test-Path (Join-Path $dir $dep)) {
                if (-not $bundled.ContainsKey($key)) { $bundled[$key] = $true; $queue.Enqueue($dep) }
            } elseif ($key -match '^(api|ext)-ms-' -or (Test-Path (Join-Path $systemDir $dep))) {
                $system[$key] = $true
            } else {
                $missing += "$dll imports $dep"
            }
        }
    }
    return [pscustomobject]@{
        Bundled = @($bundled.Keys | Sort-Object)
        System  = @($system.Keys  | Sort-Object)
        Missing = $missing
    }
}

# Run a program with PATH reduced to $path, so that a DLL can only come from
# the program's own folder or from Windows itself. Returns exit code + output.
function Invoke-WithPath($path, $exe, [string[]]$arguments, $workDir) {
    $stdoutFile = [System.IO.Path]::GetTempFileName()
    $stderrFile = [System.IO.Path]::GetTempFileName()
    $savedPath  = $env:PATH
    try {
        $env:PATH = $path
        $proc = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $workDir `
                              -NoNewWindow -Wait -PassThru `
                              -RedirectStandardOutput $stdoutFile `
                              -RedirectStandardError  $stderrFile
        return [pscustomobject]@{
            ExitCode = $proc.ExitCode
            StdOut   = (Get-Content $stdoutFile -Raw) -as [string]
            StdErr   = (Get-Content $stderrFile -Raw) -as [string]
        }
    } finally {
        $env:PATH = $savedPath
        Remove-Item $stdoutFile, $stderrFile -Force
    }
}

# -----------------------------------------------------------------------------
# 0. Sanity checks
# -----------------------------------------------------------------------------
Section "Checking prerequisites"

if (-not (Test-Path "$RepoRoot\CMakeLists.txt"))                       { throw "llama.cpp source not found at $RepoRoot" }
if (-not (Test-Path "$OvRoot\setupvars.bat"))                          { throw "OpenVINO toolkit not found at $OvRoot"   }
if (-not (Test-Path "$VcpkgDir\scripts\buildsystems\vcpkg.cmake"))     { throw "vcpkg not found at $VcpkgDir"             }
if ($CpuPackageDir) {
    if (-not (Test-Path "$CpuPackageDir\llama-cli.exe"))               { throw "llama-cli.exe not found in -CpuPackageDir $CpuPackageDir" }
    $CpuPackageDir = (Resolve-Path $CpuPackageDir).Path   # absolute: the script changes to $RepoRoot below
}

# Locate 7z.exe: PATH, then common install locations. Fall back to built-in
# Compress-Archive / Expand-Archive cmdlets if 7z is unavailable.
$SevenZip = $null
$cmd = Get-Command 7z -ErrorAction SilentlyContinue
if ($cmd) {
    $SevenZip = $cmd.Source
} else {
    foreach ($p in @(
        "$env:ProgramFiles\7-Zip\7z.exe",
        "${env:ProgramFiles(x86)}\7-Zip\7z.exe",
        "$env:LOCALAPPDATA\Programs\7-Zip\7z.exe"
    )) {
        if (Test-Path $p) { $SevenZip = $p; break }
    }
}
if ($SevenZip) { Write-Host "  7z found  : $SevenZip" }
else           { Write-Host "  7z found  : (none - will use built-in Compress-Archive / Expand-Archive)" }

$VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $VsWhere)) { throw "vswhere.exe not found - install VS 2022 / Build Tools" }
$VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $VsPath) { throw "No VS install with VC++ x64 tools found" }

Write-Host "  Repo      : $RepoRoot"
Write-Host "  OpenVINO  : $OvRoot"
Write-Host "  vcpkg     : $VcpkgDir"
Write-Host "  VS        : $VsPath"
Write-Host "  Build dir : $RepoRoot\$BuildDir  (separate from existing build\ReleaseOV)"
if ($CpuPackageDir) { Write-Host "  CPU pkg   : $CpuPackageDir" }

Set-Location $RepoRoot

# -----------------------------------------------------------------------------
# 1. Import vcvars64 + setupvars into this PowerShell process
# -----------------------------------------------------------------------------
if (-not $SkipBuild) {
    Section "Importing vcvars64 + OpenVINO setupvars into env"

    $vcvars   = "$VsPath\VC\Auxiliary\Build\vcvars64.bat"
    $tmpBat   = [System.IO.Path]::GetTempFileName() + ".bat"
    $envDump  = [System.IO.Path]::GetTempFileName()
    # Reset PATH to a minimal baseline inside the child cmd so vcvars64.bat +
    # setupvars.bat start from a clean state. Otherwise a bloated parent PATH
    # (e.g. left over from a previous run that already imported these scripts)
    # can push cmd's 8191-char command-line limit and break with
    # "The input line is too long."
    @"
@echo off
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0"
call "$vcvars" > nul
if errorlevel 1 exit /b 1
call "$OvRoot\setupvars.bat" > nul
if errorlevel 1 exit /b 1
set > "$envDump"
"@ | Set-Content $tmpBat -Encoding ASCII

    & cmd /c $tmpBat
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat / setupvars.bat failed" }

    Get-Content $envDump | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
        }
    }
    Remove-Item $tmpBat, $envDump -Force

    # -------------------------------------------------------------------------
    # 2. CMake configure - EXACT same flags as the release.yml CI step
    # -------------------------------------------------------------------------
    Section "CMake configure (CI-equivalent flags)"

    if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }

    # cmake writes informational output to stderr. With $ErrorActionPreference='Stop'
    # and 2>&1, PowerShell turns those lines into NativeCommandError records that
    # terminate the script even on success. Relax error-action around native calls
    # and rely on $LASTEXITCODE for the real status.
    $savedEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $cfgLog = Join-Path $env:TEMP "openvino-ci-cmake-configure.log"
        # VCPKG_APPLOCAL_DEPS is left at its default (ON), as in CI. vcpkg's
        # applocal step is what copies OpenCL.dll next to ggml-openvino.dll; the
        # Pack step does not copy it. The import check in step 7 shows whether
        # OpenCL.dll comes from the package or from System32.
        & cmake -B $BuildDir -G "Visual Studio 17 2022" `
            -A x64 `
            -DCMAKE_BUILD_TYPE=Release `
            -DGGML_OPENVINO=ON `
            -DGGML_BACKEND_DL=ON `
            -DGGML_NATIVE=OFF `
            -DGGML_CPU=OFF `
            -DLLAMA_BUILD_BORINGSSL=ON `
            -DCMAKE_TOOLCHAIN_FILE="$VcpkgDir\scripts\buildsystems\vcpkg.cmake" *>&1 |
            Tee-Object -FilePath $cfgLog
        $cfgExit = $LASTEXITCODE
        if ($cfgExit -ne 0) {
            Write-Host ""
            Write-Host "CMake configure FAILED (exit $cfgExit). Full log: $cfgLog" -ForegroundColor Red
            throw "CMake configure failed"
        }

        # ---------------------------------------------------------------------
        # 3. Build - only the ggml-openvino target, as in CI
        # ---------------------------------------------------------------------
        Section "Building target ggml-openvino"

        $buildLog = Join-Path $env:TEMP "openvino-ci-cmake-build.log"
        & cmake --build $BuildDir --config Release --target ggml-openvino -- /m *>&1 |
            Tee-Object -FilePath $buildLog
        $buildExit = $LASTEXITCODE
        if ($buildExit -ne 0) {
            # Write directly to host so these aren't swallowed by any pipeline redirection
            [Console]::Error.WriteLine("")
            [Console]::Error.WriteLine("================================================================")
            [Console]::Error.WriteLine("CMake build FAILED (exit $buildExit)")
            [Console]::Error.WriteLine("Full log: $buildLog")
            [Console]::Error.WriteLine("================================================================")

            # 1. Grep for actual error markers with context
            [Console]::Error.WriteLine("")
            [Console]::Error.WriteLine("--- error/fatal lines with 3-line context ---")
            $matches = Select-String -Path $buildLog -Pattern 'error |error:|fatal|FAILED\.|exited with code [^0]|MSB\d+:.*error|LNK\d+:|: error C\d+|: error LNK' -Context 3 -CaseSensitive:$false
            if ($matches) {
                $matches | ForEach-Object {
                    [Console]::Error.WriteLine("--- $($_.Filename):$($_.LineNumber) ---")
                    $_.Context.PreContext  | ForEach-Object { [Console]::Error.WriteLine("  $_") }
                    [Console]::Error.WriteLine("> $($_.Line)")
                    $_.Context.PostContext | ForEach-Object { [Console]::Error.WriteLine("  $_") }
                }
            } else {
                [Console]::Error.WriteLine("(no error markers matched)")
            }

            # 2. Print last 150 lines unconditionally
            [Console]::Error.WriteLine("")
            [Console]::Error.WriteLine("--- last 150 lines of build log ---")
            Get-Content $buildLog -Tail 150 | ForEach-Object { [Console]::Error.WriteLine($_) }

            throw "CMake build failed"
        }
    } finally {
        $ErrorActionPreference = $savedEAP
    }
}

# -----------------------------------------------------------------------------
# 4. Pack - same logic as release.yml windows-openvino Pack step
# -----------------------------------------------------------------------------
Section "Pack artifacts (mirrors release.yml windows-openvino Pack step)"

$dest = ".\$BuildDir\bin\Release"
if (-not (Test-Path "$dest\ggml-openvino.dll")) { throw "ggml-openvino.dll not found at $dest - did the build succeed?" }

$ovBin = Join-Path $OvRoot 'runtime\bin\intel64\Release'
Copy-Item -Path (Join-Path $ovBin '*.dll')       -Destination $dest -Force
Copy-Item -Path (Join-Path $ovBin 'cache.json')  -Destination $dest -Force

$tbbBin = Join-Path $OvRoot 'runtime\3rdparty\tbb\bin'
Copy-Item -Path (Join-Path $tbbBin 'tbb*.dll') -Destination $dest -Force

# OpenVINO licensing
$licensingDest = Join-Path $dest 'openvino-licensing'
New-Item -ItemType Directory -Force -Path $licensingDest | Out-Null
Copy-Item -Path (Join-Path $OvRoot 'docs\licensing\*') -Destination $licensingDest -Recurse -Force

Copy-Item LICENSE $dest

# The zip holds the CONTENTS of bin\Release (no Release\ folder inside).
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
if ($SevenZip) {
    & $SevenZip a -snl $ZipPath "$dest\*" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "7z failed" }
} else {
    Compress-Archive -Path "$dest\*" -DestinationPath $ZipPath -Force
}
Write-Host "  Zip created: $ZipPath ($([math]::Round((Get-Item $ZipPath).Length/1MB,1)) MB)"

# -----------------------------------------------------------------------------
# 5. Extract zip to a clean test folder
# -----------------------------------------------------------------------------
Section "Extracting zip to clean test folder"

if (Test-Path $TestDir) { Remove-Item -Recurse -Force $TestDir }
New-Item -ItemType Directory -Path $TestDir -Force | Out-Null
if ($SevenZip) {
    & $SevenZip x $ZipPath -o"$TestDir" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "7z extract failed" }
} else {
    Expand-Archive -Path $ZipPath -DestinationPath $TestDir -Force
}

Write-Host "  Extracted to: $TestDir"
Write-Host "  Files: $(@(Get-ChildItem -Path $TestDir -File).Count)"

$ovDll      = Join-Path $TestDir 'ggml-openvino.dll'
$systemDir  = Join-Path $env:SystemRoot 'System32'
$systemPath = "$systemDir;$env:SystemRoot"   # the sanitised PATH of steps 8 and 9
$failures   = @()                            # one line per problem; empty = PASS

# -----------------------------------------------------------------------------
# 6. Expected files - what the build and the Pack step put in the package
# -----------------------------------------------------------------------------
Section "Checking the package content"

$expected = @(
    'ggml-openvino.dll',               # the backend, the only thing this job builds
    'openvino.dll',                    # OpenVINO runtime
    'openvino_intel_cpu_plugin.dll',   # OpenVINO device plugins
    'openvino_intel_gpu_plugin.dll',
    'openvino_intel_npu_plugin.dll',
    'tbb12.dll',                       # TBB
    'cache.json',
    'LICENSE',
    'openvino-licensing\*'             # at least one file from docs\licensing
)
foreach ($item in $expected) {
    if (Test-Path (Join-Path $TestDir $item)) {
        Write-Host "  ok       $item"
    } else {
        Write-Host "  MISSING  $item" -ForegroundColor Red
        $failures += "not in the package: $item"
    }
}
if (Test-Path (Join-Path $TestDir '*.exe')) {
    Write-Host "  WARNING: the package contains .exe files; the CI package has none." -ForegroundColor Yellow
    Write-Host "           $BuildDir is probably left from a full build - rerun without -SkipBuild." -ForegroundColor Yellow
}

if (-not (Test-Path $ovDll)) {
    Write-Host ""
    Write-Host "  ggml-openvino.dll is missing - skipping the DLL checks." -ForegroundColor Red
} else {
    # -------------------------------------------------------------------------
    # 7. Import check: every DLL that ggml-openvino.dll and the OpenVINO plugins
    #    import must be in the package or in System32. ggml-openvino.dll imports
    #    openvino.dll; OpenVINO loads the plugin DLLs by name at run time, so
    #    they are extra starting points.
    # -------------------------------------------------------------------------
    Section "Checking DLL imports (dumpbin /dependents)"

    # dumpbin is on PATH after the vcvars64 import; with -SkipBuild take it from the VS install.
    $dumpbin = $null
    $cmd = Get-Command dumpbin -ErrorAction SilentlyContinue
    if ($cmd) {
        $dumpbin = $cmd.Source
    } else {
        $found = Get-ChildItem -Path "$VsPath\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" -ErrorAction SilentlyContinue |
                 Sort-Object FullName | Select-Object -Last 1
        if ($found) { $dumpbin = $found.FullName }
    }

    if (-not $dumpbin) {
        Write-Host "  dumpbin.exe not found - import check skipped, the load test below still runs." -ForegroundColor Yellow
    } else {
        $roots   = @('ggml-openvino.dll') + @(Get-ChildItem -Path $TestDir -Filter 'openvino_*_plugin.dll' | ForEach-Object { $_.Name })
        $imports = Test-DllImport $dumpbin $TestDir $systemDir $roots

        Write-Host "  dumpbin       : $dumpbin"
        Write-Host "  Start from    : $($roots -join ', ')"
        Write-Host "  In the package: $($imports.Bundled -join ', ')"
        Write-Host "  From System32 : $($imports.System -join ', ')"
        Write-Host "                  (not in the package: these must exist on the target machine too)"
        if ($imports.Missing) {
            foreach ($m in $imports.Missing) {
                Write-Host "  MISSING       : $m" -ForegroundColor Red
                $failures += "unresolved import: $m"
            }
        } else {
            Write-Host "  Missing       : (none)"
        }
    }

    # -------------------------------------------------------------------------
    # 8. Load test: load ggml-openvino.dll in a child PowerShell with a
    #    SANITISED PATH (System32 only). This shows that Windows finds every DLL
    #    it needs with no OpenVINO + no vcpkg on PATH.
    #    LoadLibraryEx with LOAD_WITH_ALTERED_SEARCH_PATH searches the folder of
    #    the DLL first. Windows does the same for llama-cli.exe in the released
    #    zip, where the exe and the DLL are in one folder.
    # -------------------------------------------------------------------------
    Section "Loading ggml-openvino.dll with sanitised PATH (System32 only)"

    $probe = @'
Add-Type -Namespace OvCi -Name Loader -MemberDefinition @"
[DllImport("kernel32.dll")]
static extern uint SetErrorMode(uint uMode);
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
static extern IntPtr LoadLibraryExW(string lpLibFileName, IntPtr hFile, uint dwFlags);
// 0 when the DLL loads, else the Win32 error code.
public static int TryLoad(string path) {
    SetErrorMode(0x0001);  // SEM_FAILCRITICALERRORS: no error dialog
    IntPtr h = LoadLibraryExW(path, IntPtr.Zero, 0x00000008);  // LOAD_WITH_ALTERED_SEARCH_PATH
    return h == IntPtr.Zero ? Marshal.GetLastWin32Error() : 0;
}
"@
"LOAD_RESULT=$([OvCi.Loader]::TryLoad('__DLL__'))"
'@
    $probe   = $probe.Replace('__DLL__', $ovDll.Replace("'", "''"))
    $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($probe))
    $psExe   = (Get-Process -Id $PID).Path
    $load    = Invoke-WithPath $systemPath $psExe @('-NoProfile', '-NonInteractive', '-OutputFormat', 'Text', '-EncodedCommand', $encoded) $TestDir

    Write-Host "  PATH used : $systemPath"
    if ($load.StdOut -match 'LOAD_RESULT=(\d+)') {
        $loadError = [int]$matches[1]
        if ($loadError -eq 0) {
            Write-Host "  Result    : loaded"
        } else {
            $loadMessage = (New-Object System.ComponentModel.Win32Exception $loadError).Message
            Write-Host "  Result    : Win32 error $loadError - $loadMessage" -ForegroundColor Red
            if ($loadError -eq 126) {
                Write-Host "              (126 = ERROR_MOD_NOT_FOUND: a DLL that it imports was not found)" -ForegroundColor Red
            }
            $failures += "ggml-openvino.dll does not load with PATH=System32: Win32 error $loadError - $loadMessage"
        }
    } else {
        Write-Host "  Result    : the load probe did not run (exit $($load.ExitCode))" -ForegroundColor Red
        if ($load.StdErr) { Write-Host $load.StdErr }
        $failures += "the load probe for ggml-openvino.dll did not run (exit $($load.ExitCode))"
    }

    # -------------------------------------------------------------------------
    # 9. Optional end-to-end: merge with the windows-cpu package like the
    #    "Merge artifacts" step of release-publish.yml, then let llama-cli.exe
    #    load the backend. That step unzips the windows-cpu zip and adds its
    #    files to the backend zip (zip -r), so for a file that is in both zips
    #    the windows-cpu copy wins.
    # -------------------------------------------------------------------------
    if ($CpuPackageDir) {
        Section "Merging with the windows-cpu package, running llama-cli.exe --list-devices"

        $mergedDir = "$TestDir-merged"
        if (Test-Path $mergedDir) { Remove-Item -Recurse -Force $mergedDir }
        New-Item -ItemType Directory -Path $mergedDir -Force | Out-Null
        Copy-Item -Path (Join-Path $TestDir '*')       -Destination $mergedDir -Recurse -Force
        Copy-Item -Path (Join-Path $CpuPackageDir '*') -Destination $mergedDir -Recurse -Force

        # --list-devices loads every backend DLL next to the exe and prints the
        # devices that are not CPU type. The OpenVINO devices are named OPENVINO<n>.
        $run = Invoke-WithPath $systemPath (Join-Path $mergedDir 'llama-cli.exe') @('--list-devices') $mergedDir

        Write-Host "  Merged to : $mergedDir"
        Write-Host "  PATH used : $systemPath"
        Write-Host "  Exit code : $($run.ExitCode)"
        Write-Host ""
        Write-Host "--- stdout ---" -ForegroundColor DarkGray
        if ($run.StdOut) { Write-Host $run.StdOut } else { Write-Host "(empty)" }
        if ($run.StdErr) {
            Write-Host "--- stderr ---" -ForegroundColor DarkGray
            Write-Host $run.StdErr
        }

        if ($run.ExitCode -eq -1073741515 -or $run.ExitCode -eq 3221225781) {
            $failures += "llama-cli.exe --list-devices: STATUS_DLL_NOT_FOUND (0xC0000135) in the merged package"
        } elseif ($run.ExitCode -ne 0) {
            $failures += "llama-cli.exe --list-devices: exit code $($run.ExitCode) in the merged package"
        } elseif ($run.StdOut -notmatch '(?m)^\s*OPENVINO\d+:') {
            $failures += "llama-cli.exe --list-devices shows no OPENVINO device: the backend did not load in the merged package"
        }
    }
}

# -----------------------------------------------------------------------------
# 10. Verdict
# -----------------------------------------------------------------------------
Section "Verdict"

if ($failures.Count -eq 0) {
    Write-Host "  PASS - package is self-contained (no OpenVINO/vcpkg install required)" -ForegroundColor Green
    if (-not $CpuPackageDir) {
        Write-Host "  Not tested: a run of llama-cli.exe with this backend (needs -CpuPackageDir)."
    }
    exit 0
} else {
    Write-Host "  FAIL - package is not self-contained" -ForegroundColor Red
    foreach ($f in $failures) { Write-Host "    - $f" -ForegroundColor Red }
    exit 1
}
