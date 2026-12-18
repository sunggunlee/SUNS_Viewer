# Run inside a clean Windows Python 3.11 build environment after installing . and PyInstaller 6.
param(
    [string]$Python = "python",
    [string]$Build = (Join-Path (Get-Location) 'build\windows'),
    [string]$Output = (Join-Path (Get-Location) 'dist'),
    [switch]$ReuseApp
)
$ErrorActionPreference = "Stop"
$source = (Get-Item -LiteralPath "$PSScriptRoot\..").FullName
$null = New-Item -ItemType Directory -Force -Path $Build, $Output
$Build = (Resolve-Path -LiteralPath $Build).Path
$Output = (Resolve-Path -LiteralPath $Output).Path
$folder = Join-Path $Build 'win-dist\SUNS Viewer'
if (-not $ReuseApp) {
    $opts = @()
    foreach ($file in @('suns_worker.py','suns_recording.py')) {
        $opts += "--add-data=$source\$file" + ":."
    }
    $opts += "--add-data=$source\suns_resources:suns_resources"
    & $Python -m PyInstaller --onedir --windowed --name "SUNS Viewer" --noupx --specpath $Build --workpath "$Build\pyi" --distpath "$Build\win-dist" --collect-binaries imageio_ffmpeg --collect-data imageio_ffmpeg @opts "$source\suns_viewer.py"
    if ($LASTEXITCODE -ne 0) {throw 'Viewer build failed'}
}
if (-not (Test-Path -LiteralPath "$folder\SUNS Viewer.exe")) {throw 'Missing Windows viewer'}
Copy-Item -Path "$source\DETECTION.md","$source\README.md","$source\suns_resources\NOTICE.md" -Destination $folder
$archive = Join-Path $Build "viewer.zip"
$setup = Join-Path $Output "SUNS-Viewer-0.3.1-Setup.exe"
@'
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
import sys
folder=Path(sys.argv[1])
with ZipFile(sys.argv[2],"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
    for f in folder.rglob("*"):
        if f.is_file():
            z.write(f,f.relative_to(folder).as_posix())
'@ | & $Python -B - $folder $archive
if ($LASTEXITCODE -ne 0) {throw 'Archive creation failed'}
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $csc /nologo /target:winexe /platform:x64 /optimize+ /r:Microsoft.CSharp.dll /r:System.Windows.Forms.dll /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "/resource:$archive,Viewer.zip" "/out:$setup" "$PSScriptRoot\Install.cs"
if ($LASTEXITCODE -ne 0) {throw 'Installer build failed'}
Get-Item -LiteralPath $setup | Select-Object Name,Length
