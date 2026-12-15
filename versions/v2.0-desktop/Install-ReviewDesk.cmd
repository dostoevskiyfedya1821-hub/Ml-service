@echo off
setlocal
set "RD_HOME=%~dp0"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $src=$env:RD_HOME; $dest=Join-Path $env:LOCALAPPDATA 'ReviewDesk'; New-Item -ItemType Directory -Force -Path $dest | Out-Null; Copy-Item -LiteralPath (Join-Path $src 'ReviewDesk.html') -Destination $dest -Force; Copy-Item -LiteralPath (Join-Path $src 'ReviewDesk.ico') -Destination $dest -Force; $desktop=[Environment]::GetFolderPath('DesktopDirectory'); $shell=New-Object -ComObject WScript.Shell; $shortcut=$shell.CreateShortcut((Join-Path $desktop 'ReviewDesk.lnk')); $shortcut.TargetPath=Join-Path $dest 'ReviewDesk.html'; $shortcut.WorkingDirectory=$dest; $shortcut.IconLocation=(Join-Path $dest 'ReviewDesk.ico')+',0'; $shortcut.Description='ReviewDesk - ML review analytics'; $shortcut.Save(); Start-Process -FilePath (Join-Path $dest 'ReviewDesk.html')"
if errorlevel 1 (
  echo Shortcut setup failed. Open ReviewDesk.html directly.
  pause
  exit /b 1
)
exit /b 0
