@echo off
setlocal
set "SRC=%~dp0ReviewDesk.html"
set "DESK=%USERPROFILE%\Desktop"
set "LNK=%DESK%\ReviewDesk.url"
>"%LNK%" echo [InternetShortcut]
>>"%LNK%" echo URL=file:///%SRC:\=/%
>>"%LNK%" echo IconFile=%~dp0ReviewDesk.ico
>>"%LNK%" echo IconIndex=0
echo Ярлык создан: %LNK%
start "" "%SRC%"
endlocal
