@echo off
setlocal
if not defined LOCALAPPDATA goto fail
set "root=%LOCALAPPDATA%\SurfaceRxyZxyAnalyzer"
if defined SURFACE_ANALYZER_PROFILE_ROOT set "root=%SURFACE_ANALYZER_PROFILE_ROOT%"
set "dest=%root%\module_extensions\bow-saddle"
if not exist "%~dp0bow-saddle\extension.json" goto fail
if not exist "%~dp0bow-saddle\__init__.py" goto fail
if exist "%dest%" (
 echo Already installed. Move the old bow-saddle folder outside module_extensions first.
 pause
 exit /b 1
)
mkdir "%dest%" || goto fail
copy /y "%~dp0bow-saddle\__init__.py" "%dest%\" >nul || goto fail
copy /y "%~dp0bow-saddle\extension.json" "%dest%\" >nul || goto fail
echo Installed. Restart Surface Analyzer V5.1.8.
pause
exit /b 0
:fail
echo Install failed. Extract the entire ZIP and check the README.
pause
exit /b 1
