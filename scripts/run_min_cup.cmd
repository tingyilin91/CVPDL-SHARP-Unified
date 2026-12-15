@echo off
rem One-shot laptop run of --preset demo-8gb-min on the cup photo. Paste back only what it prints.
rem Run from an activated Python env:  cmd /c scripts\run_min_cup.cmd
setlocal
cd /d "%~dp0.."
set "OUT=outputs\teaser_cup_8gb_min2"
set "CACHE=outputs\teaser_cup_8gb_lama\stage2_layered"
if not exist "%OUT%\stage2_layered" mkdir "%OUT%\stage2_layered"

rem VS 2022 x64 + CUDA 12.6 for the gsplat build (skipped if already in a VS x64 prompt)
if defined VSCMD_ARG_TGT_ARCH goto envdone
set "VSDIR=%ProgramFiles%\Microsoft Visual Studio\2022\Community"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto vcvars
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSDIR=%%i"
:vcvars
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
:envdone
set "CUDA_HOME=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set USE_HUB_KERNELS=NO

python -m pytest tests -q > "%OUT%\pytest.txt" 2>&1
set PYTEST_RC=%ERRORLEVEL%
if "%PYTEST_RC%"=="0" goto pytest_ok
python scripts\min_summary.py --out "%OUT%" --pytest-rc %PYTEST_RC%
exit /b 1
:pytest_ok

copy /y "%CACHE%\scene_layout.json" "%OUT%\stage2_layered\" >nul
copy /y "%CACHE%\scene_masks.npz" "%OUT%\stage2_layered\" >nul

python run_unified_pipeline.py --image outputs\inputs\teaser_cup.png --preset demo-8gb-min -o "%OUT%" > "%OUT%\run.log" 2>&1
set RUN_RC=%ERRORLEVEL%
python scripts\min_summary.py --out "%OUT%" --pytest-rc %PYTEST_RC% --run-rc %RUN_RC%
exit /b %RUN_RC%
