@echo off
rem One-shot laptop run of --preset demo-8gb-min on the cup photo. Paste back only what it prints.
rem Run in an Anaconda Prompt with the env active, from the repo folder:  scripts\run_min_cup.cmd
setlocal
cd /d "%~dp0.."
set "OUT=outputs\teaser_cup_8gb_min3"
set "CACHE=outputs\teaser_cup_8gb_lama\stage2_layered"
if not exist "%OUT%\stage2_layered" mkdir "%OUT%\stage2_layered"

rem --- VS 2022 x64 compiler for the gsplat build (no parenthesised blocks: paths contain "(x86)") ---
where cl >nul 2>&1
if not errorlevel 1 goto have_cl
set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" goto no_cl
call "%VCVARS%" >nul
cd /d "%~dp0.."
where cl >nul 2>&1
if errorlevel 1 goto no_cl
:have_cl

rem --- CUDA 12.6 ---
set "CUDA_HOME=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%CUDA_HOME%\bin\nvcc.exe" goto no_cuda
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

:no_cl
echo exit: env=FAILED, cl.exe not found after vcvars64.bat (VS 2022 x64). Nothing was run.
echo VCVARS=%VCVARS%
echo exit: env=FAILED, cl.exe not found. VCVARS=%VCVARS%> "%OUT%\summary.txt"
exit /b 2

:no_cuda
echo exit: env=FAILED, nvcc.exe not found in %CUDA_HOME%. Nothing was run.
echo exit: env=FAILED, nvcc.exe not found in %CUDA_HOME%> "%OUT%\summary.txt"
exit /b 2
