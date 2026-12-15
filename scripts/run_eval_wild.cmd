@echo off
rem WildRGB-D small-angle eval on the laptop: SHARP vs the final minimal mode (demo-8gb-min) at ~5/12/30 deg.
rem Run in an Anaconda Prompt with the env active, from the repo folder:  scripts\run_eval_wild.cmd
rem Rerun the same command after a crash: finished scenes are skipped, cached .ply files are reused.
setlocal
cd /d "%~dp0.."
rem WildRGB-D cache: frames missing here are fetched from Hugging Face by range request (no 139 GB download)
set "DATA=data\wildrgbd"
set "SCENES=16-25"
set "ANGLES=5,12,30"
set "OUT=outputs\eval_wild_min"
if not exist "%OUT%" mkdir "%OUT%"

rem --- VS 2022 x64 compiler for the gsplat build (no parenthesised blocks: paths contain "(x86)") ---
where cl >nul 2>&1
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
call :try_vcvars "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not errorlevel 1 goto have_cl
goto no_cl
:have_cl
cd /d "%~dp0.."

rem --- CUDA 12.6 ---
set "CUDA_HOME=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%CUDA_HOME%\bin\nvcc.exe" goto no_cuda
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set USE_HUB_KERNELS=NO

python -c "import piq" >nul 2>&1
if errorlevel 1 goto no_piq

python -m pytest tests -q > "%OUT%\pytest.txt" 2>&1
set PYTEST_RC=%ERRORLEVEL%
if "%PYTEST_RC%"=="0" goto pytest_ok
echo exit: pytest=%PYTEST_RC% (eval not run)
python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-15:]))" "%OUT%\pytest.txt"
exit /b 1
:pytest_ok

python eval_wild_min.py --preset demo-8gb-min --no-compare-variants --data-dir "%DATA%" --scene-list %SCENES% --target-angles "%ANGLES%" -o "%OUT%" >> "%OUT%\run.log" 2>&1
set RUN_RC=%ERRORLEVEL%
echo exit: pytest=%PYTEST_RC% run=%RUN_RC%
python -c "import sys; L=[l.strip() for l in open(sys.argv[1], encoding='utf-8', errors='replace') if 'passed' in l or 'failed' in l]; print('pytest: ' + (L[-1] if L else '?'))" "%OUT%\pytest.txt"
if exist "%OUT%\results.json" python eval_wild_min.py --summary-only --target-angles "%ANGLES%" -o "%OUT%"
if "%RUN_RC%"=="0" exit /b 0
echo --- last 20 lines of run.log ---
python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-20:]))" "%OUT%\run.log"
exit /b %RUN_RC%

:no_piq
echo exit: env=FAILED, python cannot import piq (LPIPS/DISTS); it is in requirements.txt. Nothing was run.
exit /b 2

:no_cl
echo exit: env=FAILED, cl.exe not found after any VS 2022 vcvars64.bat (Program Files and Program Files x86). Nothing was run.
exit /b 2

:no_cuda
echo exit: env=FAILED, nvcc.exe not found in %CUDA_HOME%. Nothing was run.
exit /b 2

:try_vcvars
rem %1 = a vcvars64.bat path; errorlevel 0 when cl.exe is on PATH afterwards
if not exist "%~1" exit /b 1
call "%~1" >nul
where cl >nul 2>&1
exit /b %errorlevel%
