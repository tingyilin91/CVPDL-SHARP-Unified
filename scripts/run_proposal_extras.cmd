@echo off
rem Proposal extras on the laptop (2026-12-16), run from the repo folder in an Anaconda Prompt with the env active:
rem   scripts\run_proposal_extras.cmd
rem 1) WildRGB-D rescoring from the cached .ply of the earlier eval run (no generation): full resolution,
rem    SSIM, and the newly revealed region; writes outputs\eval_wild_min\eval_summary_fullres.txt.
rem 2) SHARP_DEMO-style page: SHARP / SHARP_DEMO / ours (minimal mode) on the nine SHARP_DEMO photos,
rem    about 6 min per new photo; writes outputs\demo_page\index.html, one mp4 and one +-12 deg still per photo.
rem Rerun the same command after a crash: finished scenes and photos are skipped, cached .ply files are reused.
setlocal
cd /d "%~dp0.."
set "DATA=data\wildrgbd"
set "ANGLES=5,12,30"
set "OUT=outputs\eval_wild_min"
set "PAGE=outputs\demo_page"
if not exist "%OUT%\results.json" goto no_eval
if not exist "%PAGE%" mkdir "%PAGE%"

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

python -m pytest tests -q > "%PAGE%\pytest.txt" 2>&1
set PYTEST_RC=%ERRORLEVEL%
python -c "import sys; L=[l.strip() for l in open(sys.argv[1], encoding='utf-8', errors='replace') if 'passed' in l or 'failed' in l]; print('pytest: ' + (L[-1] if L else '?'))" "%PAGE%\pytest.txt"
if "%PYTEST_RC%"=="0" goto pytest_ok
echo exit: pytest=%PYTEST_RC% (nothing run)
python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-15:]))" "%PAGE%\pytest.txt"
exit /b 1
:pytest_ok

echo --- 1) rescoring (full resolution, SSIM, revealed region) ---
python eval_wild_min.py --rescore --data-dir "%DATA%" --target-angles "%ANGLES%" -o "%OUT%" > "%OUT%\rescore.log" 2>&1
set RESCORE_RC=%ERRORLEVEL%
if exist "%OUT%\results_fullres.json" python eval_wild_min.py --rescore --summary-only --target-angles "%ANGLES%" -o "%OUT%" 2>nul | findstr /v /b /c:"scene_"
if not "%RESCORE_RC%"=="0" python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-20:]))" "%OUT%\rescore.log"

echo --- 2) demo page (SHARP / SHARP_DEMO / ours) ---
python make_demo_page.py --preset demo-8gb-min --no-compare-variants -o "%PAGE%" > "%PAGE%\run.log" 2>&1
set PAGE_RC=%ERRORLEVEL%
if exist "%PAGE%\demo_summary.txt" type "%PAGE%\demo_summary.txt"
if not "%PAGE_RC%"=="0" python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-20:]))" "%PAGE%\run.log"
echo exit: pytest=%PYTEST_RC% rescore=%RESCORE_RC% page=%PAGE_RC%
if not "%RESCORE_RC%"=="0" exit /b %RESCORE_RC%
exit /b %PAGE_RC%

:no_eval
echo exit: env=FAILED, %OUT%\results.json not found: the rescoring reads the cached .ply of scripts\run_eval_wild.cmd. Nothing was run.
exit /b 2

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
