@echo off
rem Bring back three demo photos with an orbit pivot picked on the image (2026-12-17); from the repo folder, env active:
rem   scripts\run_pivot_at.cmd
rem Redraws only 7C204163, w2_kidwall and 7C208750 from the cached .ply (no SHARP, no FLUX), then prints each
rem photo's pivot source, the subject's offset from the frame centre and its drift at +-12 deg, and the holes.
rem Commits nothing.
setlocal
cd /d "%~dp0.."
set "PAGE=outputs\demo_page"
set "ONLY=7C204163,w2_kidwall,7C208750"
if not exist "%PAGE%\cache\7C204163\7C204163_final.ply" goto no_cache
if not exist "%PAGE%\cache\w2_kidwall\w2_kidwall_final.ply" goto no_cache
if not exist "%PAGE%\cache\7C208750\7C208750_final.ply" goto no_cache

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

python -m pytest tests -q > "%PAGE%\pytest_pivot_at.txt" 2>&1
set PYTEST_RC=%ERRORLEVEL%
python -c "import sys; L=[l.strip() for l in open(sys.argv[1], encoding='utf-8', errors='replace') if 'passed' in l or 'failed' in l]; print('pytest: ' + (L[-1] if L else '?'))" "%PAGE%\pytest_pivot_at.txt"
if "%PYTEST_RC%"=="0" goto pytest_ok
echo exit: pytest=%PYTEST_RC% (nothing run)
python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-15:]))" "%PAGE%\pytest_pivot_at.txt"
exit /b 1
:pytest_ok

echo --- redraw the three photos about the picked pivot ---
python make_demo_page.py --preset demo-8gb-min --no-compare-variants --rerender --pivot subject --only 7C204163,w2_kidwall,7C208750 -o "%PAGE%" > "%PAGE%\rerender_pivot_at.log" 2>&1
set PAGE_RC=%ERRORLEVEL%
python -c "import json, sys; S=json.load(open(sys.argv[1], encoding='utf-8')); [print(k + ': ' + (('pivot ' + S[k]['pivot']['source'] + ', off centre at +-12 deg %%.2f W (pipeline %%.2f), drift %%.2f W (pipeline %%.2f), holes at +-12 SHARP %%.1f%%%% / ours %%.1f%%%%' %% (S[k]['pivot']['subject_offset_pm12']['subject'], S[k]['pivot']['subject_offset_pm12']['pipeline'], S[k]['pivot'].get('subject_drift_pm12', {}).get('subject', -1), S[k]['pivot'].get('subject_drift_pm12', {}).get('pipeline', -1), 100 * S[k]['holes']['sharp']['at_pm12'], 100 * S[k]['holes']['ours']['at_pm12'])) if S.get(k, {}).get('done') else 'FAILED ' + str(S.get(k, {}).get('error')))) for k in sys.argv[2].split(',')]" "%PAGE%\summary.json" "%ONLY%"
if not "%PAGE_RC%"=="0" python -c "import sys; print(''.join(open(sys.argv[1], encoding='utf-8', errors='replace').readlines()[-20:]))" "%PAGE%\rerender_pivot_at.log"
echo stills: %PAGE%\7C204163_pm12.jpg %PAGE%\w2_kidwall_pm12.jpg %PAGE%\7C208750_pm12.jpg (nothing committed)
echo exit: pytest=%PYTEST_RC% page=%PAGE_RC%
exit /b %PAGE_RC%

:no_cache
echo exit: env=FAILED, a cached final .ply for one of %ONLY% is missing under %PAGE%\cache. Nothing was run.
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
