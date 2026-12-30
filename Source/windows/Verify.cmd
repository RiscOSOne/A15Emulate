@rem Copyright (c) RISC OS Technologies 2026. All rights reserved.
@rem SPDX-License-Identifier: CDDL-1.0
@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
echo Testing native ARM64 translation and RISC OS boot in this folder.
echo Close A15Emulate before starting. The desktop test can take two minutes.
echo Native A15Emulate validation > A15Checks.log
for %%S in (arm vfp a64 jit mmu stress smc layout) do (
  echo Testing %%S
  A15Check.exe %%S >> A15Checks.log 2>&1
  if not errorlevel 0 goto failed
  if errorlevel 1 goto failed
)
start "" /wait "%~dp0A15Emulate.exe" --smoke
if not errorlevel 0 goto failed
  if errorlevel 1 goto failed
type A15Test.log
echo Check A15Smoke.bmp for the RISC OS desktop, then test interactive use.
pause
exit /b 0
:failed
echo Check failed. See A15Checks.log and A15Test.log in this folder.
pause
exit /b 1
