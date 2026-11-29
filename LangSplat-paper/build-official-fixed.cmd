@echo off
rem Local Windows build recipe; adjust these SDK/toolchain paths on other machines.
set "VCToolsInstallDir=E:\langsplat-setup\BuildTools\VC\Tools\MSVC\14.38.33130\"
set "INCLUDE=%VCToolsInstallDir%include;C:\Program Files (x86)\Windows Kits\10\Include\10.0.19041.0\ucrt;C:\Program Files (x86)\Windows Kits\10\Include\10.0.19041.0\um;C:\Program Files (x86)\Windows Kits\10\Include\10.0.19041.0\shared"
set "LIB=%VCToolsInstallDir%lib\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.19041.0\ucrt\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.19041.0\um\x64"
set "PATH=%VCToolsInstallDir%bin\Hostx64\x64;C:\Program Files (x86)\Windows Kits\10\bin\10.0.19041.0\x64;%PATH%"
set "CUDA_HOME=E:\langsplat-setup\cuda118"
set "CUDA_PATH=E:\langsplat-setup\cuda118"
set "PATH=E:\Miniconda\envs\langsplat-local;E:\Miniconda\envs\langsplat-local\Scripts;E:\Miniconda\envs\langsplat-local\Library\bin;E:\langsplat-setup\cuda118\bin;%PATH%"
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "MAX_JOBS=2"
set "CL=/utf-8"
set "NVCC_PREPEND_FLAGS=-Xcompiler=/utf-8"
cd /d "%~dp0"
E:\langsplat-envs\official-runtime\Scripts\python.exe -m pip install --no-build-isolation --no-deps --ignore-installed .\submodules\langsplat-rasterization
exit /b %errorlevel%
