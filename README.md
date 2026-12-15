[![MOSS Image on Get Going Fast](docs/cover.png)](https://getgoingfast.pro/tools/moss-image/)

# MOSS Image for Windows

Start with the INT8 model and the default encoder. Its verified source shards need additional space during preparation.

## Manual setup

This branch contains the manual source distribution. The [member download](https://getgoingfast.pro/tools/moss-image/) includes the Windows launchers and GGF Core. Keep separate installation directories for the two editions.

Use Windows x64 and Command Prompt. Clone into a writable directory. If using a ZIP, extract it and open Command Prompt inside the directory containing this README.

```bat
git clone --branch manual https://github.com/gjnave/GGF-Moss-Image.git
cd GGF-Moss-Image
```

[Codeberg mirror](https://codeberg.org/Cognibuild/GGF-Moss-Image/src/branch/manual) · [Guide and support](https://getgoingfast.pro/tools/moss-image/)

Install Python 3.12 x64 with the Windows py launcher and a suitable NVIDIA driver for CUDA 12.8. In the source directory, run each command separately. Stop on the first error.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe app.py
```

Use the last command for subsequent launches. Open Settings to download or verify the models before generating.

## Maintenance and terms

Close the app and back up your work before switching revisions. Use git pull --ff-only on this branch, review the changes and repeat the dependency steps when necessary. Keep models, project data, local settings and outputs outside source control.

Model weights are separate downloads. Review the model terms and the accompanying licenses and notices before use or redistribution. Bundled dependencies retain their own license terms.
