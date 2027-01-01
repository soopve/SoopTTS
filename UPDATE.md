# Updating an official SoopTTS Exact ZIP installation

[Українською](UPDATE.uk.md) · [README](README.md)

Close any running synthesis jobs and long-running Python sessions. Keep a separate backup of your personal data. Synthesis never checks for updates automatically.

## Starting with 1.1.0

Run a read-only version check from the installation directory.

~~~bash
bash run.sh --update --check
~~~

To install a newer stable release, run the commands below. Updating does not load a model on the GPU. The subsequent verification tests both modes on a compatible RTX 3090.

~~~bash
bash run.sh --update
bash run.sh --verify
~~~

The updater queries [GitHub Releases](https://github.com/soopve/SoopTTS/releases/latest), compares versions and downloads the official `SoopTTS-Exact-vX.Y.Z.zip` asset. It checks the size and SHA-256 supplied by GitHub and verifies the file list and hashes in `RELEASE.json`. User voices and input text stay local. If there is no newer release, nothing changes. If GitHub is unavailable, rate limited or missing the ZIP digest, use the local upgrade method.

## First upgrade from 1.0.0 and offline updates

Version 1.0.0 predates the updater. Download the named SoopTTS Exact ZIP attached to the [release](https://github.com/soopve/SoopTTS/releases) and verify its published SHA-256. Extract it **in a separate directory beside your existing installation**. Leave the old installation and its original `run.sh` intact.

Suppose the two directories containing `run.sh` are named `SoopTTS-new` and `SoopTTS-old`. Open a terminal in `SoopTTS-new` and run

~~~bash
bash run.sh --update --target ../SoopTTS-old
cd ../SoopTTS-old
bash run.sh --verify
~~~

Continue using the updated `SoopTTS-old` folder. The target can be absolute or relative to your shell's working directory. The transfer uses local files only. The next launch may check or install Python dependencies.

## What changes

- The upgrade from 1.0.0 updates code, documentation, the Mykyta profile and its reference hashes. Tetiana stays unchanged. The installer synchronizes the active copies of stock profiles and reference checks. Uninitialized installations receive profiles during normal setup.
- Custom voices under other names, recordings in `runs/`, caches and installed weights stay in place. A release requiring incompatible weights needs a separate installation.
- If managed files are missing, customized or conflicting, the updater stops. This includes custom replacements for the bundled voices or reference checks. Keep the old directory and install separately. For Git checkouts, use Git or a separate ZIP installation.
- The updater prints the backup location under `cache/updates/before-*/`. It saves the previous files with their original folder structure and lists new paths in `added-files.json`. It attempts rollback on a caught write failure. Power loss and a later verification failure do not trigger automatic rollback. Keep the affected directory, extract the previous release separately and restore your personal files from backup. Never delete custom voices to resolve an update conflict.
