"""Build a private Godot project with the training entry scene."""
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "simulator"
DEFAULT_PROJECT = ROOT / ".racing" / "world"


def godot_binary():
    configured = os.getenv("GODOT_BIN")
    if configured:
        return configured
    mac = Path("/Applications/Godot_mono.app/Contents/MacOS/Godot")
    return shutil.which("godot") or (str(mac) if mac.exists() else "godot")


def prepare(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Build outside the Peak Racing checkout.")
    if not (source / "game/racing/ComputerDriver.cs").is_file():
        raise ValueError(f"Missing Peak Racing sources in {source}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        _build(source, output)
    except BaseException:
        # This call created the directory exclusively, so a failed build can be retried.
        shutil.rmtree(output)
        raise


def _build(source, output):
    ignore = shutil.ignore_patterns(".godot", "bin", "obj", ".DS_Store")
    for name in ("game", "src"):
        shutil.copytree(source / name, output / name, ignore=ignore)
    for name in ("global.json", "Racing.slnx", "LICENSE"):
        shutil.copy2(source / name, output / name)
    shutil.copytree(source / "third_party", output / "third_party")
    subprocess.run(["git", "apply", "--no-index", str(SIM / "expert.patch")], cwd=output,
                   env={**os.environ, "GIT_CEILING_DIRECTORIES": str(output.parent)}, check=True)
    shutil.copytree(SIM, output / "game/training", ignore=shutil.ignore_patterns("*.patch"))
    subprocess.run(["dotnet", "build", "game/Racing.Game.csproj"], cwd=output, check=True)
    subprocess.run([godot_binary(), "--headless", "--path", str(output / "game"),
                    "--editor", "--import"], cwd=output, check=True)
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True)
    (output / "simulation.json").write_text(json.dumps(dict(
        source=str(source), revision=revision.stdout.strip() or None,
        godot=subprocess.check_output([godot_binary(), "--version"], text=True).strip(),
        dotnet=subprocess.check_output(["dotnet", "--version"], cwd=output, text=True).strip())))
    print(f"Training scene ready in {output / 'game'}")

