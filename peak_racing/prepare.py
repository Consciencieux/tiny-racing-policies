"""Build the private training world from the released Peak Racing source tree."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "simulator"
DEFAULT_PROJECT = ROOT / ".racing" / "player-world-v3"
RELEASE = "v0.1.0"
REVISION = "766674bf53ca46adeb944fc57acec41b3004532e"


def read_simulation(project):
    manifest = Path(project) / "simulation.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Run prepare for Peak Racing {RELEASE}: missing {manifest}")
    simulation = json.loads(manifest.read_text())
    if simulation.get("revision") != REVISION or simulation.get("player_input") != 1:
        raise ValueError(f"{project} requires a fresh prepare for Peak Racing {RELEASE}")
    return simulation


def godot_binary():
    configured = os.getenv("GODOT_BIN")
    if configured:
        return _training_godot(configured)
    found = shutil.which("godot") or shutil.which("godot4")
    if found:
        return _training_godot(found)
    candidates = [
        Path("/Applications/Godot_mono.app/Contents/MacOS/Godot"),
        Path("/Applications/Godot.app/Contents/MacOS/Godot"),
        Path(r"D:\Program Files\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64.exe"),
        Path(r"C:\Program Files\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64.exe"),
        Path(r"D:\Program Files\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe"),
        Path(r"C:\Program Files\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe"),
    ]
    for path in candidates:
        if path.exists():
            return _training_godot(path)
    return "godot"


def _training_godot(path):
    """Use the windowed executable so a training subprocess does not take the console."""
    candidate = Path(path)
    if candidate.name.endswith("_console.exe"):
        windowed = candidate.with_name(candidate.name.replace("_console.exe", ".exe"))
        if windowed.exists():
            return str(windowed)
    return str(candidate)


def find_peak_racing():
    configured = os.getenv("PEAK_RACING")
    candidates = [Path(configured)] if configured else []
    candidates += [
        ROOT.parent / "Peak-Racing",
        ROOT.parent.parent / "Peak-Racing",
        Path(r"D:\Documents\Development\Peak-Racing"),
    ]
    for candidate in candidates:
        if (candidate / ".git").exists():
            return candidate
    raise ValueError("Set PEAK_RACING to a Peak Racing checkout, or clone it next to this repository.")


def prepare(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Build outside the Peak Racing checkout.")
    exists = subprocess.run(["git", "-C", str(source), "cat-file", "-e", f"{REVISION}^{{commit}}"],
                            capture_output=True)
    if exists.returncode:
        raise ValueError(f"Peak Racing {RELEASE} is missing from {source}. Fetch the tag or clone with --branch {RELEASE}.")
    print(f"从 Peak Racing 构建训练工程：{source}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    try:
        _build(source, output)
    except BaseException:
        shutil.rmtree(output)
        raise


def _build(source, output):
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", str(source), "archive", "--format=tar", REVISION, "game", "src",
                        "tests/Racing.RulesCheck", "global.json", "Racing.slnx", "VERSION", "LICENSE", "third_party"],
                       stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as tree:
            tree.extractall(output, filter="data")
    # git apply rejects CRLF. Windows checkouts rewrite the patch that way.
    patch = b"".join((SIM / name).read_bytes().replace(b"\r\n", b"\n")
                     for name in ("expert.patch", "player-input.patch", "chase-camera.patch"))
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=".patch")
    normalized = handle.name
    handle.write(patch)
    handle.close()
    try:
        subprocess.run(["git", "apply", "--no-index", normalized], cwd=output,
                       env={**os.environ, "GIT_CEILING_DIRECTORIES": str(output.parent)}, check=True)
    finally:
        os.remove(normalized)
    shutil.copytree(SIM, output / "game/training", ignore=shutil.ignore_patterns("*.patch"))
    subprocess.run(["dotnet", "build", "game/Racing.Game.csproj", "--disable-build-servers", "--verbosity", "quiet", "--nologo"], cwd=output, check=True)
    subprocess.run([godot_binary(), "--headless", "--path", str(output / "game"),
                    "--editor", "--import"], cwd=output, check=True)
    (output / "simulation.json").write_text(json.dumps(dict(
        source=str(source), release=RELEASE, revision=REVISION, player_input=1,
        godot=subprocess.check_output([godot_binary(), "--version"], text=True).strip(),
        dotnet=subprocess.check_output(["dotnet", "--version"], cwd=output, text=True).strip())))
    print(f"Peak Racing {RELEASE} training scene ready in {output / 'game'}")
