"""Interactive start panel shared by train.cmd and train.sh.

The panel runs in Python rather than in a shell so Windows and POSIX read the
same arrow keys and only list accelerators the machine actually has.
"""
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

LABELS = {"observation": "观测", "input_mode": "车手", "method": "方法", "device": "设备", "jobs": "同时训练"}
TEXTS = {
    "state": "256 维数值",
    "vision": "纯视觉画面",
    "keyboard": "键盘",
    "gamepad": "手柄",
    "both": "键盘 + 手柄",
    "1": "1 个车手", "2": "2 个车手", "4": "4 个车手",
    "m0_bc": "M0 从示范克隆",
    "m1_ppo": "M1 从零开始 PPO",
    "m2_bc_ppo": "M2 示范后微调",
    "m3_residual_ppo": "M3 专家动作加残差",
    "auto": "自动",
    "cuda": "CUDA",
    "mps": "Metal",
    "cpu": "CPU",
}
HINTS = {
    "observation": {"state": "256 维读取车辆状态", "vision": "只读取追尾画面", "both": "两种观测各自训练模型"},
    "input_mode": {
        "keyboard": "键盘输入分开训练，用按键序列开车",
        "gamepad": "手柄输入分开训练，用连续转向和踏板",
        "both": "同一批次分别训练键盘和手柄车手",
    },
    "jobs": {"auto": "按车手数量和采样环境预算安排并行", "1": "逐个完成车手训练",
             "2": "最多两个车手同时训练", "4": "最多四个车手同时训练"},
    "method": {
        "m0_bc": "直接克隆示范动作，通常在 PPO 之前运行",
        "m1_ppo": "不读示范，从随机策略开始学习",
        "m2_bc_ppo": "先克隆示范再微调，通常最省步数",
        "m3_residual_ppo": "在专家动作上学习小幅修正，只用于数值观测",
    },
    "device": {
        "auto": "自动使用这台机器上可用的加速器",
        "cuda": "用 NVIDIA 显卡训练",
        "mps": "用 Apple 芯片的 GPU 训练",
        "cpu": "只用处理器训练，速度最慢",
    },
}
METHOD_VALUES = ("m0_bc", "m1_ppo", "m2_bc_ppo", "m3_residual_ppo")


def accelerators():
    """Return the device choices worth showing, fastest first."""
    import torch

    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    devices = []
    if cuda or mps:
        devices.append("auto")
    if cuda:
        devices.append("cuda")
    if mps:
        devices.append("mps")
    devices.append("cpu")
    return devices


def methods_for(observation):
    return [m for m in METHOD_VALUES if m != "m3_residual_ppo" or observation == "state"]


def rows_for(selected, devices):
    """Rows shown in the panel. A row with a single choice is hidden."""
    rows = [
        ("observation", ["state", "vision", "both"]),
        ("input_mode", ["keyboard", "gamepad", "both"]),
        ("method", methods_for(selected["observation"])),
    ]
    count = (2 if selected["observation"] == "both" else 1) * (2 if selected["input_mode"] == "both" else 1)
    if count > 1:
        rows.append(("jobs", ["auto", "1", "2"] + (["4"] if count == 4 else [])))
    if len(devices) > 1:
        rows.append(("device", devices))
    return rows


def choice_text(key, value):
    return "数值 + 纯视觉" if key == "observation" and value == "both" else TEXTS[value]


def keep_valid(selected):
    options = dict(rows_for(selected, []))
    if selected.get("jobs") not in options.get("jobs", ()):
        selected["jobs"] = "auto"
    if selected["method"] not in methods_for(selected["observation"]):
        selected["method"] = "m2_bc_ppo"


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text, width):
    return text + " " * max(0, width - display_width(text))


def draw(selected, devices, current):
    rows = rows_for(selected, devices)
    label_width = max(display_width(LABELS[key]) for key, _ in rows)
    lines = ["", "  Peak Racing · 车手训练", ""]
    for index, (key, values) in enumerate(rows):
        chosen = values.index(selected[key])
        left = "<" if chosen > 0 else " "
        right = ">" if chosen < len(values) - 1 else " "
        line = f"  {' ' if index != current else '>'} {pad(LABELS[key], label_width)}  {left} {choice_text(key, values[chosen])} {right}"
        if index == current:
            line = "\x1b[36m" + line + "\x1b[0m"
        lines.append(line)
    key, _ = rows[current]
    lines += ["", f"  \x1b[90m{HINTS[key][selected[key]]}\x1b[0m", "",
              "  \x1b[90m↑ ↓ 换行   ← → 切换   Enter 开始   Esc 退出\x1b[0m"]
    sys.stdout.write("\x1b[2J\x1b[H" + "\n".join(lines) + "\n")
    sys.stdout.flush()


if sys.platform == "win32":
    class WindowsKeys:
        def read(self):
            import msvcrt

            char = msvcrt.getwch()
            if char in ("\x00", "\xe0"):
                return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(msvcrt.getwch())
            return {"\r": "enter", "\x1b": "escape", "\t": "tab", "\x03": "escape"}.get(char)

        def close(self):
            pass
else:
    class PosixKeys:
        def __init__(self):
            import termios
            import tty

            self.termios = termios
            self.fd = sys.stdin.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)

        def read(self):
            char = sys.stdin.read(1)
            if char == "\x1b":
                sequence = sys.stdin.read(2)
                return {"[A": "up", "[B": "down", "[C": "right", "[D": "left"}.get(sequence, "escape")
            return {"\r": "enter", "\n": "enter", "\t": "tab", "\x03": "escape"}.get(char)

        def close(self):
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)


def plain_panel(selected, devices):
    """Line-based fallback for pipes, IDEs and terminals without key input."""
    index = 0
    while index < len(rows_for(selected, devices)):
        key, values = rows_for(selected, devices)[index]
        index += 1
        print(f"{LABELS[key]}：" + " / ".join(f"{i + 1} {choice_text(key, v)}" for i, v in enumerate(values)))
        while True:
            current = values.index(selected[key])
            answer = input(f"选择 1-{len(values)}（回车保留 {choice_text(key, values[current])}）").strip()
            if answer == "":
                break
            if answer.isdigit() and 1 <= int(answer) <= len(values):
                selected[key] = values[int(answer) - 1]
                keep_valid(selected)
                break
            print(f"请输入 1-{len(values)}。")
    print()
    return selected


def key_reader():
    return WindowsKeys() if sys.platform == "win32" else PosixKeys()


def run_panel(selected, devices):
    """Let the player pick settings. Returns None when cancelled."""
    keep_valid(selected)
    if not sys.stdin.isatty():
        return plain_panel(selected, devices)
    reader = key_reader()
    current = 0
    try:
        sys.stdout.write("\x1b[?25l")
        while True:
            draw(selected, devices, current)
            key = reader.read()
            rows = rows_for(selected, devices)
            current = min(current, len(rows) - 1)
            name, values = rows[current]
            if key == "enter":
                return selected
            if key in (None, "escape"):
                return None
            if key in ("up", "tab"):
                current = (current - 1) % len(rows)
            elif key == "down":
                current = (current + 1) % len(rows)
            elif key in ("left", "right"):
                step = -1 if key == "left" else 1
                selected[name] = values[(values.index(selected[name]) + step) % len(values)]
                keep_valid(selected)
    finally:
        reader.close()
        sys.stdout.write("\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()


def enable_ansi():
    """Turn on escape sequences in classic Windows consoles."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)


def resolve_device(requested, devices):
    if requested == "auto":
        return "auto" if "auto" in devices else devices[0]
    if requested not in devices:
        raise ValueError(f"这台机器上没有 {TEXTS[requested]}。可用的训练设备：{'、'.join(TEXTS[d] for d in devices)}。")
    return requested


def _last_field(path, field):
    import csv

    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1].get(field) if rows else None


def describe_progress(batch, spec):
    from .batch import driver_finished

    cfg = spec.get("cfg", {})
    bc_total = cfg.get("bc_epochs", 30)
    updates = cfg.get("updates") or [0]
    ppo_total = updates[-1]
    lines = []
    for key, driver in spec["devices"].items():
        obs = TEXTS.get(driver.get("observation", "state"), driver.get("observation", ""))
        mode = TEXTS.get(driver.get("input_mode", key), key)
        name = f"{obs} / {mode}"
        if driver_finished(batch, spec, key):
            lines.append(f"{name}  已完成")
            continue
        update = _last_field(batch / key / "metrics.csv", "update")
        epoch = _last_field(batch / "pretraining" / key / "metrics.csv", "epoch")
        if update is not None:
            lines.append(f"{name}  微调 {update}/{ppo_total}")
        elif epoch is not None:
            lines.append(f"{name}  行为克隆 {epoch}/{bc_total}")
        elif (batch / "demonstrations" / key / "manifest.json").is_file():
            lines.append(f"{name}  示范已采集")
        else:
            lines.append(f"{name}  尚未开始")
    return lines


def ask_resume(batch, spec):
    """Ask whether to continue the newest unfinished batch. Enter continues."""
    print()
    print("有一次训练还没完成")
    print(f"  批次  {batch}")
    for line in describe_progress(batch, spec):
        print(f"  {line}")
    print()
    print("  [Enter] 接着训练    [N] 开始新的训练    [Esc] 取消")
    if not sys.stdin.isatty():
        return "new"
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getwch()
    else:
        key = sys.stdin.readline()
    if key in ("\x1b",):
        return "cancel"
    if key.lower().startswith("n"):
        return "new"
    return "resume"


def start(args):
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    from . import __main__ as cli
    from .models import training_device
    from .prepare import DEFAULT_PROJECT, find_peak_racing, prepare
    from .scenarios import config

    devices = accelerators()
    selected = {
        "observation": args.observation or "state",
        "input_mode": args.input_mode or "gamepad",
        "method": args.method or "m2_bc_ppo",
        "jobs": str(args.jobs) if args.jobs else "auto",
        "device": resolve_device(args.device, devices),
    }
    resume_path = Path(args.resume) if args.resume else None
    offered = args.choose and resume_path is None and not any((args.pilot, args.check, args.bc_batch, args.baseline_batch))
    if offered:
        from .batch import batch_running, latest_unfinished
        from .prepare import ROOT

        pending = latest_unfinished(args.runs or ROOT / "runs")
        if pending is not None:
            batch, spec = pending
            if batch_running(batch):
                print(f"这次训练还在运行：{batch}")
                print("先关掉那个窗口，再打开这里。")
                return
            answer = ask_resume(batch, spec)
            if answer == "cancel":
                print("已取消。")
                return
            if answer == "resume":
                resume_path = batch
    if args.choose and resume_path is None:
        enable_ansi()
        picked = run_panel(selected, devices)
        if picked is None:
            print("已取消。")
            return
        selected = picked
    device = training_device(selected["device"])

    print()
    if resume_path:
        print("继续训练")
        print(f"  批次  {resume_path}")
        print(f"  车手  {TEXTS[args.input_mode] if args.input_mode else '批次中的全部车手'}")
        print(f"  设备  {device}")
    else:
        print("本次训练")
        print(f"  观测  {choice_text('observation', selected['observation'])}")
        print(f"  车手  {TEXTS[selected['input_mode']]}")
        print(f"  方法  {TEXTS[selected['method']]}")
        print(f"  设备  {device}")
        if args.pilot:
            print("  预算  试训")
        if args.bc_batch:
            print(f"  M0 批次  {args.bc_batch}")
        if args.baseline_batch:
            print(f"  对照批次  {args.baseline_batch}")

    cfg = {} if resume_path else config(args.config, observation=selected["observation"])

    project = Path(args.project or DEFAULT_PROJECT)
    if not resume_path and not (project / "simulation.json").exists():
        source = find_peak_racing()
        print(f"\n从 Peak Racing 构建训练工程：{source}")
        prepare(source, project)

    if args.check:
        from .check import check

        modes = ["keyboard", "gamepad"] if selected["input_mode"] == "both" else [selected["input_mode"]]
        observations = ("state", "vision") if selected["observation"] == "both" else (selected["observation"],)
        for obs in observations:
            check_cfg = config(args.config, observation=obs)
            for mode in modes:
                print(f"\n检查模拟器：{TEXTS[obs]} / {TEXTS[mode]}")
                check(dict(check_cfg, input_mode=mode), project, device)
        return

    request = SimpleNamespace(
        resume=resume_path,
        config=args.config, project=args.project, runs=args.runs,
        method=None if resume_path else selected["method"],
        seed=args.seed, bc_batch=args.bc_batch, baseline_batch=args.baseline_batch,
        observation=args.observation if resume_path else selected["observation"],
        jobs=None if selected["jobs"] == "auto" else int(selected["jobs"]),
        pilot=args.pilot, input_mode=args.input_mode if resume_path else selected["input_mode"], device=device)
    try:
        cli.launch_batch(request, cfg, project)
    except ValueError as error:
        raise SystemExit(str(error)) from error
