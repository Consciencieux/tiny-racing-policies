"""Interactive start panel shared by train.cmd and train.sh.

The panel runs in Python rather than in a shell so Windows and POSIX read the
same arrow keys and only list accelerators the machine actually has.
"""
import os
import sys
from contextlib import contextmanager, nullcontext

from rich.live import Live
from rich.text import Text

from . import METHODS

LABELS = {"observation": "观测方式", "input_mode": "控制方式", "method": "训练方法", "device": "计算设备", "jobs": "并行数量"}
TEXTS = {
    "state": "256 维数值",
    "vision": "纯视觉画面",
    "keyboard": "键盘",
    "gamepad": "手柄",
    "both": "键盘 + 手柄",
    "1": "同时练 1 个", "2": "同时练 2 个", "4": "同时练 4 个",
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
    "observation": {"state": "读取车辆速度、姿态与赛道边界等 256 维数值", "vision": "只读取追尾画面", "both": "两种观测各自训练模型"},
    "input_mode": {
        "keyboard": "训练使用键盘（离散按键）开车的 AI",
        "gamepad": "训练使用手柄（连续转向与油门刹车）开车的 AI",
        "both": "同时分别训练键盘版和手柄版两个 AI",
    },
    "jobs": {"auto": "根据待训模型数和电脑资源自动安排并行", "1": "逐个完成模型训练",
             "2": "最多两个模型同时训练", "4": "最多四个模型同时训练"},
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
        "cpu": "仅用 CPU 训练（速度较慢）",
    },
}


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
    return [m for m in METHODS if m != "m3_residual_ppo" or observation == "state"]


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


def _display_width(text):
    return sum(2 if ord(ch) > 0x7f else 1 for ch in text)


def draw(selected, devices, current):
    rows = rows_for(selected, devices)
    width = max(_display_width(LABELS[key]) for key, _ in rows)
    lines = ["", "  Peak Racing：赛车 AI 训练", ""]
    for index, (key, _) in enumerate(rows):
        label = LABELS[key] + " " * (width - _display_width(LABELS[key]))
        line = f"  {'>' if index == current else ' '} {label}    {choice_text(key, selected[key])}"
        lines.append(line)
    key, _ = rows[current]
    lines += ["", f"  {HINTS[key][selected[key]]}", "",
              "  ↑↓ 切换设置项   ←→ 调整选项   Enter 开始   Esc 退出"]
    return Text("\n".join(lines), no_wrap=True, overflow="ellipsis")



@contextmanager
def key_reader():
    """Both prompts consume one complete key from the same input source."""
    if sys.platform == "win32":
        import msvcrt

        def read():
            char = msvcrt.getwch()
            if char in ("\x00", "\xe0"):
                return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(msvcrt.getwch())
            return char.lower()

        yield read
    else:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)

        def read():
            try:
                char = os.read(fd, 1)
            except KeyboardInterrupt:
                return "\x03"
            if char != b"\x1b":
                return char.decode("ascii", errors="ignore").lower() if char else "\x1b"
            if not select.select([fd], [], [], 0.05)[0]:
                return "\x1b"
            if os.read(fd, 1) not in (b"[", b"O"):
                return None
            seq = bytearray()
            while select.select([fd], [], [], 0.05)[0]:
                byte = os.read(fd, 1)
                if not byte:
                    break
                seq.extend(byte)
                if b"@" <= byte <= b"~":
                    break
            return {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}.get(bytes(seq))

        try:
            tty.setcbreak(fd, termios.TCSANOW)
            yield read
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def plain_panel(selected, devices):
    """Line-based fallback for pipes, IDEs and terminals without key input."""
    index = 0
    while index < len(rows_for(selected, devices)):
        key, values = rows_for(selected, devices)[index]
        index += 1
        print(f"{LABELS[key]}：" + " / ".join(f"{i + 1} {choice_text(key, v)}" for i, v in enumerate(values)))
        while True:
            current = values.index(selected[key])
            try:
                answer = input(f"选择 1-{len(values)}（回车保留 {choice_text(key, values[current])}）").strip()
            except EOFError:
                return None
            if answer == "":
                break
            if answer.isdigit() and 1 <= int(answer) <= len(values):
                selected[key] = values[int(answer) - 1]
                keep_valid(selected)
                break
            print(f"请输入 1-{len(values)}。")
    print()
    return selected


def run_panel(selected, devices):
    """Let the player pick settings. Returns None when cancelled."""
    keep_valid(selected)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return plain_panel(selected, devices)
    current = 0
    with key_reader() as read, Live(draw(selected, devices, current), screen=True, auto_refresh=False) as view:
        while True:
            key = read()
            if key in ("\r", "\n"):
                return selected
            if key in ("\x1b", "\x03"):
                return None
            rows = rows_for(selected, devices)
            name, values = rows[current]
            if key in ("up", "down", "\t"):
                current = (current - 1 if key == "up" else current + 1) % len(rows)
            elif key in ("left", "right"):
                step = -1 if key == "left" else 1
                selected[name] = values[(values.index(selected[name]) + step) % len(values)]
                keep_valid(selected)
            else:
                continue
            view.update(draw(selected, devices, current), refresh=True)


def resolve_device(requested, devices):
    if requested == "auto":
        return "auto" if "auto" in devices else devices[0]
    if requested not in devices:
        raise ValueError(f"这台机器上没有 {TEXTS[requested]}。可用的训练设备：{'、'.join(TEXTS[d] for d in devices)}。")
    return requested


def describe_progress(batch, spec):
    from .batch import driver_finished
    from .checkpoints import saved_step

    cfg = spec["cfg"]
    lines = []
    for key in spec["devices"]:
        run = batch / key
        bc = spec["method"] == "m0_bc"
        saved = saved_step(run, "epoch" if bc else "num_timesteps")
        if driver_finished(batch, spec, key):
            status = "已完成"
        elif (run / "complete.json").is_file():
            status = "训练已完成，待导出模型"
        elif saved is not None and not bc:
            goal = cfg["pilot_updates" if spec["pilot"] else "updates"][-1]
            status = f"强化学习：已完成 {saved // cfg['rollout']}/{goal} 轮"
        else:
            epoch = saved if bc else saved_step(batch / "pretraining" / key, "epoch")
            status = f"行为克隆可从 {epoch}/{cfg['bc_epochs']} 轮续训" if epoch is not None else "暂无训练检查点"
        lines.append(f"{key}  {status}")
    return lines


def ask_resume(batch, spec):
    """Ask whether to continue the newest unfinished batch. Enter continues."""
    print()
    print("检测到上次训练尚未完成")
    print(f"  训练目录：{batch}")
    for line in describe_progress(batch, spec):
        print(f"  {line}")
    print()
    print("  [Enter] 接着训练    [N] 开始新的训练    [Esc] 取消")
    interactive = sys.stdin.isatty()
    with key_reader() if interactive else nullcontext(sys.stdin.readline) as read:
        while True:
            key = read()
            if not interactive:
                if not key:
                    return "cancel"
                key = key.rstrip("\r\n").lower() or "\r"
            if key in ("\r", "\n"):
                return "resume"
            if key == "n":
                return "new"
            if key in ("\x1b", "\x03"):
                return "cancel"
