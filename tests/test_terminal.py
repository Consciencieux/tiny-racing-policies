"""Regression tests for the interactive terminal; no simulator is required."""
import io
import os
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from unittest.mock import patch

from peak_racing import panel
from peak_racing.terminal import Dashboard, Event, console
from rich.console import Console


class Tty(io.StringIO):
    def isatty(self):
        return True


class TerminalTests(unittest.TestCase):
    def test_four_status_rows_keep_counts_when_resized(self):
        keys = [f"{obs}/{mode}" for obs in ("state", "vision") for mode in ("keyboard", "gamepad")]
        dashboard = Dashboard(keys)
        with redirect_stdout(io.StringIO()):
            dashboard.output = Console(file=io.StringIO())
            with dashboard.display() as receive:
                for key in keys:
                    receive(Event(key, "status", "完整验证", 47, 48))
                receive(Event(keys[0], "log", "配速达标"))
        for width in (24, 96):
            screen = io.StringIO()
            Console(file=screen, width=width).print(dashboard)
            lines = screen.getvalue().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertTrue(all("47/48" in line for line in lines))
            if width == 96:
                self.assertTrue(all(key in line and "完整验证" in line for key, line in zip(keys, lines)))

    def test_sampling_reports_intermediate_steps_without_printing_every_step(self):
        events = []
        with console.bind("gamepad", events.append), patch("time.monotonic", side_effect=[0., .2, .5, .51]):
            for step in (0, 1, 2, 3):
                console.progress(step, 3, "采样")
        self.assertEqual([event.current for event in events], [0, 2, 3])

    def test_panel_eof_cancels(self):
        selected = dict(observation="state", input_mode="keyboard", method="m1_ppo", device="cpu")
        with patch("sys.stdin", io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertIsNone(panel.run_panel(selected, ["cpu"]))

    def test_panel_ignores_unknown_keys_without_redrawing(self):
        selected = dict(observation="state", input_mode="keyboard", method="m1_ppo", device="cpu")
        keys = iter(["x", None, "right", "\r"])
        with (patch("sys.stdin", Tty()), redirect_stdout(Tty()), patch.object(panel, "Live"),
              patch.object(panel, "key_reader", return_value=nullcontext(keys.__next__)),
              patch.object(panel, "draw") as draw):
            self.assertIs(panel.run_panel(selected, ["cpu"]), selected)
        self.assertEqual(selected["observation"], "vision")
        self.assertEqual(draw.call_count, 2)

    def test_resume_accepts_only_the_offered_keys(self):
        for key, answer in [("n", "new"), ("\r", "resume"), ("\x1b", "cancel")]:
            keys = iter(["up", "x", key])
            with (patch("sys.stdin", Tty()), redirect_stdout(Tty()),
                  patch.object(panel, "describe_progress", return_value=[]),
                  patch.object(panel, "key_reader", return_value=nullcontext(keys.__next__))):
                self.assertEqual(panel.ask_resume("batch", {}), answer)

    @unittest.skipUnless(sys.platform == "win32", "Windows console")
    def test_windows_arrow_and_function_keys(self):
        with (patch("msvcrt.getwch", side_effect=["\xe0", "H", "\0", ";", "N", "\x1b"]),
              panel.key_reader() as read):
            self.assertEqual([read() for _ in range(4)], ["up", None, "n", "\x1b"])

    def test_posix_complete_keys_and_terminal_restoration(self):
        if sys.platform == "win32":
            self.skipTest("POSIX terminal")
            return
        import pty
        import termios

        master, slave = pty.openpty()
        with os.fdopen(master, "wb", buffering=0) as keyboard, os.fdopen(slave) as stdin, patch("sys.stdin", stdin):
            original = termios.tcgetattr(slave)
            with panel.key_reader() as read:
                keyboard.write(b"\x1b[A\x1bOB\x1b[15~N\r")
                self.assertEqual([read() for _ in range(5)], ["up", "down", None, "n", "\n"])
                keyboard.write(b"\x1b")
                self.assertEqual(read(), "\x1b")
                keyboard.write(b"\x1b[")
                self.assertIsNone(read())
            self.assertEqual(termios.tcgetattr(slave), original)
