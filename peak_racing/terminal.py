"""Driver events are rendered by the coordinator, including events from spawned workers."""
import sys
import time
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass

from rich.console import Console, RenderableType
from rich.file_proxy import FileProxy
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


@dataclass(frozen=True)
class Event:
    driver: str
    kind: str
    text: str
    current: int = 0
    total: int = 0

    @property
    def count(self):
        return f"{self.current}/{self.total}" if self.total else ""

    def line(self):
        label = f"[{self.driver}] " if self.driver else ""
        message = f"{self.text} {self.count}".rstrip()
        return "\n".join(label + line for line in message.split("\n"))


class Dashboard:
    def __init__(self, drivers, transcript=None):
        self.rows = {key: Event(key, "status", "等待开始") for key in drivers}
        self.output = Console(file=sys.stdout, highlight=False, markup=False)
        self.transcript = transcript

    def __rich_console__(self, console, options):
        table = Table.grid(padding=(0, 1))
        count_width = max((len(event.count) for event in self.rows.values()), default=0)
        for event in self.rows.values():
            cells: list[RenderableType] = [
                Text(event.count.rjust(count_width), no_wrap=True),
                Text(event.driver, no_wrap=True),
                Text(event.text, no_wrap=True, overflow="ellipsis"),
            ]
            if options.max_width >= 60:
                bar = ProgressBar(event.total, event.current, width=16) if event.total else Text(" " * 16)
                cells.append(bar)
            table.add_row(*cells)
        yield table

    @contextmanager
    def display(self):
        live = Live(self, console=self.output, refresh_per_second=4) if self.output.is_terminal else nullcontext()
        with live:
            def receive(event):
                line = event.line()
                if self.transcript:
                    self.transcript.write(line + "\n")
                    self.transcript.flush()
                prev = self.rows.get(event.driver)
                if event.kind != "log":
                    self.rows[event.driver] = event
                milestone = (prev is None or prev.text != event.text
                             or (event.total and event.current >= event.total))
                if event.kind == "log" or (not self.output.is_terminal and milestone):
                    self.output.print(Text(line), soft_wrap=True)
            yield receive


class Reporter:
    def __init__(self):
        self.driver = ""
        self.sink = None
        self.last_stage = ""
        self.next_refresh = 0.

    def emit(self, kind, text, current=0, total=0):
        event = Event(self.driver, kind, text, current, total)
        if self.sink is None:
            print(event.line(), flush=True)
        else:
            self.sink(event)

    def progress(self, current, total, detail):
        now = time.monotonic()
        if 0 < current < total and detail == self.last_stage and now < self.next_refresh:
            return
        self.last_stage, self.next_refresh = detail, now + 0.4
        self.emit("status", detail, int(current), int(total))

    def status(self, text):
        self.emit("status", text)

    def log(self, text):
        self.emit("log", text)

    @contextmanager
    def bind(self, driver, sink):
        previous = self.driver, self.sink
        self.driver, self.sink = driver, sink
        self.last_stage = ""
        try:
            yield
        finally:
            self.driver, self.sink = previous

    @contextmanager
    def session(self):
        if self.sink is not None:
            yield
        else:
            with Dashboard([""]).display() as sink, self.bind("", sink):
                yield


console = Reporter()


class WorkerOutput(Console):
    def print(self, *objects, **kwargs):
        # FileProxy assembles complete lines from writes to Python stdout and stderr.
        for obj in objects:
            console.log(obj.plain if isinstance(obj, Text) else str(obj))


@contextmanager
def worker_output():
    proxy = FileProxy(WorkerOutput(), sys.stdout)
    with redirect_stdout(proxy), redirect_stderr(proxy):
        try:
            yield
        finally:
            proxy.flush()
