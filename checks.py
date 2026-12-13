"""Shared execution and exact comparison of the chapter computations."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def unpack(source, dest):
    """Restore a directory, joining consecutive chunks of a large input."""
    for file in sorted(source.rglob("*")):
        if not file.is_file() or "__pycache__" in file.parts or file.name == "README.md":
            continue
        target = dest / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if file.suffix != ".gz":
            shutil.copyfile(file, target)
            continue
        target = target.with_suffix("")
        mode = "wb"
        if target.suffix.startswith(".part"):
            if target.suffix != ".part00":
                mode = "ab"
            target = target.with_suffix("")
        with gzip.open(file, "rb") as src, target.open(mode) as out:
            shutil.copyfileobj(src, out)
    for bundle in dest.rglob("branch_records.json"):
        for name, data in read(bundle).items():
            if Path(name).name != name or not name.endswith(".json"):
                raise ValueError(f"Unexpected branch file {name}")
            (bundle.parent / name).write_text(json.dumps(data), encoding="utf8")
        bundle.unlink()


class Chapter:
    def __init__(self, key, tower, chapters, work, args):
        self.key, self.tower, self.chapters = key, tower, chapters
        self.work, self.full, self.jobs = work, args.full or bool(args.only), args.jobs
        self.stage, self.branch = args.only, args.branch
        self.base = work / chapters[key][0]
        mode = args.only or ("full" if args.full else "quick")
        self.out = args.output.resolve() / tower.name / key / mode
        if args.branch is not None:
            self.out /= f"branch_{args.branch:03}"
        self.logs = self.out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.steps = []
        self.summary = self.out / "summary.json"
        self.summary.unlink(missing_ok=True)

    def include(self, key, *parts):
        """Load just the files or directories used by this computation."""
        prefix, _ = self.chapters[key]
        for part in parts or ("",):
            for kind in ("src", "data"):
                target = "data" if prefix == "scripts" and kind == "data" else prefix
                src = self.tower / key / kind / part
                dest = self.work / target / part
                if src.is_file():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
                elif src.is_dir():
                    unpack(src, dest)

    def command(self, name, *args, cwd=None, require=()):
        log = self.logs / f"{len(self.steps) + 1:02d}_{name}.log"
        print(f"  {name}", end=" ... ", flush=True)
        start = time.monotonic()
        with log.open("w") as output:
            proc = subprocess.run(
                list(map(str, args)), cwd=cwd or self.work, stdout=output, stderr=subprocess.STDOUT
            )
        text = log.read_text(errors="replace")
        if (
            proc.returncode
            or any(marker not in text for marker in require)
            or any(
                line.startswith(("Error,", "Error:", "Error in", "ERROR", "INCOMPLETE"))
                for line in text.splitlines()
            )
        ):
            raise RuntimeError(f"{name} failed (exit {proc.returncode}). See {log}\n{text[-3000:]}")
        seconds = round(time.monotonic() - start, 2)
        self.steps.append(dict(step=name, seconds=seconds))
        print(f"ok ({seconds:g}s)", flush=True)
        return log

    def python(self, script, *args, local=False, name=None):
        file = (self.base / script).with_suffix(".py")
        return self.command(
            name or file.stem,
            sys.executable,
            "-B",
            file,
            *args,
            cwd=file.parent if local else self.work,
        )

    def group(self, script, *markers):
        file = (self.base / script).with_suffix(".g")
        return self.command(
            file.stem,
            os.environ.get("GAP_EXECUTABLE", "gap"),
            "-q",
            "--quitonbreak",
            file,
            require=markers,
        )

    def compile(self, source, *flags, output=None):
        src = (self.base / source).with_suffix(".cpp")
        binary = self.base / output if output else src.with_suffix("")
        self.command(
            "build_" + binary.name,
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=gnu++17",
            "-fno-fast-math",
            src,
            *flags,
            "-o",
            binary,
        )
        return binary

    def export(self, relative, name=None):
        path = self.base / relative
        shutil.copyfile(path, self.out / (name or path.name))

    def paths(self, count, compute, label="paths"):
        folder = self.out / label
        folder.mkdir(exist_ok=True)
        indices = range(count) if self.branch is None else [self.branch]
        start = time.monotonic()
        with ThreadPoolExecutor(self.jobs) as pool:
            for n, _ in enumerate(pool.map(lambda i: compute(i, folder), indices), 1):
                if n % 10 == 0 or n == len(indices):
                    print(f"  certified {label} {n}/{len(indices)}", flush=True)
        self.steps.append(
            dict(step=label, count=len(indices), seconds=round(time.monotonic() - start, 2))
        )

    def finish(self):
        if not self.steps:
            raise RuntimeError("No computations were selected.")
        report = dict(
            tower=self.tower.name,
            chapter=self.key,
            full=self.full and not self.stage,
            stage=self.stage,
            branch=self.branch,
            steps=self.steps,
            seconds=round(time.monotonic() - self.started, 2),
        )
        self.summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(f"Steps passed {len(self.steps)}. Results in {self.out}", flush=True)
