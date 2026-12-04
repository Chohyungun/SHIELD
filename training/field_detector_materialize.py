"""Materialize field-demo image and label pairs in bounded worker processes."""

from __future__ import annotations

import errno
import multiprocessing
import os
import shutil
from dataclasses import dataclass
from multiprocessing.connection import wait
from pathlib import Path

from PIL import Image, ImageOps

WORKER_CAP = 8


@dataclass(frozen=True)
class ImageTask:
    source: Path
    key: str
    width: int
    height: int
    image: Path
    label: Path
    boxes: list


def _write_pair(task):
    # Use the original encoder settings. Normal JPEGs are linked without re-encoding.
    with Image.open(task.source) as image:
        orientation = image.getexif().get(274, 1)
        reason = None
        if image.format == "JPEG" and orientation in (1, None):
            if image.size != (task.width, task.height):
                raise ValueError("Image dimensions disagree with labels")
            output = task.image.with_suffix(".jpg")
            try:
                os.link(task.source, output)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(task.source, output)
        else:
            reason = "exif_rotation" if image.format == "JPEG" else "non_jpeg"
            oriented = ImageOps.exif_transpose(image).convert("RGB")
            if oriented.size != (task.width, task.height):
                raise ValueError("Oriented image dimensions disagree with labels")
            output = task.image.with_suffix(".png")
            with output.open("xb") as file:
                oriented.save(file, format="PNG")
    with task.label.open("x", encoding="utf-8") as file:
        for cls, *box in task.boxes:
            print(cls, *(format(v, ".15g") for v in box), file=file)
    return output, reason


def _worker(pipe):
    with pipe:
        while True:
            try:
                task = pipe.recv()
            except EOFError:
                return
            if task is None:
                return
            try:
                result = _write_pair(task)
            except Exception as exc:  # noqa: BLE001 - report all task failures to the parent
                pipe.send((False, f"{type(exc).__name__}: {exc}"))
                return
            pipe.send((True, result))


def _parallel(tasks, workers):
    # Spawn starts Pillow-only workers and avoids inheriting the trainer's native threads.
    context = multiprocessing.get_context("spawn")
    pairs = {}
    busy = {}
    remaining = iter(enumerate(tasks))

    def dispatch(pipe):
        current = next(remaining, None)
        if current is not None:
            busy[pipe] = current
            task = current[1]
            try:
                pipe.send(task)
            except OSError as exc:
                raise RuntimeError(f"write_yolo failed for {task.key}: worker exited") from exc

    try:
        for _ in range(min(workers, len(tasks))):
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, args=(child,))
            with child:
                try:
                    proc.start()
                except BaseException:
                    parent.close()
                    raise
            pairs[parent] = proc
            dispatch(parent)

        while busy:
            # Each worker has one image in flight, so even a crash identifies the file.
            for pipe in wait(busy):
                index, task = busy.pop(pipe)
                try:
                    ok, result = pipe.recv()
                except OSError as exc:
                    raise RuntimeError(f"write_yolo failed for {task.key}: worker exited") from exc
                if not ok:
                    raise RuntimeError(f"write_yolo failed for {task.key}: {result}")
                yield index, result
                dispatch(pipe)

        for pipe in pairs:
            pipe.send(None)
        for proc in pairs.values():
            proc.join()
    finally:
        for pipe in pairs:
            pipe.close()
        # Stop active tasks before the caller removes the staging directory.
        for proc in pairs.values():
            if proc.is_alive():
                proc.terminate()
        for proc in pairs.values():
            proc.join(timeout=1)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()


def materialize(tasks, workers):
    if type(workers) is not int or not 1 <= workers <= WORKER_CAP:
        raise ValueError(f"workers must be an integer from 1 to {WORKER_CAP}")
    if workers == 1:
        for index, task in enumerate(tasks):
            try:
                result = _write_pair(task)
            except Exception as exc:
                raise RuntimeError(f"write_yolo failed for {task.key}: {exc}") from exc
            yield index, result
    else:
        yield from _parallel(tasks, workers)
