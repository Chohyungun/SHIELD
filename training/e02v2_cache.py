"""Lossless EXIF-frame cache for higher-resolution E02 v2 training."""

from __future__ import annotations

import os
import re
import tempfile

import cv2
import numpy as np
from PIL import __version__ as pillow_version

from training.data import decode_rgb
from training.e02_augment import E02DetectionDataset, _fit
from training.hashing import canonical_json, sha256_bytes, sha256_file


class RGBCache:
    def __init__(
        self, root, imgsz, fingerprints, directory=None, *, sources=None, repair_invalid=False
    ):
        self.root, self.imgsz, self.fingerprints = root, imgsz, fingerprints
        self.sources = {} if sources is None else sources
        self.repair_invalid = repair_invalid
        self.directory = None
        if directory is not None:
            identity = ["exif-rgb-u8-linear-fit-1.5-v1", imgsz, cv2.__version__, pillow_version]
            namespace = sha256_bytes(canonical_json(identity).encode())
            self.directory = directory / namespace
            self.directory.mkdir(parents=True, exist_ok=True)

    def entry(self, item):
        digest = self.fingerprints[item.rel_path]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Missing valid source image sha256")
        size = _fit(item.width, item.height, *self.imgsz, 1.5)
        key = sha256_bytes(canonical_json([digest, item.width, item.height, size]).encode())
        return (self.directory / f"{key}.npy" if self.directory is not None else None), size, digest

    def read(self, item):
        path, size, digest = self.entry(item)
        if path is not None and path.is_file():
            try:
                with path.open("rb") as file:
                    rgb = np.lib.format.read_array(file, allow_pickle=False)
                if rgb.dtype != np.uint8 or rgb.shape != (size[1], size[0], 3):
                    raise ValueError("Invalid lossless cache entry")
                return rgb
            except (OSError, ValueError, EOFError):
                if not self.repair_invalid:
                    raise
        source = self.sources.get(item.rel_path, self.root / item.rel_path)
        if sha256_file(source) != digest:
            raise ValueError("Source image checksum differs from the cache manifest")
        rgb = decode_rgb(source, item.width, item.height)
        fitted = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        if path is not None:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                np.save(file, fitted, allow_pickle=False)
            os.replace(file.name, path)
        return fitted


class V2DetectionDataset(E02DetectionDataset):
    def __init__(self, items, cfg, cache, *, stage_end_epoch=None):
        super().__init__(cache.root, items, cfg, stage_end_epoch=stage_end_epoch)
        self.rgb_cache = cache

    def _source(self, item):
        return self.rgb_cache.read(item)
