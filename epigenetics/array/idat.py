"""Illumina IDAT binary format reader (Grn.idat / Red.idat).

Format (version 3, per illuminaio / mepylome documentation):

    header:  "IDAT" (4 bytes) | version int64 (=3) | num_fields int32
    directory: num_fields x (section_code uint16, offset int64)
    body:     sections at their recorded offsets

Per-bead arrays indexed by ``illumina_id`` (int32):
    STD_DEV(103): uint16[n]   MEAN(104): uint16[n]   NUM_BEADS(107): uint8[n]
    NUM_SNPS_READ(1000): int32 count preceding the arrays

Section codes for run metadata are listed in ``SectionCode``.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np

IDAT_MAGIC = b"IDAT"
IDAT_VERSION = 3


class SectionCode:
    ILLUMINA_ID = 102
    STD_DEV = 103
    MEAN = 104
    NUM_BEADS = 107
    MID_BLOCK = 200
    RUN_INFO = 300
    RED_GREEN = 400
    MOSTLY_NULL = 401
    BARCODE = 402
    CHIP_TYPE = 403
    MOSTLY_A = 404
    NUM_SNPS_READ = 1000


def _read_byte(f: BinaryIO) -> int:
    return struct.unpack("<B", f.read(1))[0]


def _read_short(f: BinaryIO) -> int:
    return struct.unpack("<H", f.read(2))[0]


def _read_int(f: BinaryIO) -> int:
    return struct.unpack("<i", f.read(4))[0]


def _read_long(f: BinaryIO) -> int:
    return struct.unpack("<q", f.read(8))[0]


def _read_string(f: BinaryIO) -> str:
    num_bytes = _read_byte(f)
    num_chars = num_bytes & 0x7F
    shift = 0
    while num_bytes & 0x80:
        num_bytes = _read_byte(f)
        shift += 7
        num_chars += (num_bytes & 0x7F) << shift
    return f.read(num_chars).decode("utf-8")


def _read_array(f: BinaryIO, dtype: np.dtype, n: int) -> np.ndarray:
    data = f.read(dtype.itemsize * n)
    if len(data) != dtype.itemsize * n:
        raise EOFError("IDAT ended before all records were read")
    return np.frombuffer(data, dtype=dtype)


@dataclass
class IdatFile:
    """Parsed IDAT channel file."""

    path: str
    illumina_ids: np.ndarray  # int32, one per bead type
    means: np.ndarray  # uint16 raw intensities
    std_devs: np.ndarray  # uint16
    n_beads: np.ndarray  # uint8 replicate counts
    n_snps_read: int
    barcode: str = ""
    chip_type: str = ""
    mostly_a: str = ""
    red_green: int | None = None
    mid_block: np.ndarray | None = None
    run_info: list[list[str]] = field(default_factory=list)

    def intensity_map(self) -> dict[int, float]:
        """illumina_id -> mean intensity."""
        return dict(zip(self.illumina_ids.tolist(), self.means.astype(float).tolist(), strict=True))


def read_idat(path: str | Path, *, mode: Literal["full", "intensity"] = "full") -> IdatFile:
    """Parse an IDAT file (plain or .gz)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        magic = f.read(4)
        if magic != IDAT_MAGIC:
            raise ValueError(f"{path}: not an IDAT file (bad magic {magic!r})")
        version = _read_long(f)
        if version != IDAT_VERSION:
            raise ValueError(f"{path}: unsupported IDAT version {version}")
        num_fields = _read_int(f)
        offsets = {_read_short(f): _read_long(f) for _ in range(num_fields)}
        if SectionCode.NUM_SNPS_READ not in offsets:
            raise ValueError(f"{path}: missing NUM_SNPS_READ section")

        f.seek(offsets[SectionCode.NUM_SNPS_READ])
        n = _read_int(f)

        f.seek(offsets[SectionCode.ILLUMINA_ID])
        illumina_ids = _read_array(f, np.dtype("<i4"), n)

        f.seek(offsets[SectionCode.MEAN])
        means = _read_array(f, np.dtype("<u2"), n)

        if mode == "intensity":
            return IdatFile(
                path=str(path),
                illumina_ids=illumina_ids,
                means=means,
                std_devs=np.zeros(n, dtype=np.uint16),
                n_beads=np.zeros(n, dtype=np.uint8),
                n_snps_read=n,
            )

        f.seek(offsets[SectionCode.STD_DEV])
        std_devs = _read_array(f, np.dtype("<u2"), n)
        f.seek(offsets[SectionCode.NUM_BEADS])
        n_beads = _read_array(f, np.dtype("<u1"), n)

        mid_block = None
        if SectionCode.MID_BLOCK in offsets:
            f.seek(offsets[SectionCode.MID_BLOCK])
            n_mid = _read_int(f)
            mid_block = _read_array(f, np.dtype("<i4"), n_mid)

        run_info: list[list[str]] = []
        if SectionCode.RUN_INFO in offsets:
            f.seek(offsets[SectionCode.RUN_INFO])
            count = _read_int(f)
            run_info = [[_read_string(f) for _ in range(5)] for _ in range(count)]

        def _str(code: int) -> str:
            if code not in offsets:
                return ""
            f.seek(offsets[code])
            return _read_string(f)

        red_green = None
        if SectionCode.RED_GREEN in offsets:
            f.seek(offsets[SectionCode.RED_GREEN])
            red_green = _read_int(f)

        return IdatFile(
            path=str(path),
            illumina_ids=illumina_ids,
            means=means,
            std_devs=std_devs,
            n_beads=n_beads,
            n_snps_read=n,
            barcode=_str(SectionCode.BARCODE),
            chip_type=_str(SectionCode.CHIP_TYPE),
            mostly_a=_str(SectionCode.MOSTLY_A),
            red_green=red_green,
            mid_block=mid_block,
            run_info=run_info,
        )
