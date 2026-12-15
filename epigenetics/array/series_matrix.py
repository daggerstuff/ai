"""GEO series-matrix parser.

Reads the ``!series_matrix_table_begin`` ... ``!series_matrix_table_end``
block of a GEO series matrix file into a probe x sample beta-value table,
plus ``!Sample_*`` metadata. Only columns whose ``ID_REF`` matches manifest
probe_ids are kept downstream; assay must still be verified via manifest
fingerprint (series matrices do not carry IDAT addresses).
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_NAN_TOKENS = {"", "NA", "null"}
_MIN_TABLE_COLS = 2


class SeriesMatrixError(ValueError):
    pass


@dataclass
class SeriesMatrix:
    betas: pd.DataFrame  # index=probe_id, columns=sample_id (GSM accessions)
    sample_meta: pd.DataFrame  # index=sample_id, columns from !Sample_* rows
    geo_accession: str = ""
    title: str = ""
    extra: dict = field(default_factory=dict)


def _parse_header_lines(meta_lines: list[str]) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """Parse ``!Key = value`` lines; tabular Sample_* keys keep their values.

    A tabular line lists one value per sample (``!Sample_title = "S1"\t"S2"``);
    the first field is sample 1's value, not a row label.
    """
    scalars: dict[str, str] = {}
    tables: dict[str, list[list[str]]] = {}
    for line in meta_lines:
        if line.startswith("!series_matrix_table"):
            break
        m = re.match(r"^!(\S+)\s*=\s*(.*)$", line)
        if not m:
            continue
        key, rest = m.group(1), m.group(2).strip()
        if "\t" in rest:
            tables.setdefault(key, []).append([p.strip().strip('"') for p in rest.split("\t")])
        else:
            scalars[key] = rest.strip('"')
    return scalars, tables


def _assemble_sample_meta(
    tables: dict[str, list[list[str]]],
    sample_ids: pd.Index,
) -> pd.DataFrame:
    """Merge every ``!Sample_*`` field into one frame indexed by sample id.

    Values align positionally with the beta table's sample columns; repeated
    fields (e.g. ``Sample_characteristics_ch1``) get a numeric suffix so no
    value is dropped.
    """
    columns: dict[str, list[str]] = {}
    for key, rows in tables.items():
        if not key.startswith("Sample_"):
            continue
        for i, row in enumerate(rows):
            if len(row) != len(sample_ids):
                continue
            label = key if len(rows) == 1 else f"{key}_{i}"
            columns[label] = row
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns, index=pd.Index(sample_ids, name="sample_id"))


def _parse_table(table_lines: list[str]) -> pd.DataFrame:
    """Parse the table block with quote-aware TSV rules.

    GEO series matrices quote every field (``"ID_REF"\t"GSM123"``), so a bare
    ``split("\t")`` leaves the quotes on both the header and the probe ids.
    """
    reader = csv.reader(io.StringIO("\n".join(table_lines)), delimiter="\t", quotechar='"')
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration as exc:
        raise SeriesMatrixError("empty methylation table") from exc
    try:
        id_ref_idx = header.index("ID_REF")
    except ValueError as exc:
        raise SeriesMatrixError(f"table header has no ID_REF column: {header[:3]}") from exc
    sample_ids = header[1:]
    records = []
    for row in reader:
        parts = [p.strip() for p in row]
        if len(parts) < _MIN_TABLE_COLS:
            continue
        try:
            vals = [float(x) if x not in _NAN_TOKENS else np.nan for x in parts[1:]]
        except ValueError:
            continue
        records.append((parts[id_ref_idx], vals))
    if not records:
        raise SeriesMatrixError("empty methylation table")

    betas = pd.DataFrame(
        {sid: [rec[1][i] for rec in records] for i, sid in enumerate(sample_ids)},
        index=[rec[0] for rec in records],
    )
    betas.index.name = "probe_id"
    return betas


def read_series_matrix(path: str | Path) -> SeriesMatrix:
    path = Path(path)
    meta_lines: list[str] = []
    table_lines: list[str] = []
    in_table = False
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as fh:
            text = fh.read()
    else:
        text = path.read_text(errors="replace")
    for line in text.splitlines():
        if line.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if line.startswith("!series_matrix_table_end"):
            in_table = False
            continue
        (table_lines if in_table else meta_lines).append(line)

    scalars, tables = _parse_header_lines(meta_lines)
    if not table_lines:
        raise SeriesMatrixError(f"{path}: no series_matrix_table block")
    try:
        betas = _parse_table(table_lines)
    except SeriesMatrixError as e:
        raise SeriesMatrixError(f"{path}: {e}") from e

    accession = (
        scalars.get("Series_geo_accession", "") or scalars.get("Series_acc", "") or scalars.get("series_matrix", "")
    )
    return SeriesMatrix(
        betas=betas,
        sample_meta=_assemble_sample_meta(tables, betas.columns),
        geo_accession=accession,
        title=scalars.get("Series_title", ""),
    )
