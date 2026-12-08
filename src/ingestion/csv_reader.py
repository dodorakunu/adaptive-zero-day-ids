"""Read CICIDS2017 flow CSVs directly from a directory, file, or archive."""

from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

import pandas as pd


def _read_csv(
    open_binary: Callable[[], BinaryIO], source: str, columns: Collection[str] | None,
) -> pd.DataFrame:
    usecols = None if columns is None else lambda column: column.strip() in columns
    # The original Thursday morning file contains Windows-1252 label text.
    try:
        with open_binary() as stream:
            frame = pd.read_csv(stream, encoding="utf-8-sig", low_memory=False, usecols=usecols)
    except UnicodeDecodeError:
        with open_binary() as stream:
            frame = pd.read_csv(stream, encoding="cp1252", low_memory=False, usecols=usecols)

    frame.columns = frame.columns.str.strip()
    if frame.columns.has_duplicates or frame.columns.str.contains(r"^Unnamed: \d+$").any():
        raise ValueError(f"{source}: ambiguous or empty column names")
    return frame


def read_flow_csvs(
    path: Path, *, columns: Collection[str] | None = None, source_names: Collection[str] | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield each CSV as a frame, keeping memory bounded to one source file."""
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = sorted(
                (entry for entry in archive.infolist()
                 if not entry.is_dir() and entry.filename.lower().endswith(".csv")),
                key=lambda entry: entry.filename,
            )
            if not members:
                raise ValueError(f"No CSV members found in {path}")
            for member in members:
                if source_names is not None and member.filename not in source_names:
                    continue
                yield member.filename, _read_csv(lambda: archive.open(member), member.filename, columns)
        return

    if path.is_dir():
        files = sorted(file for file in path.rglob("*") if file.is_file() and file.suffix.lower() == ".csv")
    else:
        files = [path] if path.is_file() and path.suffix.lower() == ".csv" else []
    if not files:
        raise FileNotFoundError(f"No flow CSVs found at {path}")

    for file in files:
        source = file.relative_to(path).as_posix() if path.is_dir() else file.name
        if source_names is not None and source not in source_names:
            continue
        yield source, _read_csv(lambda: file.open("rb"), source, columns)
