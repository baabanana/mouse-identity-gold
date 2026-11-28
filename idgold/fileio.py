"""Small file helpers shared by every step: atomic writes, no silent overwrite, page data files."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def new_dir(path: Path) -> Path:
    """Create an output directory that must not exist yet (results are never overwritten)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; results are never overwritten, choose a new directory")
    path.mkdir(parents=True)
    return path


def write_atomic(path: Path, data: str | bytes, *, overwrite: bool = False) -> Path:
    """Write via a temporary file in the same directory, fsync, then rename."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.encode("utf-8") if isinstance(data, str) else data
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        umask = os.umask(0)
        os.umask(umask)
        os.fchmod(fd, 0o666 & ~umask)  # mkstemp creates 0600; use the normal file mode
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def write_json(path: Path, value: Any, *, indent: int | None = None, overwrite: bool = False, **kwargs: Any) -> Path:
    return write_atomic(path, json.dumps(value, indent=indent, **kwargs), overwrite=overwrite)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_js(path: Path) -> Any:
    """Read a page data file of the form `window.NAME = {...};`."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def js_text(name: str, value: Any, *, compact: bool = False) -> str:
    if compact:
        body = json.dumps(value, separators=(",", ":"))
    else:
        body = json.dumps(value, ensure_ascii=False)
    return f"window.{name} = {body};\n"


def write_js(path: Path, name: str, value: Any, *, compact: bool = False, overwrite: bool = False) -> Path:
    return write_atomic(path, js_text(name, value, compact=compact), overwrite=overwrite)
