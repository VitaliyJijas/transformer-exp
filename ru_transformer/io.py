from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def version_id(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(encoded).hexdigest()


@contextmanager
def output_dir(path: Path):
    """Build outputs beside the destination so a failed run leaves no partial result."""
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temp:
        staging = Path(temp) / path.name
        staging.mkdir()
        yield staging
        staging.rename(path)
