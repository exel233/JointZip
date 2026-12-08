"""Location of prepared data and compressed files for the case study."""
import os
from pathlib import Path


ARCHIVE_ROOT = Path(os.environ.get("JOINTZIP_ARCHIVE_DIR", Path(__file__).resolve().parents[3] / "local-data/joint-search")).expanduser().resolve()
