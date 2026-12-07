"""Load the parent-workspace ``.env`` before importing modules that read env vars at import time.

Several training entry points intentionally load ``<repo>/../.env`` (the
parent workspace env file) because provider keys live there. Importing this
module performs the ``load_dotenv`` side effect, keeping the import block
contiguous (E402) while preserving the required ordering.
"""

from pathlib import Path

from dotenv import load_dotenv

AI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_ROOT.parent

_env_file = Path(__file__).resolve().parents[1].parent / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=False)
