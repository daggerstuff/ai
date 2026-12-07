"""Load the repo-root ``.env`` before importing modules that read env vars at import time.

Importing this module performs the ``load_dotenv`` side effect, which keeps the
import block contiguous (E402) while preserving the required ordering: env must
be populated before ``training.*`` modules evaluate their module-level
``os.environ.get(...)`` constants.
"""

from pathlib import Path

from dotenv import load_dotenv

AI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_ROOT.parent

_env_file = Path(__file__).resolve().parents[1] / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=False)
