"""Load the parent-workspace ``.env`` with ``override=True`` before dependent imports.

Used by entry points that must win over stale provider keys exported by the
launching shell (e.g. ``AI_GATEWAY_API_KEY``). See ``_parent_env`` for why this
exists as an import-time side effect.
"""

from pathlib import Path

from dotenv import load_dotenv

AI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_ROOT.parent

_env_file = Path(__file__).resolve().parents[1].parent / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=True)
