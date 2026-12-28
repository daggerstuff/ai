import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
LOGGER = logging.getLogger("backup_v11_checkpoints")

AI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_ROOT.parent

env = {}
for line in (REPO_ROOT / ".env").read_text().splitlines():
    s = line.strip()
    if s and not s.startswith("#") and "=" in s:
        k, _, value = s.partition("=")
        env[k.strip()] = value.strip().strip('"').strip("'")

ENTITY, PROJECT = "wutang", "pixelated-empathy-kan28"
NAME = "arc-sft-baseline-5728e0562a14-sft-resume"
OUT = AI_ROOT / "training/output/wandb_local_checkpoints_v11_20261026"
HEARTBEAT = OUT / "watcher-heartbeat.json"
POLL = 60


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def beat(status: str, extra: dict[str, Any] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": status}
    if extra:
        payload.update(extra)
    tmp = HEARTBEAT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    tmp.replace(HEARTBEAT)


api = wandb.Api(api_key=env["WANDB_API_KEY"])
seen: set[int] = set()
beat("started")
while True:
    try:
        coll = next(
            (c for c in api.artifact_collections(f"{ENTITY}/{PROJECT}", "lora", per_page=500) if c.name == NAME),
            None,
        )
        if coll is not None:
            arts = sorted(coll.artifacts(per_page=300), key=lambda a: int(a.version.removeprefix("v")))
            for a in arts:
                v = int(a.version.removeprefix("v"))
                if v in seen:
                    continue
                dest = OUT / f"v{v}"
                if not (dest / ".mirrored").exists():
                    a.download(root=str(dest))
                    big = dest / "adapter_model.safetensors"
                    digest = sha256_file(big) if big.exists() else None
                    stamp = {"version": v, "sha256_adapter": digest, "updated_at": str(a.updated_at)}
                    (dest / ".mirrored").write_text(json.dumps(stamp) + "\n")
                    os.chmod(dest / ".mirrored", 0o600)
                seen.add(v)
                beat("mirrored", {"latest_version": v})
                LOGGER.info("mirrored v%s", v)
        else:
            beat("collection_empty")
    except BaseException as e:
        beat("error", {"error": repr(e)[:200]})
        LOGGER.error("watcher error: %r", e)
    time.sleep(POLL)
