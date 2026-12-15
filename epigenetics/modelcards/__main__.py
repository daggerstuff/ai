"""Model-card builder CLI (PIX-5245).

Run: ``uv run python -m epigenetics.modelcards.build``
"""

from __future__ import annotations

from epigenetics.modelcards.build import build_all


def main() -> None:
    written = build_all()
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
