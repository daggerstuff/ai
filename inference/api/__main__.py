"""Container entrypoint for the inference API service.

Serves ``ai.inference.api.index:app`` on 0.0.0.0 so the container
HEALTHCHECK on ``/health`` keeps working after the duplicate ``api/``
package was removed.
"""

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "ai.inference.api.index:app",
        host="0.0.0.0",
        port=int(os.getenv("PIXEL_API_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
