"""CLI entrypoint: launch the FastAPI server via uvicorn."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    """Parse CLI args and run the ASGI server."""
    parser = argparse.ArgumentParser(description="Run the iRA backend server.")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(
        "tata_backend.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
