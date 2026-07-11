"""One-stop Earth Engine initialization.

Earth Engine requires every Python session to authenticate and bind to a
Google Cloud project. We load the project ID from a local `.env` file so
the value never lands in git.
"""
from __future__ import annotations

import os
from pathlib import Path

import ee
from dotenv import load_dotenv


def init(project: str | None = None) -> None:
    """Authenticate (if needed) and initialize Earth Engine.

    Pass `project` explicitly, or set `EE_PROJECT` in a `.env` file at the
    repo root. The first call ever on a machine will open a browser tab
    to grant Earth Engine access; subsequent calls reuse the cached token.
    """
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError(
            "EE_PROJECT not set. Copy .env.example to .env and add your "
            "Google Cloud project ID."
        )

    try:
        ee.Initialize(project=project)
    except ee.EEException:
        ee.Authenticate()
        ee.Initialize(project=project)


if __name__ == "__main__":
    init()
    print("Earth Engine initialized OK.")
    print("Sanity check — number of AlphaEarth annual images:",
          ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").size().getInfo())
