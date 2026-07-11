"""Print the status of recent Earth Engine batch tasks."""
from __future__ import annotations

import os
from pathlib import Path

import ee
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
ee.Initialize(project=os.environ["EE_PROJECT"])

tasks = ee.batch.Task.list()
print(f"{'state':10} {'type':12} {'description':30} id")
for t in tasks[:20]:
    s = t.status()
    print(f"{s['state']:10} {s.get('task_type',''):12} {s.get('description',''):30} {s.get('id','')}")
