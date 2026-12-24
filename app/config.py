"""Central paths and settings for CareerPath AI.

Everything the user drops in by hand lives in two places:

* ``data/``   -- the collected dataset (``data/processed`` and ``data/raw``,
  exactly the structure the dataset was built with)
* ``models/domain_classifier/model.safetensors`` -- the trained BERT weights

Both locations can be moved with the ``CAREERPATH_DATA_DIR`` and
``CAREERPATH_MODEL_DIR`` environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("CAREERPATH_DATA_DIR", ROOT / "data"))
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"

MODEL_DIR = Path(
    os.environ.get("CAREERPATH_MODEL_DIR", ROOT / "models" / "domain_classifier")
)
MODEL_WEIGHTS = MODEL_DIR / "model.safetensors"

STATIC_DIR = ROOT / "static"
SAMPLES_DIR = ROOT / "samples"

# Upload guard rails
MAX_UPLOAD_BYTES = int(os.environ.get("CAREERPATH_MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}

# How many job rows we keep in memory for matching. The processed dataset can
# be large; 6000 postings is far more than the demo needs and keeps TF-IDF
# indexing fast on a laptop.
MAX_JOBS = int(os.environ.get("CAREERPATH_MAX_JOBS", "6000"))

# Optional semantic matching. Off by default because sentence-transformers
# pulls in torch and downloads a model on first use.
USE_SBERT = os.environ.get("CAREERPATH_USE_SBERT", "0") == "1"
SBERT_MODEL = os.environ.get("CAREERPATH_SBERT_MODEL", "all-MiniLM-L6-v2")
