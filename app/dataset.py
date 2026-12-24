"""Loading the job pool the CV gets matched against.

The dataset itself never travelled through chat, so this loader is deliberately
forgiving about column names: it looks for the usual spellings of title,
description, skills, company and location, and it works with the exact file
names from the collected dataset::

    data/processed/jobs_real_train.csv     (also _val, _test)
    data/processed/jobs_synthetic_train.csv
    data/processed/synthetic_jobs_structured.csv
    data/processed/careerpath_master.csv

Real postings load first, synthetic ones only top the pool up, and duplicates
(same title + same opening of the description) collapse into one. When no
dataset is present at all, the app falls back to a small built-in sample so
the interface can be demoed end to end -- the UI always says which mode it's in.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import config
from .skills import extract_skills, normalize_skills

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

JOB_FILES = [
    "jobs_real_train.csv",
    "jobs_real_val.csv",
    "jobs_real_test.csv",
    "synthetic_jobs_structured.csv",
    "jobs_synthetic_train.csv",
    "jobs_synthetic_val.csv",
    "jobs_synthetic_test.csv",
]

# Column spellings, most specific first. Keys are compared with punctuation
# and case removed, so "Job Title", "job_title" and "jobTitle" all match.
COLUMN_CANDIDATES = {
    "title": ["jobtitle", "title", "position", "role", "occupation", "jobname", "name"],
    "description": [
        "jobdescription", "description", "jobtext", "text", "details",
        "summary", "responsibilities", "jobsummary", "content", "body",
    ],
    "skills": [
        "requiredskills", "skills", "skillset", "jobskills", "skill",
        "requirements", "qualifications", "technologies", "techstack",
    ],
    "company": ["company", "companyname", "employer", "organization", "organisation"],
    "location": ["location", "city", "joblocation", "place"],
    "domain": ["domain", "category", "field", "industry", "label", "jobcategory"],
    "level": ["experiencelevel", "level", "seniority", "experience"],
    "source": ["source", "dataset", "origin"],
    "id": ["jobid", "id", "uid", "index"],
}


@dataclass
class Job:
    id: str
    title: str
    description: str
    skills: list[str] = field(default_factory=list)
    company: str = ""
    location: str = ""
    domain: str = ""
    level: str = ""
    source: str = "sample"

    @property
    def text(self) -> str:
        return " ".join(
            part for part in [self.title, self.title, self.domain,
                              " ".join(self.skills), self.description] if part
        )

    def public(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "domain": self.domain,
            "level": self.level,
            "skills": self.skills,
            "source": self.source,
            "description": self.description[:900],
        }


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _pick_columns(fieldnames: list[str]) -> dict[str, str]:
    by_key = {_key(name): name for name in fieldnames if name}
    picked, used = {}, set()
    for field_name, candidates in COLUMN_CANDIDATES.items():
        for candidate in candidates:
            if candidate in by_key and by_key[candidate] not in used:
                picked[field_name] = by_key[candidate]
                used.add(by_key[candidate])
                break
    return picked


def _clean(value, limit: int = 4000) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return "" if text.lower() in {"nan", "none", "null", "-"} else text[:limit]


def _read_jobs_file(path: Path, source: str, budget: int) -> list[Job]:
    jobs: list[Job] = []
    try:
        with path.open(newline="", encoding="utf-8-sig", errors="ignore") as fh:
            sample = fh.read(16384)
            fh.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(fh, dialect=dialect)
            if not reader.fieldnames:
                return jobs
            columns = _pick_columns(reader.fieldnames)
            if "title" not in columns and "description" not in columns:
                return jobs

            for index, row in enumerate(reader):
                if len(jobs) >= budget:
                    break
                get = lambda name: _clean(row.get(columns[name])) if name in columns else ""
                title = get("title") or "Untitled role"
                description = get("description")
                if len(description) < 40 and title == "Untitled role":
                    continue
                skills = normalize_skills(row.get(columns["skills"])) if "skills" in columns else []
                if not skills:
                    skills = extract_skills(f"{title}\n{description}")
                jobs.append(Job(
                    id=f"{path.stem}-{get('id') or index}",
                    title=title[:140],
                    description=description,
                    skills=skills,
                    company=get("company")[:80],
                    location=get("location")[:80],
                    domain=get("domain")[:60],
                    level=get("level")[:40],
                    source=source,
                ))
    except Exception:
        return jobs
    return jobs


@lru_cache(maxsize=1)
def load_jobs() -> tuple[list[Job], dict]:
    """Return (jobs, status). Cached for the life of the process."""
    jobs: list[Job] = []
    seen: set[tuple[str, str]] = set()
    files_used = []

    for name in JOB_FILES:
        if len(jobs) >= config.MAX_JOBS:
            break
        path = config.PROCESSED_DIR / name
        if not path.is_file():
            continue
        source = "real" if "real" in name else "synthetic"
        rows = _read_jobs_file(path, source, config.MAX_JOBS - len(jobs))
        added = 0
        for job in rows:
            fingerprint = (_key(job.title), _key(job.description[:160]))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            jobs.append(job)
            added += 1
        if added:
            files_used.append({"file": name, "jobs": added, "source": source})

    if jobs:
        return jobs, {
            "mode": "dataset",
            "jobs": len(jobs),
            "files": files_used,
            "real_jobs": sum(1 for j in jobs if j.source == "real"),
            "synthetic_jobs": sum(1 for j in jobs if j.source != "real"),
        }

    from .sample_jobs import SAMPLE_JOBS

    return list(SAMPLE_JOBS), {
        "mode": "sample",
        "jobs": len(SAMPLE_JOBS),
        "files": [],
        "real_jobs": 0,
        "synthetic_jobs": 0,
    }


def dataset_inventory() -> dict:
    """Which expected dataset files are actually on disk right now."""
    def listing(directory: Path) -> list[dict]:
        if not directory.is_dir():
            return []
        return [
            {"name": p.name, "size_mb": round(p.stat().st_size / 1_048_576, 2)}
            for p in sorted(directory.glob("*.csv"))
        ]

    processed = listing(config.PROCESSED_DIR)
    return {
        "data_dir": str(config.DATA_DIR),
        "processed_files": processed,
        "processed_count": len(processed),
        "raw_present": config.RAW_DIR.is_dir()
        and any(p.name != ".gitkeep" for p in config.RAW_DIR.iterdir()),
    }
