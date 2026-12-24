"""One CV in, one report out.

Both interfaces call this: the Streamlit app the team presents with, and the
optional FastAPI site. Keeping the journey in a single place means the two
can never quietly disagree about what a report contains.
"""

from __future__ import annotations

import re

from . import classifier, dataset, extractor, matching, skills

DISCLAIMER = (
    "Match scores measure similarity between your CV and a posting. They are not "
    "a probability of being hired, and they don't replace a human decision."
)


def _profile(sections: dict, cleaned: str) -> dict:
    """A few human details for the top of the report, when the CV states them."""
    header = sections.get("Other Information", "")
    first_lines = [line.strip() for line in (header or cleaned).split("\n") if line.strip()]
    name = ""
    for line in first_lines[:3]:
        if "@" not in line and not re.search(r"\d{4,}", line) and 2 <= len(line.split()) <= 5:
            name = line.title() if line.isupper() else line
            break
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", cleaned)
    years = re.findall(r"(19|20)\d{2}", cleaned)
    return {
        "name": name,
        "email": email.group(0) if email else "",
        "summary": sections.get("Professional Summary", "")[:600],
        "sections_found": [s for s in sections if s != "Other Information"],
        "word_count": len(cleaned.split()),
        "years_mentioned": len(set(years)),
    }


def _strengths(sections: dict, cv_skills: list[str], classification: dict) -> list[str]:
    notes = []
    if len(cv_skills) >= 10:
        notes.append(f"A broad, concrete skill set: {len(cv_skills)} recognised skills, not vague claims.")
    elif cv_skills:
        notes.append(f"{len(cv_skills)} recognised skills, with room to name the tools behind your projects.")
    if "Projects" in sections:
        notes.append("Projects are described separately, which is exactly what a reviewer scans for.")
    if "Experience" in sections:
        notes.append("Work experience is present and dated, so your timeline reads clearly.")
    if "Education" in sections:
        notes.append("Education and coursework back up the technical skills you list.")
    if classification["confidence"] >= 60:
        notes.append(
            f"Your CV reads consistently as {classification['domain']}, "
            "so it won't confuse an automated screen."
        )
    missing = [s for s in ("Professional Summary", "Projects", "Certifications") if s not in sections]
    if missing:
        notes.append(f"Worth adding: a {' and '.join(missing)} section would round the story out.")
    return notes


def analyse(text: str, limit: int = 8, filename: str = "") -> dict:
    processed = extractor.preprocess_resume(text)
    cleaned, sections = processed["cleaned_text"], processed["sections"]
    if len(cleaned.split()) < 25:
        raise ValueError("That file didn't contain enough readable text to analyse.")

    classification = classifier.classify_domain(cleaned)
    cv_skills = skills.extract_skills(cleaned)
    ranking = matching.rank_jobs(cleaned, cv_skills, classification["domain"], limit=limit)
    _, job_status = dataset.load_jobs()

    return {
        "filename": filename,
        "profile": _profile(sections, cleaned),
        "sections": sections,
        "cleaned_text": cleaned,
        "classification": classification,
        "skills": cv_skills,
        "strengths": _strengths(sections, cv_skills, classification),
        "matching": ranking,
        "recommendations": matching.learning_recommendations(ranking["matches"]),
        "data_mode": job_status["mode"],
        "disclaimer": DISCLAIMER,
    }
