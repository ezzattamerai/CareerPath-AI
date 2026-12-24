"""Smoke tests:  python -m pytest tests -q   (or just run this file)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import classifier, dataset, extractor, matching, skills  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
SAMPLE = (Path(__file__).parent.parent / "samples" / "sample_resume.txt").read_text(encoding="utf-8")


def test_sections_and_skills():
    processed = extractor.preprocess_resume(SAMPLE)
    assert "Technical Skills" in processed["sections"]
    assert "Experience" in processed["sections"]
    found = skills.extract_skills(processed["cleaned_text"])
    for expected in ("Python", "SQL", "Pandas", "Scikit-learn", "C++"):
        assert expected in found, found


def test_skill_spellings_normalise():
    found = skills.extract_skills("I use sklearn, postgres, powerbi and node.js daily.")
    assert {"Scikit-learn", "PostgreSQL", "Power BI", "Node.js"} <= set(found)


def test_domain_fallback_is_labelled():
    result = classifier.classify_domain(SAMPLE)
    assert result["domain"]
    assert result["predictions"]
    if not result["is_trained_model"]:
        assert result["engine"] == "Keyword fallback"


def test_ranking_explains_itself():
    cv_skills = skills.extract_skills(SAMPLE)
    ranking = matching.rank_jobs(SAMPLE, cv_skills, "Information Technology", limit=5)
    assert len(ranking["matches"]) == 5
    scores = [job["score"] for job in ranking["matches"]]
    assert scores == sorted(scores, reverse=True)
    best = ranking["matches"][0]
    assert best["matched_skills"] and best["reasons"]
    assert "Data" in best["title"] or "Python" in best["title"], best["title"]


def test_dataset_loader_accepts_odd_columns(tmp_path=None):
    import tempfile

    directory = Path(tmp_path or tempfile.mkdtemp())
    csv_path = directory / "jobs_real_train.csv"
    csv_path.write_text(
        'Job Title,Job Description,Required Skills,Company Name,Location\n'
        '"Data Analyst","We need someone who writes SQL and builds Power BI dashboards '
        'from sales data every week for the retail team.","[\'SQL\', \'PowerBI\', \'Excel\']",'
        '"Acme","Cairo"\n',
        encoding="utf-8",
    )
    jobs = dataset._read_jobs_file(csv_path, "real", 10)
    assert len(jobs) == 1
    assert jobs[0].title == "Data Analyst"
    assert jobs[0].company == "Acme"
    assert "Power BI" in jobs[0].skills, jobs[0].skills


def test_api_endpoints():
    assert client.get("/").status_code == 200
    status = client.get("/api/status").json()
    assert status["jobs"]["jobs"] > 0
    assert status["model"]["labels"] == 24
    assert client.get("/api/metrics").json()["test_samples"] == 249
    assert client.get("/api/jobs", params={"q": "python"}).json()["total"] > 0

    report = client.post("/api/analyze-text", json={"text": SAMPLE, "limit": 6}).json()
    assert report["profile"]["name"]
    assert len(report["matching"]["matches"]) == 6
    assert report["recommendations"]
    assert "not" in report["disclaimer"]

    assert client.post("/api/analyze-text", json={"text": "too short"}).status_code == 422
    bad = client.post("/api/analyze", files={"file": ("cv.txt", b"hello", "text/plain")})
    assert bad.status_code == 400


def test_docx_and_pdf_uploads():
    import io

    from docx import Document

    document = Document()
    for line in SAMPLE.splitlines():
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    response = client.post(
        "/api/analyze",
        files={"file": ("cv.docx", buffer.getvalue(),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["skills"]

    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    y = 60
    for line in SAMPLE.splitlines():
        page.insert_text((50, y), line[:95], fontsize=10)
        y += 16
    response = client.post(
        "/api/analyze", files={"file": ("cv.pdf", pdf.tobytes(), "application/pdf")}
    )
    assert response.status_code == 200, response.text
    assert "Python" in response.json()["skills"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("\nAll checks passed.")
