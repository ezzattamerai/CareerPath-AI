"""Resume text extraction and preprocessing.

This is team member 2's module (``resume_extractor.py``), kept as they wrote
it, with three integration changes:

1. The Tesseract path comes from the ``TESSERACT_CMD`` environment variable
   instead of a hard-coded Windows path, and OCR quietly switches off when
   Tesseract or pytesseract isn't available.
2. ``fitz`` / ``docx`` are imported inside the functions so the web app still
   starts (in paste-text mode) before the optional dependencies are installed.
3. The command-line demo moved out; the web layer calls ``extract_text`` and
   ``preprocess_resume`` directly.

The simpler duplicate logic in ``resume_preprocessing.py`` wasn't kept -- this
file already has the better version of both functions.
"""

from __future__ import annotations

import os
import re

OCR_LANGUAGE = os.environ.get("CAREERPATH_OCR_LANGUAGE", "ara+eng")
OCR_MIN_TEXT_CHARS = 30


def _ocr_page(page) -> str:
    """Run Tesseract on a rendered PDF page. Returns '' when OCR is unusable."""
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    tesseract_cmd = os.environ.get("TESSERACT_CMD")
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(
            image, lang=OCR_LANGUAGE, config="--psm 6"
        ).strip()
    except Exception:
        return ""


def extract_pdf_text(file_path: str) -> str:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "PyMuPDF is not installed, so PDFs can't be read yet. "
            "Run: pip install -r requirements.txt"
        ) from exc

    extracted_pages = []
    try:
        with fitz.open(file_path) as pdf:
            for page in pdf:
                page_text = page.get_text("text").strip()
                if len(page_text) < OCR_MIN_TEXT_CHARS:
                    ocr_text = _ocr_page(page)
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text
                extracted_pages.append(page_text)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not read PDF file: {exc}") from exc
    return "\n".join(extracted_pages)


def extract_docx_text(file_path: str) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "python-docx is not installed, so DOCX files can't be read yet. "
            "Run: pip install -r requirements.txt"
        ) from exc

    try:
        document = Document(file_path)
        extracted_text = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                extracted_text.append(text)
        for table in document.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells]
                if any(row_text):
                    extracted_text.append(" | ".join(row_text))
        return "\n".join(extracted_text)
    except Exception as exc:
        raise RuntimeError(f"Could not read DOCX file: {exc}") from exc


def extract_text(file) -> str:
    file_path = str(file).strip().strip('"').strip("'")

    if not os.path.isfile(file_path):
        raise FileNotFoundError("File does not exist!")
    if os.path.getsize(file_path) == 0:
        raise ValueError("The file is empty!")

    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".pdf":
        text = extract_pdf_text(file_path)
    elif extension == ".docx":
        text = extract_docx_text(file_path)
    else:
        raise ValueError("Unsupported file format! Use PDF or DOCX.")

    if not text.strip():
        raise ValueError(
            "No readable text found in the file! If it's a scanned CV, "
            "install Tesseract OCR and set TESSERACT_CMD."
        )
    return text


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[^\w\s@.+#&()/,\-:|]", " ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


SECTION_HEADINGS = {
    "Professional Summary": [
        "professional summary", "summary", "profile", "career objective",
        "objective", "about me", "الملخص المهني", "الهدف الوظيفي",
    ],
    "Education": [
        "education", "academic background", "educational background",
        "التعليم", "المؤهل الدراسي",
    ],
    "Technical Skills": [
        "technical skills", "skills", "technical knowledge", "core skills",
        "technologies", "tech stack", "ال مهارات التقنية",
        "المهارات التقنية", "المهارات",
    ],
    "Projects": [
        "projects", "personal projects", "academic projects",
        "selected projects", "المشاريع",
    ],
    "Experience": [
        "experience", "work experience", "professional experience",
        "employment history", "internships", "الخبرات", "الخبرة العملية",
    ],
    "Certifications": [
        "certifications", "certificates", "courses", "الشهادات", "الدورات",
    ],
    "Languages": ["languages", "language skills", "اللغات"],
}


def normalize_heading(line: str) -> str:
    line = line.strip().lower()
    return re.sub(r"^[#*\s]+|[#*:\s]+$", "", line)


def split_resume_sections(text: str) -> dict:
    sections: dict[str, list[str]] = {"Other Information": []}
    current_section = "Other Information"

    heading_lookup = {}
    for section, headings in SECTION_HEADINGS.items():
        for heading in headings:
            heading_lookup[normalize_heading(heading)] = section

    for line in text.split("\n"):
        normalized_line = normalize_heading(line)
        if normalized_line in heading_lookup:
            current_section = heading_lookup[normalized_line]
            sections.setdefault(current_section, [])
        else:
            sections[current_section].append(line)

    return {
        section: content
        for section, lines in sections.items()
        if (content := "\n".join(lines).strip())
    }


def preprocess_resume(original_text: str) -> dict:
    cleaned = clean_text(original_text)
    return {
        "original_text": original_text,
        "cleaned_text": cleaned,
        "sections": split_resume_sections(cleaned),
    }
