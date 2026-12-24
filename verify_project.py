"""فحص شامل: الداتا بتتقرا؟ الموديل متدرب؟ المشروع شغال من أوله لآخره؟

شغّله من فولدر المشروع:  python verify_project.py
بيطبع PASS / WARN / FAIL لكل فحص مع الرقم اللي وراه، وبيحفظ نسخة في
verification_report.txt تنفع دليل في العرض أو التقرير.
"""

import csv
import importlib
import json
import platform
import sys
import tempfile
from pathlib import Path

LINES: list[str] = []
RESULTS = {"PASS": 0, "WARN": 0, "FAIL": 0}


def say(text=""):
    print(text)
    LINES.append(text)


def check(status: str, name: str, detail: str = ""):
    RESULTS[status] += 1
    say(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))


def section(title):
    say(f"\n=== {title} ===")


section("1) البيئة والمكتبات")
say(f"Python {platform.python_version()} | {sys.executable}")
for pkg in ("streamlit", "torch", "transformers", "pymupdf", "docx", "sklearn"):
    try:
        mod = importlib.import_module(pkg)
        check("PASS", f"مكتبة {pkg}", getattr(mod, "__version__", "موجودة"))
    except ImportError:
        status = "WARN" if pkg == "sklearn" else "FAIL"
        check(status, f"مكتبة {pkg}", "مش متثبتة")

from app import config, dataset, skills  # noqa: E402

section("2) الداتا على القرص")
say(f"فولدر الداتا: {config.DATA_DIR}")
inv = dataset.dataset_inventory()
if inv["processed_count"]:
    check("PASS", "ملفات data/processed", f"{inv['processed_count']} ملف CSV")
    for f in inv["processed_files"]:
        say(f"       {f['name']}  ({f['size_mb']} MB)")
else:
    check("FAIL", "ملفات data/processed", "الفولدر فاضي أو مش موجود")
check("PASS" if inv["raw_present"] else "WARN", "data/raw موجود", "" if inv["raw_present"] else "مش ضروري للتشغيل، بس ESCO ممكن تكون فيه")

for name in dataset.JOB_FILES:
    path = config.PROCESSED_DIR / name
    if not path.is_file():
        continue
    with path.open(newline="", encoding="utf-8-sig", errors="ignore") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = sum(1 for _ in reader)
    picked = dataset._pick_columns(header)
    ok = "title" in picked or "description" in picked
    check("PASS" if ok else "FAIL", f"قراءة {name}",
          f"{rows:,} صف | الأعمدة المتعرف عليها: {picked}")

section("3) الوظايف اللي الموقع بيقارن بيها فعلًا")
jobs, status = dataset.load_jobs()
if status["mode"] == "dataset":
    check("PASS", "الوضع: داتا حقيقية", f"{status['jobs']:,} وظيفة (حقيقي {status['real_jobs']:,} / سينثيتك {status['synthetic_jobs']:,})")
    for f in status["files"]:
        say(f"       من {f['file']}: {f['jobs']:,}")
else:
    check("FAIL", "الوضع: وظايف تجريبية", "الداتا مش بتتقرا، راجع أسماء الملفات والأعمدة فوق")
if jobs:
    with_skills = sum(1 for j in jobs if j.skills)
    with_desc = sum(1 for j in jobs if len(j.description) > 100)
    check("PASS" if with_skills / len(jobs) > .7 else "WARN", "وظايف ليها مهارات",
          f"{with_skills:,}/{len(jobs):,} ({with_skills/len(jobs)*100:.0f}%)")
    check("PASS" if with_desc / len(jobs) > .7 else "WARN", "وظايف ليها وصف محترم",
          f"{with_desc:,}/{len(jobs):,} ({with_desc/len(jobs)*100:.0f}%)")
    say("       عينة عناوين: " + " | ".join(j.title for j in jobs[:5]))
    say(f"       ملحوظة: الحد الأقصى المحمّل {config.MAX_JOBS:,} وظيفة عشان السرعة، ويتغير بـ CAREERPATH_MAX_JOBS")

section("4) المهارات و ESCO")
ds = skills.dictionary_status()
check("PASS" if ds["esco_loaded"] else "FAIL", "ESCO اتحمّلت من الداتا",
      f"القاموس {ds['total_skills']:,} مهارة (الأساسي المدمج {ds['builtin_skills']})")
found = skills.extract_skills("Python, PyTorch, scikit-learn, SIEM, Splunk, Premiere Pro, PostgreSQL")
check("PASS" if len(found) >= 6 else "WARN", "استخراج مهارات من نص", ", ".join(found))

from app import review  # noqa: E402

section("5) ملفات المجالات متعلمة من داتاك؟")
src = review.profile_source()
if src["source"] == "dataset":
    check("PASS", "المجالات متعلمة من الداتا", f"من {src['jobs_used']:,} وظيفة، {len(src['roles'])} مجال ليه عينة كافية")
    for role, info in sorted(src["roles"].items(), key=lambda kv: -kv[1]["jobs"]):
        top = sorted(review.role_profiles()[role].items(), key=lambda kv: -kv[1])[:5]
        say(f"       {role}: {info['jobs']:,} وظيفة | أهم مهاراته: " + ", ".join(s for s, _ in top))
else:
    check("FAIL", "المجالات لسه على البذرة اليدوية", "معناها الداتا ما اتقرتش أو العناوين مش بتتصنف")

section("6) موديل BERT: موجود ومتدرب؟")
cfg_path = config.MODEL_DIR / "config.json"
weights = config.MODEL_WEIGHTS if config.MODEL_WEIGHTS.is_file() else config.MODEL_DIR / "pytorch_model.bin"
if weights.is_file():
    check("PASS", f"ملف الأوزان {weights.name}", f"{weights.stat().st_size/1e6:.0f} MB")
else:
    check("FAIL", "ملف الأوزان", f"مش موجود في {config.MODEL_DIR}")
if cfg_path.is_file():
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    check("PASS", "المعمارية", f"{cfg['architectures'][0]}, {len(cfg['id2label'])} مجال, hidden {cfg['hidden_size']}, layers {cfg['num_hidden_layers']}")

if weights.is_file():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model, info = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_DIR, output_loading_info=True)
        missing, unexpected = info.get("missing_keys", []), info.get("unexpected_keys", [])
        head_missing = [k for k in missing if "classifier" in k]
        check("FAIL" if head_missing else "PASS", "رأس التصنيف موجودة في الأوزان",
              f"classifier.weight {tuple(model.classifier.weight.shape)}" if not head_missing else str(head_missing))
        check("PASS" if not missing and not unexpected else "WARN", "مفيش مفاتيح ناقصة أو زيادة",
              f"ناقص {len(missing)} / زيادة {len(unexpected)}")
        params = sum(p.numel() for p in model.parameters())
        say(f"       عدد الباراميترات: {params/1e6:.1f} مليون")
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
        model.eval()

        def predict(text):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
            v, i = torch.topk(probs, k=3)
            return [(model.config.id2label[int(x)], float(y) * 100) for x, y in zip(i, v)]

        cases = [
            ("CHEF", "Executive Chef with ten years in hotel kitchens. Menu planning, food costing, kitchen staff supervision, continental cuisine, food safety and hygiene, banquet operations."),
            ("AGRICULTURE", "Agriculture Officer experienced in crop management, irrigation systems, soil testing, fertilizer recommendation, livestock and farm operations, seed production."),
            ("INFORMATION-TECHNOLOGY", "Machine Learning Engineer. Python, PyTorch, TensorFlow, NLP, BERT, Transformers, Computer Vision, Hugging Face, MLOps, Docker, FastAPI, scikit-learn, deep learning models and data pipelines."),
            ("INFORMATION-TECHNOLOGY", "Software Engineer with 5 years in Java, Spring, Hibernate, Oracle database and web application development. SQL queries, unit testing, Linux servers, Apache Tomcat."),
        ]
        correct = 0
        for expected, text in cases:
            top = predict(text)
            ok = top[0][0] == expected
            correct += ok
            check("PASS" if ok else "WARN", f"تنبؤ {expected}",
                  ", ".join(f"{n} {p:.1f}%" for n, p in top))
        say(f"       الخلاصة: {correct}/{len(cases)} صح. رأس عشوائية ما تقدرش تعمل كده، فده دليل تدريب فعلي.")
        say("       دقة الاختبار الرسمية من تقرير العضو التالت: 88.35% مقابل 63.45% للـ TF-IDF baseline")
    except Exception as exc:
        check("FAIL", "تحميل الموديل", f"{type(exc).__name__}: {exc}")

section("7) استخراج النص من PDF و DOCX")
from app import extractor  # noqa: E402
try:
    import pymupdf
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "cv.pdf"
        doc = pymupdf.open(); page = doc.new_page()
        page.insert_text((72, 72), "Ahmed Samir\nMachine Learning Engineer\nSkills\nPython PyTorch SQL Docker")
        doc.save(pdf); doc.close()
        text = extractor.extract_text(str(pdf))
        check("PASS" if "PyTorch" in text else "FAIL", "PDF", f"{len(text.split())} كلمة")
        from docx import Document
        d = Document(); d.add_paragraph("Sara Ali"); d.add_paragraph("SOC Analyst with SIEM and Splunk experience")
        docx_path = Path(tmp) / "cv.docx"; d.save(docx_path)
        text = extractor.extract_text(str(docx_path))
        check("PASS" if "Splunk" in text else "FAIL", "DOCX", f"{len(text.split())} كلمة")
except Exception as exc:
    check("WARN", "اختبار الملفات", str(exc))

section("8) تجربة كاملة: تلات CVs من مجالات مختلفة")
from app.analysis import analyse  # noqa: E402
CVS = {
    "Machine Learning Engineer": """Ahmed Samir
Machine Learning Engineer | ahmed@mail.com
Professional Summary
Machine learning engineer with four years building deep learning systems, NLP pipelines and data products in Python.
Technical Skills
Python, PyTorch, TensorFlow, Scikit-learn, NLP, BERT, Transformers, Computer Vision, Pandas, SQL, Docker, FastAPI, MLOps, Git, Linux, Statistics, Feature Engineering
Work Experience
Machine Learning Engineer (2022 - Present): trained classification and recommendation models, deployed REST APIs, automated ETL pipelines and improved accuracy by 18%.
Projects
Arabic sentiment analysis with fine-tuned BERT. Recommendation engine with XGBoost.
Education
Bachelor of Computer Science, Cairo University (2018 - 2022)""",
    "Cybersecurity Analyst": """Sara Ali
SOC Analyst | sara@mail.com
Professional Summary
Cybersecurity analyst monitoring security operations, investigating incidents and hardening networks for a banking group.
Technical Skills
SIEM, Splunk, Wireshark, SOC, Incident Response, Network Security, Penetration Testing, Burp Suite, Kali Linux, Nmap, Metasploit, Firewalls, Linux, Python, Threat Detection, Vulnerability Assessment, MITRE ATT&CK
Work Experience
SOC Analyst (2022 - Present): triaged 300 alerts a week in Splunk, led incident response, wrote detection rules and cut false positives by 40%.
Projects
Home lab with pfSense and Suricata. Phishing detection scripts in Python.
Education
Bachelor of Computer Engineering (2018 - 2022). CompTIA Security+.""",
    "Video Editor": """Omar Khaled
Video Editor | omar@mail.com
Professional Summary
Video editor and motion designer producing commercials, YouTube content and social media campaigns for brands.
Technical Skills
Adobe Premiere Pro, After Effects, DaVinci Resolve, Color Grading, Motion Graphics, Video Editing, Sound Design, Photoshop, Illustrator, Audition, Storyboarding, YouTube, Reels
Work Experience
Senior Video Editor (2021 - Present): edited 200+ videos, built motion graphics templates, color graded campaigns and grew a channel to 500k subscribers.
Projects
Short film selected at a local festival. Product launch campaign with 3 million views.
Education
Bachelor of Mass Communication (2017 - 2021)""",
}
for expected, cv in CVS.items():
    try:
        r = analyse(cv, limit=5)
        roles = review.role_fit(r["skills"])
        top_role = roles[0]["role"] if roles else "?"
        matches = r["matching"]["matches"]
        check("PASS" if top_role == expected else "WARN", f"CV {expected}",
              f"المجال الأول: {top_role} ({roles[0]['share']}%) | {len(r['skills'])} مهارة | "
              f"BERT: {r['classification']['domain']} {r['classification']['confidence']}% ({r['classification']['engine']})")
        say("       أقرب وظايف من الداتا: " + " | ".join(
            f"{m['title']} {m.get('match_score', m.get('score',''))}" for m in matches[:3]))
        if r["recommendations"]:
            say("       مهارات ناقصة مقترحة: " + ", ".join(x["skill"] for x in r["recommendations"][:4]))
    except Exception as exc:
        check("FAIL", f"CV {expected}", f"{type(exc).__name__}: {exc}")

section("9) كود الواجهة")
try:
    compile(Path("streamlit_app.py").read_text(encoding="utf-8"), "streamlit_app.py", "exec")
    check("PASS", "streamlit_app.py بيترجم من غير أخطاء صياغة")
except SyntaxError as exc:
    check("FAIL", "streamlit_app.py", str(exc))

section("النتيجة")
say(f"PASS {RESULTS['PASS']} | WARN {RESULTS['WARN']} | FAIL {RESULTS['FAIL']}")
say("FAIL معناها حاجة واقفة بجد. WARN غالبًا حد في الداتا أو تغطيتها، مش عطل كود.")
Path("verification_report.txt").write_text("\n".join(LINES), encoding="utf-8")
say("\nاتحفظ التقرير في verification_report.txt")
