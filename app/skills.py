"""Skill extraction.

Member 4's task wasn't available when the site was built, so this module
implements the proposal's plan directly and keeps the door open for their
version: keep the ``extract_skills(text) -> list[str]`` signature and the rest
of the app won't notice the swap.

Two sources feed the dictionary:

* a built-in catalogue of technical skills with their common spellings
  (``sklearn`` -> Scikit-learn, ``postgres`` -> PostgreSQL, ...), so the app
  works before the dataset arrives;
* the ESCO export in ``data/processed/esco_skills.csv`` (or
  ``data/raw/esco/skills_en.csv``) once the dataset is dropped in. ESCO has
  thousands of entries, many of them long phrases, so we only adopt short
  labels that don't collide with ordinary English words.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache

from . import config

# Canonical name -> spellings we accept in text (lowercase).
BUILTIN_SKILLS: dict[str, list[str]] = {
    # Languages
    "Python": ["python"],
    "SQL": ["sql"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp"],
    "C": ["c programming", "c language"],
    "R": ["r programming", "r language", "rstudio"],
    "Go": ["golang", "go programming"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "MATLAB": ["matlab"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Bash": ["bash", "shell scripting"],
    # Data analysis
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Excel": ["excel", "microsoft excel", "spreadsheets"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Plotly": ["plotly"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboard"],
    "Data Cleaning": ["data cleaning", "data wrangling", "data preprocessing", "preprocessing"],
    "Statistics": ["statistics", "statistical analysis", "hypothesis testing"],
    "A/B Testing": ["a/b testing", "ab testing", "experimentation"],
    "ETL": ["etl", "data pipelines", "data pipeline"],
    "Exploratory Data Analysis": ["exploratory data analysis", "eda"],
    # Machine learning / AI
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning", "neural networks", "neural network"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "Keras": ["keras"],
    "Hugging Face": ["hugging face", "huggingface"],
    "Transformers": ["transformers", "transformer models"],
    "BERT": ["bert"],
    "NLP": ["nlp", "natural language processing", "text mining"],
    "Computer Vision": ["computer vision", "image classification", "opencv"],
    "Classification": ["classification"],
    "Regression": ["regression"],
    "Clustering": ["clustering", "k-means", "kmeans"],
    "Feature Engineering": ["feature engineering", "feature selection"],
    "Model Evaluation": ["model evaluation", "cross-validation", "cross validation", "hyperparameter tuning"],
    "XGBoost": ["xgboost", "lightgbm", "gradient boosting", "random forest"],
    "Time Series": ["time series", "forecasting"],
    "Recommender Systems": ["recommender systems", "recommendation systems", "recommendation system"],
    "LLMs": ["llm", "llms", "large language models", "generative ai", "prompt engineering"],
    "MLOps": ["mlops", "model deployment", "model serving"],
    "OCR": ["ocr", "tesseract"],
    # Backend / web
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express": ["express.js", "expressjs"],
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular"],
    "Vue.js": ["vue.js", "vuejs"],
    "REST APIs": ["rest api", "rest apis", "restful", "api development", "apis"],
    "GraphQL": ["graphql"],
    "Spring Boot": ["spring boot", "spring framework"],
    "Laravel": ["laravel"],
    "ASP.NET": ["asp.net", ".net", "dotnet"],
    "Authentication": ["authentication", "authorization", "jwt", "oauth"],
    "Microservices": ["microservices"],
    "Web Scraping": ["web scraping", "beautifulsoup", "scrapy"],
    "Streamlit": ["streamlit"],
    # Databases
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "SQLite": ["sqlite"],
    "MongoDB": ["mongodb", "mongo db"],
    "Redis": ["redis"],
    "SQL Server": ["sql server", "mssql", "t-sql"],
    "Oracle": ["oracle database", "pl/sql"],
    "Database Design": ["database design", "database systems", "data modeling", "data modelling", "erd"],
    "NoSQL": ["nosql"],
    "Elasticsearch": ["elasticsearch"],
    # Cloud / DevOps / tooling
    "Git": ["git", "github", "gitlab", "version control"],
    "Docker": ["docker", "containers", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "s3", "ec2"],
    "Azure": ["azure"],
    "Google Cloud": ["google cloud", "gcp", "bigquery"],
    "CI/CD": ["ci/cd", "continuous integration", "github actions", "jenkins"],
    "Linux": ["linux", "unix"],
    "Apache Spark": ["apache spark", "pyspark", "spark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow"],
    "Kafka": ["kafka"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    # Engineering practice
    "Data Structures": ["data structures"],
    "Algorithms": ["algorithms", "algorithm design"],
    "OOP": ["oop", "object-oriented", "object oriented programming"],
    "Unit Testing": ["unit testing", "pytest", "jest", "test-driven"],
    "Agile": ["agile", "scrum", "kanban"],
    "System Design": ["system design", "software architecture"],
    "Cybersecurity": ["cybersecurity", "cyber security", "information security"],
    "Networking": ["networking", "tcp/ip", "ccna"],
    "Figma": ["figma"],
    "UI/UX Design": ["ui/ux", "ux design", "ui design", "user experience"],
    "Flutter": ["flutter", "dart"],
    "Android Development": ["android development", "android studio"],
    "iOS Development": ["ios development"],
    "PowerPoint": ["powerpoint"],
    "Business Intelligence": ["business intelligence"],
    "CRM": ["crm", "salesforce", "hubspot"],
    "Accounting": ["accounting", "bookkeeping", "financial statements"],
    "Financial Analysis": ["financial analysis", "financial modeling", "financial modelling"],
    "Marketing": ["digital marketing", "seo", "social media marketing", "content marketing"],
    "Project Management": ["project management", "pmp"],
    "Customer Service": ["customer service", "customer support"],
    "Communication": ["communication skills", "presentation skills", "presenting insights"],
    "Problem Solving": ["problem solving", "problem-solving", "analytical thinking"],
    "Teamwork": ["teamwork", "team work", "collaboration"],
    # Cybersecurity / IT
    "Penetration Testing": ["penetration testing", "pen testing", "pentesting", "ethical hacking"],
    "SOC": ["soc", "security operations center", "security operations centre"],
    "SIEM": ["siem"],
    "Splunk": ["splunk"],
    "Wireshark": ["wireshark", "packet analysis"],
    "Nmap": ["nmap"],
    "Burp Suite": ["burp suite", "burpsuite"],
    "Kali Linux": ["kali linux", "kali"],
    "Metasploit": ["metasploit"],
    "Firewalls": ["firewall", "firewalls", "fortinet", "palo alto"],
    "Vulnerability Assessment": ["vulnerability assessment", "vulnerability scanning", "nessus", "qualys"],
    "Incident Response": ["incident response", "incident handling", "digital forensics", "forensics"],
    "Threat Intelligence": ["threat intelligence", "threat hunting", "mitre att&ck", "mitre"],
    "Cryptography": ["cryptography", "encryption"],
    "Security+": ["security+", "comptia security", "ceh", "cissp", "ccna security"],
    "Active Directory": ["active directory", "windows server"],
    "IT Support": ["it support", "help desk", "helpdesk", "technical support", "troubleshooting"],
    "Network Security": ["network security", "vpn", "ids", "ips", "endpoint security"],
    "OWASP": ["owasp", "web security", "application security", "appsec"],
    # Video / media / design
    "Video Editing": ["video editing", "video editor", "montage", "editing videos"],
    "Adobe Premiere Pro": ["premiere pro", "adobe premiere", "premiere"],
    "After Effects": ["after effects"],
    "DaVinci Resolve": ["davinci resolve", "davinci"],
    "Final Cut Pro": ["final cut"],
    "CapCut": ["capcut"],
    "Motion Graphics": ["motion graphics", "motion design"],
    "Color Grading": ["color grading", "colour grading", "color correction"],
    "Animation": ["animation", "2d animation", "3d animation", "blender"],
    "Sound Design": ["sound design", "audio editing", "audition"],
    "Photoshop": ["photoshop"],
    "Illustrator": ["illustrator"],
    "InDesign": ["indesign"],
    "Canva": ["canva"],
    "Graphic Design": ["graphic design", "graphic designer", "branding", "logo design", "visual identity"],
    "Photography": ["photography", "photo editing", "lightroom"],
    "Videography": ["videography", "cinematography", "camera operation", "filming"],
    "Typography": ["typography"],
    "Prototyping": ["prototyping", "wireframing", "wireframes", "user research", "usability testing"],
    # Marketing / content / business
    "Social Media": ["social media", "social media management", "community management"],
    "Content Writing": ["content writing", "copywriting", "content creation", "scriptwriting"],
    "SEO": ["seo", "search engine optimization"],
    "Google Analytics": ["google analytics", "ga4"],
    "Paid Ads": ["meta ads", "facebook ads", "google ads", "media buying", "paid advertising", "ppc"],
    "Email Marketing": ["email marketing", "mailchimp"],
    "Recruitment": ["recruitment", "talent acquisition", "hiring", "interviewing", "onboarding"],
    "Payroll": ["payroll", "personnel", "hr operations", "human resources"],
    "Sales": ["sales", "b2b", "b2c", "lead generation", "cold calling"],
    "Negotiation": ["negotiation", "closing deals"],
    "Software Testing": ["software testing", "manual testing", "qa testing", "test cases", "quality assurance"],
    "Selenium": ["selenium", "test automation", "automation testing", "cypress", "playwright"],
    "Jira": ["jira", "trello", "asana"],
    "Data Entry": ["data entry"],
    "English": ["english fluent", "fluent english"],
}

# ESCO labels that are just ordinary words would create false positives in
# almost any CV, so single generic words don't make the cut.
_ESCO_BLOCKLIST = {
    "read", "write", "plan", "work", "use", "manage", "lead", "team",
    "report", "research", "design", "test", "sell", "teach", "drive",
    "clean", "cook", "build", "speak", "listen", "think", "learn",
}

_LABEL_COLUMNS = (
    "preferredlabel", "preferred_label", "skill", "skill_name", "name",
    "label", "title",
)
_ALIAS_COLUMNS = ("altlabels", "alt_labels", "aliases", "synonyms")


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _load_esco_skills() -> dict[str, list[str]]:
    candidates = [
        config.PROCESSED_DIR / "esco_skills.csv",
        config.RAW_DIR / "esco" / "skills_en.csv",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {}

    skills: dict[str, list[str]] = {}
    try:
        with path.open(newline="", encoding="utf-8-sig", errors="ignore") as fh:
            sample = fh.read(8192)
            fh.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t") if sample else csv.excel
            reader = csv.DictReader(fh, dialect=dialect)
            if not reader.fieldnames:
                return {}
            fields = {_norm_key(f): f for f in reader.fieldnames if f}
            label_col = next((fields[c] for c in _LABEL_COLUMNS if c in fields), None)
            if label_col is None:
                return {}
            alias_col = next((fields[c] for c in _ALIAS_COLUMNS if c in fields), None)

            for row in reader:
                label = (row.get(label_col) or "").strip()
                words = label.split()
                # Keep concise, specific labels only.
                if not label or len(words) > 4 or len(label) < 3:
                    continue
                if len(words) == 1 and label.lower() in _ESCO_BLOCKLIST:
                    continue
                canonical = label if any(c.isupper() for c in label) else label.title()
                aliases = {label.lower()}
                if alias_col and row.get(alias_col):
                    for alias in re.split(r"[|\n;]", row[alias_col]):
                        alias = alias.strip().lower()
                        if 3 <= len(alias) <= 45 and len(alias.split()) <= 4:
                            aliases.add(alias)
                skills.setdefault(canonical, sorted(aliases))
    except Exception:
        return {}
    return skills


@lru_cache(maxsize=1)
def skill_dictionary() -> dict[str, list[str]]:
    merged = dict(_load_esco_skills())
    # Built-in spellings win: they're tuned for CVs.
    merged.update(BUILTIN_SKILLS)
    return merged


_TOKEN = re.compile(r"\.?[a-z0-9]+(?:\+\+|#|\.[a-z0-9]+)*")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    """Tokenised alias -> canonical name.

    ESCO brings thousands of labels with it, so extraction looks phrases up
    in this dictionary instead of running a regular expression per skill.
    That is the difference between loading a few thousand postings in a
    second and appearing to hang on a blank page.
    """
    index: dict[str, str] = {}
    for canonical, aliases in skill_dictionary().items():
        for alias in [canonical, *aliases]:
            key = " ".join(_tokens(alias))
            if key:
                # Later entries win, and the built-in spellings come last.
                index[key] = canonical
    return index


def extract_skills(text: str) -> list[str]:
    """Return the canonical skills mentioned in ``text``, in order of appearance."""
    if not text:
        return []
    tokens = _tokens(text)
    index = _alias_index()
    found: dict[str, int] = {}
    for start in range(len(tokens)):
        for size in range(1, 6):
            if start + size > len(tokens):
                break
            canonical = index.get(" ".join(tokens[start:start + size]))
            if canonical and canonical not in found:
                found[canonical] = start
    return [name for name, _ in sorted(found.items(), key=lambda kv: kv[1])]


def normalize_skills(raw) -> list[str]:
    """Turn a dataset skills cell (list, JSON-ish string, or delimited text)
    into canonical skill names where we know them."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items = [str(item) for item in raw]
    else:
        text = str(raw).strip()
        if not text or text.lower() in {"nan", "none", "[]"}:
            return []
        text = text.strip("[]")
        items = re.split(r"[|;]|\",\s*\"|',\s*'|,(?![^()]*\))", text)

    index = _alias_index()
    result: list[str] = []
    for item in items:
        cleaned = item.strip().strip("\"'").strip()
        if not cleaned or len(cleaned) > 60:
            continue
        canonical = index.get(
            " ".join(_tokens(cleaned)),
            cleaned.title() if cleaned.islower() else cleaned,
        )
        if canonical not in result:
            result.append(canonical)
    return result[:30]


def dictionary_status() -> dict:
    total = len(skill_dictionary())
    return {
        "builtin_skills": len(BUILTIN_SKILLS),
        "total_skills": total,
        "esco_loaded": total > len(BUILTIN_SKILLS),
    }