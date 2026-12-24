"""Job ranking and skill-gap analysis (members 5 and 6, implemented here).

The proposal asks for a TF-IDF baseline and a Sentence-BERT semantic model,
with every score explained rather than presented as a bare number. This module
does exactly that, and it's honest about which engine produced a result:

* **TF-IDF + cosine** always runs. It's implemented with the standard library
  so the base install stays light, and it's fast enough for a few thousand
  postings.
* **Sentence-BERT** kicks in only when ``CAREERPATH_USE_SBERT=1`` and
  ``sentence-transformers`` is installed, because that pulls in torch and
  downloads weights on first use.

The headline score blends text similarity with skill coverage, and the API
returns both ingredients so the interface can show its working. It is a
similarity indicator, never a probability of being hired.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from . import config
from .dataset import Job, load_jobs
from .review import role_alignment, role_vector

STOPWORDS = set(
    """a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers him his how i if
    in into is it its itself just me more most my no nor not now of off on once only
    or other our ours out over own same she should so some such than that the their
    them then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours
    experience work working team role job candidate skills skill ability strong
    knowledge years year plus including include required requirements etc well good
    excellent using use used based within across help support ensure develop
    development design build building create maintain provide related relevant""".split()
)

_TOKEN = re.compile(r"[a-z][a-z0-9+#.]{1,30}")


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        token = raw.strip(".")
        if len(token) < 2 or token in STOPWORDS:
            continue
        tokens.append(token)
    # Bigrams carry phrases like "machine learning" and "power bi".
    tokens.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    return tokens


class TfidfIndex:
    def __init__(self, documents: list[str]):
        self.doc_tokens = [Counter(tokenize(doc)) for doc in documents]
        total = max(len(documents), 1)
        frequency = Counter()
        for counts in self.doc_tokens:
            frequency.update(counts.keys())
        self.idf = {
            term: math.log((1 + total) / (1 + count)) + 1.0
            for term, count in frequency.items()
        }
        self.vectors = [self._vectorise(counts) for counts in self.doc_tokens]

    def _vectorise(self, counts: Counter) -> dict[str, float]:
        vector = {
            term: (1 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def similarities(self, text: str) -> list[float]:
        query = self._vectorise(Counter(tokenize(text)))
        if not query:
            return [0.0] * len(self.vectors)
        return [
            sum(weight * vector.get(term, 0.0) for term, weight in query.items())
            for vector in self.vectors
        ]


@lru_cache(maxsize=1)
def _tfidf_index() -> TfidfIndex:
    jobs, _ = load_jobs()
    return TfidfIndex([job.text for job in jobs])


@lru_cache(maxsize=1)
def _sbert():
    """(model, job_embeddings) or None when semantic matching isn't available."""
    if not config.USE_SBERT:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    try:
        model = SentenceTransformer(config.SBERT_MODEL)
        jobs, _ = load_jobs()
        embeddings = model.encode(
            [job.text for job in jobs], normalize_embeddings=True,
            show_progress_bar=False, batch_size=64,
        )
        return model, embeddings
    except Exception:
        return None


def engine_status() -> dict:
    semantic = _sbert() is not None
    return {
        "engine": "Sentence-BERT" if semantic else "TF-IDF",
        "semantic_enabled": semantic,
        "semantic_model": config.SBERT_MODEL if semantic else None,
        "note": (
            "Semantic embeddings are ranking the jobs."
            if semantic else
            "TF-IDF baseline is ranking the jobs. Install sentence-transformers "
            "and set CAREERPATH_USE_SBERT=1 for semantic matching."
        ),
    }


def _text_similarities(cv_text: str) -> tuple[list[float], str]:
    semantic = _sbert()
    if semantic is not None:
        model, embeddings = semantic
        query = model.encode([cv_text], normalize_embeddings=True)[0]
        return [float(max(0.0, score)) for score in embeddings @ query], "Sentence-BERT"
    return _tfidf_index().similarities(cv_text), "TF-IDF"


def skill_gap(cv_skills: list[str], job_skills: list[str]) -> dict:
    cv_lookup = {skill.lower(): skill for skill in cv_skills}
    matched, missing = [], []
    for skill in job_skills:
        (matched if skill.lower() in cv_lookup else missing).append(skill)
    coverage = len(matched) / len(job_skills) if job_skills else 0.0
    return {"matched": matched, "missing": missing, "coverage": round(coverage, 4)}


def _reasons(job: Job, gap: dict, text_score: float, domain: str) -> list[str]:
    reasons = []
    if gap["matched"]:
        shown = ", ".join(gap["matched"][:4])
        extra = f" and {len(gap['matched']) - 4} more" if len(gap["matched"]) > 4 else ""
        reasons.append(f"Your CV already shows {shown}{extra}.")
    if text_score >= 0.55:
        reasons.append("The wording of your experience sits very close to this posting.")
    elif text_score >= 0.32:
        reasons.append("Your experience and projects overlap with much of this posting.")
    if domain and job.domain and domain.lower() in job.domain.lower():
        reasons.append(f"It sits in your predicted domain, {job.domain}.")
    if gap["missing"]:
        reasons.append(
            f"The clearest gap is {gap['missing'][0]}"
            + (f", followed by {', '.join(gap['missing'][1:3])}." if len(gap["missing"]) > 1 else ".")
        )
    elif job.skills:
        reasons.append("You cover every skill this posting lists.")
    return reasons


def rank_jobs(cv_text: str, cv_skills: list[str], domain: str = "", limit: int = 8) -> dict:
    jobs, _ = load_jobs()
    similarities, engine = _text_similarities(cv_text)

    # Raw cosine values live on very different scales for TF-IDF and
    # embeddings, so we stretch TF-IDF before blending. The raw number still
    # travels with the result for anyone who wants to check it.
    scale = 2.4 if engine == "TF-IDF" else 1.25

    # المجال جزء من الدرجة مش مجرد بونص: من غيره كلمات عامة زي team و
    # projects بتقرّب وظايف من مجالات ملهاش علاقة بالـ CV.
    cv_vector = role_vector(cv_skills)
    scored = []
    for job, raw in zip(jobs, similarities):
        gap = skill_gap(cv_skills, job.skills)
        text_score = min(1.0, raw * scale)
        alignment = role_alignment(cv_vector, job.skills, job.title)
        domain_bonus = 0.03 if domain and job.domain and domain.lower() in job.domain.lower() else 0.0
        base = 0.45 * text_score + 0.35 * gap["coverage"] + 0.20 * alignment
        # المجال بوابة مش بونص: وظيفة من مجال تاني ما ينفعش توصل 42% لمجرد
        # إن فيها كلمات عامة. لو الداتا مفيهاش مجال الـ CV، النتايج لازم
        # تبان واطية بصراحة بدل ما تدّعي إنها لقت حاجة.
        score = min(1.0, base * (0.40 + 0.60 * alignment) + domain_bonus)
        scored.append((score, job, gap, text_score, raw, alignment))

    scored.sort(key=lambda item: -item[0])
    # الداتا مفيهاش شركة أو مكان، فخمس وظايف بنفس العنوان شكلهم نسخ مكررة
    # حتى لو إعلانات مختلفة. عنوان واحد لكل نتيجة، والأعلى درجة يكسب.
    picked, seen_titles = [], set()
    for item in scored:
        key = re.sub(r"[^a-z0-9]", "", item[1].title.lower())
        if key in seen_titles:
            continue
        seen_titles.add(key)
        picked.append(item)
        if len(picked) >= limit:
            break
    results = []
    for score, job, gap, text_score, raw, alignment in picked:
        entry = job.public()
        entry.update({
            "score": round(score * 100),
            "text_similarity": round(text_score * 100),
            "raw_cosine": round(float(raw), 4),
            "skill_coverage": round(gap["coverage"] * 100),
            "role_alignment": round(alignment * 100),
            "matched_skills": gap["matched"],
            "missing_skills": gap["missing"],
            "reasons": _reasons(job, gap, text_score, domain),
        })
        results.append(entry)

    return {"engine": engine, "considered": len(jobs), "matches": results}


# ---------------------------------------------------------------------------
# Learning recommendations
# ---------------------------------------------------------------------------

LEARNING_PATHS: dict[str, dict] = {
    "SQL": {"focus": "Joins, aggregations, CTEs and window functions", "project": "Answer ten business questions from a public sales database", "resource": "Mode SQL Tutorial or PostgreSQL documentation"},
    "Python": {"focus": "Functions, classes, virtual environments and clean project layout", "project": "A small CLI tool with tests", "resource": "The official Python tutorial"},
    "Pandas": {"focus": "Groupby, merges, pivot tables and tidy data", "project": "Clean a messy public dataset and publish the notebook", "resource": "Pandas user guide, '10 minutes to pandas' first"},
    "Power BI": {"focus": "Data modelling, DAX measures and dashboard design", "project": "Rebuild a sales dashboard with drill-through pages", "resource": "Microsoft Learn, Power BI learning path"},
    "Tableau": {"focus": "Calculated fields, parameters and story points", "project": "An interactive dashboard on Tableau Public", "resource": "Tableau's free training videos"},
    "Statistics": {"focus": "Distributions, confidence intervals, hypothesis tests and regression assumptions", "project": "Analyse an A/B test and write up the decision", "resource": "StatQuest, then 'Practical Statistics for Data Scientists'"},
    "Machine Learning": {"focus": "Train/test discipline, leakage, and choosing metrics that match the problem", "project": "An end-to-end classifier with a proper evaluation report", "resource": "Scikit-learn user guide and Andrew Ng's specialization"},
    "Scikit-learn": {"focus": "Pipelines, ColumnTransformer and cross-validation", "project": "Refactor a notebook model into a single pipeline", "resource": "Scikit-learn examples gallery"},
    "Deep Learning": {"focus": "Backpropagation intuition, regularisation and training loops", "project": "Train a small network without a high-level trainer", "resource": "fast.ai practical deep learning"},
    "PyTorch": {"focus": "Datasets, DataLoaders, training loops and checkpointing", "project": "Fine-tune a pretrained model on your own data", "resource": "Official PyTorch tutorials"},
    "NLP": {"focus": "Tokenisation, embeddings, TF-IDF baselines and evaluation", "project": "Compare TF-IDF against a transformer on one text task", "resource": "Hugging Face NLP course"},
    "BERT": {"focus": "Fine-tuning, class imbalance and reading a confusion matrix", "project": "Fine-tune bert-base-uncased for document classification", "resource": "Hugging Face course, chapter 3"},
    "Transformers": {"focus": "Attention, pretraining objectives and transfer learning", "project": "Semantic search over a few thousand documents", "resource": "Hugging Face course and 'The Illustrated Transformer'"},
    "Hugging Face": {"focus": "Pipelines, tokenizers, Trainer and the model hub", "project": "Publish a fine-tuned model with a proper model card", "resource": "Hugging Face documentation"},
    "Docker": {"focus": "Images, layers, volumes, Compose and small production images", "project": "Containerise this very project with its API and database", "resource": "Docker's official get-started guide"},
    "Kubernetes": {"focus": "Pods, deployments, services, config and rolling updates", "project": "Deploy a two-service app on kind or minikube", "resource": "Kubernetes basics tutorials"},
    "FastAPI": {"focus": "Routing, Pydantic models, dependencies and background tasks", "project": "A documented REST API with authentication", "resource": "FastAPI tutorial, it's genuinely excellent"},
    "Django": {"focus": "Models, the ORM, class-based views and Django REST Framework", "project": "A booking system with users, permissions and an admin", "resource": "Official Django tutorial, then DRF quickstart"},
    "REST APIs": {"focus": "Resources, status codes, pagination, versioning and error shapes", "project": "Design and document an API before writing the code", "resource": "Microsoft's REST API guidelines"},
    "PostgreSQL": {"focus": "Indexes, EXPLAIN ANALYZE, transactions and migrations", "project": "Speed up a slow query and document why it was slow", "resource": "PostgreSQL documentation and 'Use The Index, Luke'"},
    "Git": {"focus": "Branching, rebasing, resolving conflicts and readable commits", "project": "Run a team project through pull requests only", "resource": "Pro Git, chapters 1-3"},
    "AWS": {"focus": "S3, EC2, IAM done properly, and one managed database", "project": "Deploy an app with a real domain and HTTPS", "resource": "AWS Skill Builder free tier labs"},
    "CI/CD": {"focus": "Automated tests on every push, build artifacts and safe deploys", "project": "GitHub Actions that test and deploy this project", "resource": "GitHub Actions documentation"},
    "ETL": {"focus": "Idempotent loads, schema drift and data quality checks", "project": "A daily pipeline that fails loudly when data looks wrong", "resource": "Airflow tutorial plus a dbt starter project"},
    "Apache Spark": {"focus": "DataFrames, partitioning, shuffles and why jobs get slow", "project": "Process a dataset too large for Pandas", "resource": "Spark documentation, PySpark quickstart"},
    "Airflow": {"focus": "DAGs, operators, retries and backfills", "project": "Schedule a three-step pipeline with alerts", "resource": "Astronomer's Airflow guides"},
    "React": {"focus": "Components, hooks, state that lives in the right place, and data fetching", "project": "A dashboard that talks to a real API", "resource": "react.dev, the new docs are the best resource"},
    "TypeScript": {"focus": "Types for API data, generics you'll actually use, strict mode", "project": "Convert a JavaScript project and fix what the compiler finds", "resource": "TypeScript handbook"},
    "Node.js": {"focus": "The event loop, streams, and structuring an Express service", "project": "A REST API with validation, auth and tests", "resource": "Node.js guides"},
    "MongoDB": {"focus": "Document modelling, aggregation pipelines and indexes", "project": "Model the same app in Mongo and Postgres, compare honestly", "resource": "MongoDB University free courses"},
    "Redis": {"focus": "Caching strategies, TTLs, queues and rate limiting", "project": "Add caching to a slow endpoint and measure it", "resource": "Redis documentation and university courses"},
    "Unit Testing": {"focus": "Fixtures, mocking boundaries and tests that survive refactors", "project": "Bring one real module to meaningful coverage", "resource": "pytest documentation"},
    "System Design": {"focus": "Load balancing, caching, queues and trade-offs you can defend", "project": "Write a design doc for a system you already built", "resource": "The System Design Primer"},
    "Data Visualization": {"focus": "Choosing the chart, honest axes and designing for a decision", "project": "Redo a cluttered dashboard and explain every removal", "resource": "'Storytelling with Data'"},
    "Excel": {"focus": "Pivot tables, XLOOKUP, Power Query and clean models", "project": "A monthly report that refreshes itself", "resource": "Microsoft's Excel training"},
    "Linux": {"focus": "The shell, permissions, systemd, logs and SSH", "project": "Run a small server for a month and keep it updated", "resource": "'The Linux Command Line', free online"},
    "MLOps": {"focus": "Versioning data and models, monitoring drift, reproducible training", "project": "A training pipeline that logs every run", "resource": "Made With ML"},
    "Authentication": {"focus": "Sessions versus JWTs, OAuth flows and password storage", "project": "Add login to an app without rolling your own crypto", "resource": "OWASP authentication cheat sheet"},
    "A/B Testing": {"focus": "Power, sample size, peeking and picking a primary metric", "project": "Simulate experiments until the failure modes feel obvious", "resource": "'Trustworthy Online Controlled Experiments'"},
    "Computer Vision": {"focus": "Augmentation, transfer learning and dataset quality", "project": "A classifier trained on photos you took yourself", "resource": "fast.ai and PyTorch vision tutorials"},
    "Feature Engineering": {"focus": "Encoding, leakage-safe transforms and domain features", "project": "Beat your own baseline using features alone", "resource": "Kaggle's feature engineering course"},
    "Model Evaluation": {"focus": "Precision/recall trade-offs, calibration and error analysis", "project": "Write the evaluation section before training anything", "resource": "Scikit-learn model evaluation guide"},
}

_GENERIC = {
    "focus": "The core concepts, then the parts employers actually test",
    "project": "One small, finished project you can explain end to end",
    "resource": "The official documentation, worked through with your own data",
}


def learning_recommendations(matches: list[dict], limit: int = 6) -> list[dict]:
    """Rank missing skills by how often they block the best-matching jobs."""
    # اقتراحات من وظايف مجال تاني بتبقى عبثية (مونتير يتقاله اتعلم Ticketing)
    matches = [m for m in matches if m.get("role_alignment", 100) >= 30]
    weight: Counter = Counter()
    appears_in: dict[str, list[str]] = {}
    for position, job in enumerate(matches):
        # A gap in your best match matters more than one in your eighth.
        importance = 1.0 / (1 + position * 0.35)
        from .review import GENERIC_SKILLS
        for skill in job.get("missing_skills", []):
            if skill.lower() in GENERIC_SKILLS:
                continue  # "اتعلم Communication" مش اقتراح مفيد
            weight[skill] += importance
            appears_in.setdefault(skill, []).append(job["title"])

    recommendations = []
    for skill, _ in weight.most_common(limit):
        path = LEARNING_PATHS.get(skill, _GENERIC)
        recommendations.append({
            "skill": skill,
            "blocked_jobs": len(appears_in[skill]),
            "example_jobs": appears_in[skill][:3],
            **path,
        })
    return recommendations
