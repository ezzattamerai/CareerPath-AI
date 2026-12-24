"""Domain classification (member 3's BERT model, plus the missing wrapper).

Member 3 delivered the trained model, the label map and both evaluation
reports, but no inference code, and the weights file itself was too large to
send through chat. So this module:

* loads ``models/domain_classifier/`` with Transformers the moment
  ``model.safetensors`` appears in it, and
* until then, falls back to a transparent keyword scorer over the same 24
  labels, clearly labelled as a fallback everywhere it surfaces. The site
  never dresses the fallback up as the trained model.

``classify_domain(text)`` is the signature the proposal promised.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache

from . import config

FALLBACK_LABELS = [
    "ACCOUNTANT", "ADVOCATE", "AGRICULTURE", "APPAREL", "ARTS", "AUTOMOBILE",
    "AVIATION", "BANKING", "BPO", "BUSINESS-DEVELOPMENT", "CHEF",
    "CONSTRUCTION", "CONSULTANT", "DESIGNER", "DIGITAL-MEDIA", "ENGINEERING",
    "FINANCE", "FITNESS", "HEALTHCARE", "HR", "INFORMATION-TECHNOLOGY",
    "PUBLIC-RELATIONS", "SALES", "TEACHER",
]

DISPLAY_NAMES = {
    "INFORMATION-TECHNOLOGY": "Information Technology",
    "BUSINESS-DEVELOPMENT": "Business Development",
    "DIGITAL-MEDIA": "Digital Media",
    "PUBLIC-RELATIONS": "Public Relations",
    "HR": "Human Resources",
    "BPO": "Business Process Outsourcing",
}

# Keyword evidence per label, only for the no-weights fallback.
KEYWORDS: dict[str, list[str]] = {
    "INFORMATION-TECHNOLOGY": ["python", "software", "programming", "sql", "database", "machine learning", "data", "developer", "computer science", "api", "cloud", "network", "javascript", "java", "algorithm", "dashboard", "pandas"],
    "ENGINEERING": ["mechanical", "electrical", "civil", "autocad", "solidworks", "manufacturing", "maintenance", "hvac", "circuit", "structural"],
    "FINANCE": ["financial", "investment", "portfolio", "equity", "risk", "valuation", "trading", "budget", "forecast"],
    "ACCOUNTANT": ["accounting", "ledger", "audit", "tax", "payable", "receivable", "balance sheet", "bookkeeping", "ifrs"],
    "BANKING": ["bank", "loan", "credit", "branch", "teller", "mortgage", "deposits"],
    "HR": ["recruitment", "hiring", "payroll", "onboarding", "talent", "employee relations", "hr", "interviewing"],
    "SALES": ["sales", "quota", "crm", "leads", "negotiation", "revenue", "clients", "territory"],
    "BUSINESS-DEVELOPMENT": ["business development", "partnerships", "market research", "strategy", "growth", "proposals"],
    "CONSULTANT": ["consulting", "consultant", "advisory", "stakeholders", "transformation", "engagement"],
    "DESIGNER": ["design", "figma", "photoshop", "illustrator", "typography", "branding", "ux", "ui"],
    "DIGITAL-MEDIA": ["social media", "content", "seo", "campaigns", "marketing", "copywriting", "video editing"],
    "PUBLIC-RELATIONS": ["public relations", "press", "media relations", "communications", "events"],
    "TEACHER": ["teaching", "students", "curriculum", "classroom", "lesson", "school", "education"],
    "HEALTHCARE": ["patient", "clinical", "nursing", "hospital", "medical", "pharmacy", "diagnosis"],
    "FITNESS": ["fitness", "trainer", "nutrition", "gym", "coaching", "exercise"],
    "CHEF": ["kitchen", "chef", "menu", "culinary", "cooking", "restaurant", "food safety"],
    "CONSTRUCTION": ["construction", "site", "contractor", "concrete", "surveying", "safety", "blueprint"],
    "AVIATION": ["aviation", "aircraft", "pilot", "airport", "flight", "cabin crew"],
    "AUTOMOBILE": ["automotive", "vehicle", "engine", "diagnostics", "workshop", "mechanic"],
    "AGRICULTURE": ["agriculture", "crop", "irrigation", "farm", "livestock", "soil"],
    "APPAREL": ["fashion", "garment", "textile", "merchandising", "apparel", "pattern"],
    "ARTS": ["art", "exhibition", "painting", "photography", "theatre", "music", "gallery"],
    "ADVOCATE": ["legal", "law", "court", "litigation", "contracts", "advocate", "counsel"],
    "BPO": ["call center", "call centre", "customer support", "inbound", "outbound", "tickets"],
}


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.replace("-", " ").title())


@lru_cache(maxsize=1)
def labels() -> list[str]:
    path = config.MODEL_DIR / "label_map.json"
    if path.is_file():
        try:
            mapping = json.loads(path.read_text(encoding="utf-8"))
            return [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
        except Exception:
            pass
    return list(FALLBACK_LABELS)


def model_status() -> dict:
    weights = config.MODEL_WEIGHTS.is_file()
    transformers_ready = True
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        transformers_ready = False

    if weights and transformers_ready:
        state, message = "ready", "The trained BERT classifier is loaded and in use."
    elif weights:
        state = "needs_dependencies"
        message = ("model.safetensors is in place, but torch and transformers aren't "
                   "installed yet. Run: pip install -r requirements-ml.txt")
    else:
        state = "fallback"
        message = ("model.safetensors hasn't been added yet, so domain prediction is using "
                   "a keyword fallback. Drop the file into models/domain_classifier/ and restart.")
    return {
        "state": state,
        "message": message,
        "weights_present": weights,
        "dependencies_ready": transformers_ready,
        "labels": len(labels()),
        "model_dir": str(config.MODEL_DIR),
        "architecture": "bert-base-uncased, BertForSequenceClassification",
    }


_BERT: dict = {}


def _bert():
    """الموديل المحمّل، أو None مع سبب مكتوب في _BERT['error'].

    مهم: الفشل مش بيتحفظ في كاش دائم. النسخة الأولى كانت بتستخدم
    lru_cache، فلو السيرفر اشتغل قبل ما تحط الأوزان، كان هيفضل فاكر
    إنها مش موجودة لحد ما تعيد التشغيل، ومن غير ما يقول ليه.
    """
    if "model" in _BERT:
        return _BERT["model"]
    if not config.MODEL_WEIGHTS.is_file() and not (config.MODEL_DIR / "pytorch_model.bin").is_file():
        _BERT["error"] = f"الملف مش موجود في {config.MODEL_WEIGHTS}"
        return None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        _BERT["error"] = f"مكتبة ناقصة: {exc.name or exc}. شغّل pip install -r requirements-ml.txt جوّه البيئة المفعّلة"
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_DIR)
        model.eval()
    except Exception as exc:
        _BERT["error"] = f"{type(exc).__name__}: {exc}"
        return None
    _BERT["model"] = (tokenizer, model, torch)
    _BERT.pop("error", None)
    return _BERT["model"]


def bert_error() -> str:
    return _BERT.get("error", "")


def _classify_bert(text: str, top_k: int) -> list[dict] | None:
    loaded = _bert()
    if loaded is None:
        return None
    tokenizer, model, torch = loaded
    # نفس طريقة التدريب بالظبط: نص واحد مقصوص عند 512 token. جرّبنا تقسيم
    # الـ CV نوافذ ومتوسط النتايج، فالثقة وطيت، لأن النوافذ الأخيرة
    # (تعليم وشهادات ولغات) بتخفف إشارة المهارات والخبرة، ولأن الموديل
    # ما اتدربش على نوافذ أصلًا.
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512, padding=True
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    values, indices = torch.topk(probabilities, k=min(top_k, probabilities.shape[0]))
    id2label = model.config.id2label
    return [
        {
            "label": id2label[int(index)],
            "name": display_name(id2label[int(index)]),
            "confidence": round(float(value) * 100, 1),
        }
        for value, index in zip(values, indices)
    ]


def _classify_keywords(text: str, top_k: int) -> list[dict]:
    lowered = text.lower()
    scores = {}
    for label in labels():
        score = 0.0
        for keyword in KEYWORDS.get(label, []):
            hits = len(re.findall(rf"(?<!\w){re.escape(keyword)}(?!\w)", lowered))
            if hits:
                # Repeated mentions count, but with diminishing returns.
                score += 1.0 + math.log(hits)
        scores[label] = score

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    total = sum(score for _, score in ranked[:top_k]) or 1.0
    if ranked[0][1] == 0:
        return [{"label": "INFORMATION-TECHNOLOGY",
                 "name": display_name("INFORMATION-TECHNOLOGY"), "confidence": 0.0}]
    return [
        {"label": label, "name": display_name(label),
         "confidence": round(score / total * 100, 1)}
        for label, score in ranked[:top_k] if score > 0
    ]


def classify_domain(text: str, top_k: int = 5) -> dict:
    predictions = _classify_bert(text, top_k)
    engine = "BERT (trained)"
    if predictions is None:
        predictions = _classify_keywords(text, top_k)
        engine = "Keyword fallback"
    best = predictions[0] if predictions else {"label": "", "name": "Unknown", "confidence": 0.0}
    return {
        "domain": best["name"],
        "label": best["label"],
        "confidence": best["confidence"],
        "engine": engine,
        "is_trained_model": engine.startswith("BERT"),
        "predictions": predictions,
        "model_error": "" if engine.startswith("BERT") else bert_error(),
    }
