"""Evaluation numbers, transcribed from member 3's reports.

The originals live in ``docs/reports/bert_report.txt`` and
``docs/reports/baseline_report.txt``. Nothing here is rounded up or invented:
249 test resumes, 24 classes, and the weak classes stay visible because the
proposal explicitly says not to claim accuracy you can't document.
"""

# label, support, BERT F1, baseline F1
PER_CLASS = [
    ("ACCOUNTANT", 12, 1.00, 0.73),
    ("ADVOCATE", 12, 0.87, 0.43),
    ("AGRICULTURE", 6, 1.00, 0.44),
    ("APPAREL", 9, 0.59, 0.20),
    ("ARTS", 11, 0.64, 0.00),
    ("AUTOMOBILE", 3, 0.67, 0.75),
    ("AVIATION", 12, 1.00, 0.82),
    ("BANKING", 12, 0.86, 0.86),
    ("BPO", 2, 0.50, 0.00),
    ("BUSINESS-DEVELOPMENT", 12, 0.89, 0.61),
    ("CHEF", 12, 0.83, 0.73),
    ("CONSTRUCTION", 11, 1.00, 0.72),
    ("CONSULTANT", 12, 0.96, 0.29),
    ("DESIGNER", 10, 0.95, 0.63),
    ("DIGITAL-MEDIA", 9, 0.84, 0.59),
    ("ENGINEERING", 12, 0.96, 0.73),
    ("FINANCE", 12, 0.96, 0.67),
    ("FITNESS", 12, 0.76, 0.86),
    ("HEALTHCARE", 12, 0.70, 0.48),
    ("HR", 11, 1.00, 0.80),
    ("INFORMATION-TECHNOLOGY", 12, 0.96, 0.75),
    ("PUBLIC-RELATIONS", 11, 0.87, 0.67),
    ("SALES", 12, 0.96, 0.46),
    ("TEACHER", 10, 0.95, 0.71),
]

METRICS = {
    "test_samples": 249,
    "classes": 24,
    "models": [
        {
            "name": "BERT",
            "detail": "bert-base-uncased, fine-tuned",
            "accuracy": 88.35,
            "macro_precision": 86.75,
            "macro_recall": 86.45,
            "macro_f1": 86.28,
            "weighted_f1": 88.30,
        },
        {
            "name": "TF-IDF + Logistic Regression",
            "detail": "The baseline the proposal asked for",
            "accuracy": 63.45,
            "macro_precision": 63.86,
            "macro_recall": 61.37,
            "macro_f1": 58.02,
            "weighted_f1": 60.42,
        },
    ],
    "per_class": [
        {"label": label, "support": support, "bert_f1": bert, "baseline_f1": base}
        for label, support, bert, base in PER_CLASS
    ],
    "reading": [
        "Fine-tuning BERT bought almost 25 points of accuracy over the TF-IDF baseline, "
        "and the gain is widest exactly where wording varies most: Arts goes from 0.00 to "
        "0.64 F1, Consultant from 0.29 to 0.96.",
        "The remaining errors concentrate in the smallest classes. BPO has two test resumes "
        "and Automobile three, so their F1 scores move in huge steps and shouldn't be read "
        "as precise measurements.",
        "Apparel and Arts confuse each other, which makes sense: both talk about design, "
        "collections and creative work. More labelled examples would help more than a "
        "bigger model would.",
    ],
}
