"""بيجاوب على سؤال واحد: الموديل ده متدرب فعلًا، ولا رأس التصنيف ناقصة؟

لو الأوزان اللي وصلت هي BERT الأساسي من غير طبقة التصنيف، المكتبة
بتحمّلها عادي وبتعمل طبقة تصنيف عشوائية في صمت، والنتيجة تنبؤات
بثقة واطية وبلا معنى. السكربت بيفحص المفاتيح الناقصة الأول، وبعدين
بيجرب نصوص واضحة من مجالات مختلفة.
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

from app import config

model, info = AutoModelForSequenceClassification.from_pretrained(
    config.MODEL_DIR, output_loading_info=True
)
missing, unexpected = info.get("missing_keys", []), info.get("unexpected_keys", [])
print(f"مفاتيح ناقصة: {missing or 'مفيش'}")
print(f"مفاتيح زيادة: {unexpected or 'مفيش'}")
if any("classifier" in k for k in missing):
    print("\n*** رأس التصنيف ناقصة. الأوزان دي مش الموديل المتدرب،")
    print("*** والمكتبة عملت طبقة تصنيف عشوائية. اطلب فولدر save_pretrained من صاحبك.\n")

tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
model.eval()

TEXTS = {
    "IT بصياغة CV قديمة": (
        "Software Engineer with 5 years of experience in Java, J2EE, Spring, "
        "Hibernate, Oracle database and web application development. Designed "
        "and developed enterprise applications, wrote SQL queries, performed "
        "unit testing and debugging, worked with Linux servers and Apache Tomcat."
    ),
    "Machine Learning حديث": (
        "Machine Learning Engineer. Python, PyTorch, TensorFlow, NLP, BERT, "
        "Transformers, Computer Vision, Hugging Face, MLOps, Docker, FastAPI, "
        "scikit-learn, deep learning models, model deployment and data pipelines."
    ),
    "شيف": (
        "Executive Chef with ten years in hotel kitchens. Menu planning, food "
        "costing, kitchen staff supervision, continental and Indian cuisine, "
        "food safety and hygiene standards, banquet operations."
    ),
    "HR": (
        "Human Resources Manager responsible for recruitment, payroll, employee "
        "relations, onboarding, performance appraisal, training and development, "
        "statutory compliance and grievance handling."
    ),
    "زراعة": (
        "Agriculture Officer experienced in crop management, irrigation systems, "
        "soil testing, fertilizer recommendation, livestock and farm operations, "
        "seed production and farmer training programmes."
    ),
}

for name, text in TEXTS.items():
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    values, indices = torch.topk(probs, k=3)
    guesses = ", ".join(
        f"{model.config.id2label[int(i)]} {float(v)*100:.1f}%"
        for v, i in zip(values, indices)
    )
    print(f"{name}: {guesses}")
