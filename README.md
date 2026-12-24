# CareerPath AI

تطبيق Streamlit كامل لتحليل السيرة الذاتية ومطابقة الوظايف: بيرفع المستخدم الـ CV، والموقع
يستخرج النص والأقسام، يصنّف المجال بموديل BERT متدرب، يرتب الوظايف حسب التوافق،
ويعرض المهارات المتطابقة والناقصة مع خطة تعلم مرتبة.

الموقع بيشتغل فورًا من غير الداتا سيت ومن غير أوزان الموديل، لأنه بيستخدم وظايف
تجريبية وتصنيف احتياطي بالكلمات المفتاحية، وبيقول ده صراحة في الواجهة. أول ما
تحط الملفات الكبيرة في مكانها، نفس الموقع بيشتغل على الشغل الحقيقي من غير ما
تعدّل سطر كود.

---

## 1) التشغيل

### ويندوز

دوس مرتين على `run.bat`. أول مرة هيعمل بيئة افتراضية ويثبّت Streamlit ومكتبات
قراءة الملفات، وبعدين Streamlit هيفتح المتصفح لوحده على:

```
http://localhost:8501
```

### لينكس أو ماك

```bash
./run.sh
```

### يدوي، لو حابب تشوف اللي بيحصل

```bash
python -m venv .venv
.venv\Scripts\activate        # ويندوز
pip install -r requirements.txt
streamlit run streamlit_app.py
```

جرّب الأول زرار **Try the sample CV** في الصفحة، ده نفس المثال اللي جه مع تاسك
استخراج النص، وهتشوف التقرير كامل في ثواني.

---

## 2) تحط الداتا سيت فين

انسخ فولدر الداتا زي ما هو، بنفس الأسماء، جوّه المشروع:

```
CareerPath-AI/
└── data/
    ├── processed/
    │   ├── careerpath_master.csv
    │   ├── jobs_real_train.csv
    │   ├── jobs_real_val.csv
    │   ├── jobs_real_test.csv
    │   ├── jobs_synthetic_train.csv
    │   ├── synthetic_jobs_structured.csv
    │   ├── esco_skills.csv
    │   ├── esco_occupations.csv
    │   ├── matches_pairs.csv
    │   └── ... باقي الملفات زي ما هي
    └── raw/
        ├── esco/
        ├── kaggle_resume/
        └── ...
```

وبعدين دوس زرار **Reload data and model** في السايدبار. مش محتاج تعيد التشغيل حتى.

الموقع بيعمل الآتي لوحده:

- بيقرأ ملفات الوظايف بالترتيب ده: `jobs_real_train` ثم `val` ثم `test`، وبعدها
  `synthetic_jobs_structured` وملفات `jobs_synthetic_*` عشان يكمّل العدد. يعني
  الوظايف الحقيقية ليها الأولوية، والسينثيتك بيكمّل بس.
- بيدوّر على الأعمدة بأكتر من اسم ممكن، فمش مهم لو العمود اسمه `job_title` أو
  `Job Title` أو `title`، ونفس الكلام للوصف والمهارات والشركة والمكان. الفواصل
  والترميز كمان بيكتشفهم لوحده.
- بيشيل التكرار، ولو وظيفة مفيهاش عمود مهارات بيستخرج مهاراتها من نصها.
- بيضمّ مهارات ESCO من `esco_skills.csv` لقاموس المهارات، فالقاموس بيكبر من 120
  مهارة لآلاف.
- بيقف عند 6000 وظيفة في الذاكرة عشان المطابقة تفضل سريعة على لابتوب. لو عايز
  أكتر، غيّر `CAREERPATH_MAX_JOBS`.

اتأكد إنها اتقرت من تبويب **Data & setup**، أو من السايدبار على طول. هتلاقي
عدد الوظايف الحقيقية والسينثيتك والملفات اللي اتستخدمت بالاسم، ورسم لعدد
الوظايف في كل مجال. لو الداتا في مكان تاني خالص، شاور عليها بمتغير بيئة بدل ما تنسخها:

```bash
CAREERPATH_DATA_DIR="D:\careerpath-dataset\data" streamlit run streamlit_app.py
```

لو ملف اتقرى بس طلّع وظايف فاضية أو عناوين غريبة، غالبًا أسماء الأعمدة مختلفة عن
المتوقع. ابعتلي أول سطر من الملف (الـ header بس) وأنا أضيف الأسماء دي.

---

## 3) تحط موديل BERT فين

ملفات الـ config والـ tokenizer والـ label map موجودة أصلًا في المشروع. الناقص
ملف واحد:

```
CareerPath-AI/models/domain_classifier/model.safetensors
```

انسخه هناك، وبعدين ثبّت مكتبات التعلم العميق وأعد التشغيل:

```bash
pip install -r requirements-ml.txt
streamlit run streamlit_app.py
```

من اللحظة دي تصنيف المجال بييجي من الموديل المتدرب فعلًا، والواجهة بتكتب
"BERT (trained)" بدل "Keyword fallback". مفيش إعدادات تانية، لأن الـ wrapper
بيقرأ الـ 24 label من `config.json` نفسه.

---

## 4) المطابقة الدلالية بـ Sentence-BERT (اختياري)

الترتيب الافتراضي TF-IDF مع cosine similarity، وده الـ baseline اللي البروبوزال
طلبه، وبيشتغل من غير أي تحميل. لو عايز الموديل الدلالي:

```bash
pip install -r requirements-ml.txt
CAREERPATH_USE_SBERT=1 streamlit run streamlit_app.py
set CAREERPATH_USE_SBERT=1 && streamlit run streamlit_app.py   # ويندوز
```

أول تشغيل هينزّل `all-MiniLM-L6-v2` وهيعمل embeddings للوظايف، فهياخد وقت شوية.
الواجهة دايمًا بتكتب أنهي محرك رتّب النتايج.

---

## 5) الـ OCR للـ CVs الممسوحة ضوئيًا

كود الشخص التاني كان بيستخدم Tesseract لمّا الصفحة مفيهاش نص، وده لسه موجود.
الفرق الوحيد إن المسار مبقاش مكتوب ثابت في الكود. ثبّت Tesseract مع حزمتي
`ara` و`eng`، وبعدين:

```bash
set TESSERACT_CMD=E:\Tesseract OCR\tesseract.exe
streamlit run streamlit_app.py
```

من غيره الموقع بيشتغل عادي، بس هيقول للمستخدم إن الملف الممسوح محتاج OCR.

---

## 6) المشروع متقسم إزاي

```
streamlit_app.py  الواجهة الرئيسية: التحليل، الوظايف، الموديل، الإعدادات
app/
  analysis.py     رحلة واحدة من الـ CV لحد التقرير، الواجهتين بيندهوا عليها
  main.py         نسخة FastAPI اختيارية من نفس الموقع
  extractor.py    تاسك الشخص التاني: استخراج النص، التنظيف، تقسيم الأقسام
  classifier.py   موديل الشخص التالت، مع الـ inference wrapper اللي كان ناقص
  skills.py       استخراج المهارات وتوحيد المرادفات، ودمج ESCO
  dataset.py      تحميل الوظايف من الداتا سيت، بأي أسماء أعمدة معقولة
  matching.py     TF-IDF وSentence-BERT، الـ Skill Gap، واقتراحات التعلم
  metrics.py      أرقام التقييم من تقارير الشخص التالت، من غير تجميل
  sample_jobs.py  وظايف تجريبية، بتختفي أول ما الداتا توصل
  config.py       المسارات والإعدادات
static/           واجهة نسخة FastAPI الاختيارية، وصورة الـ confusion matrix
.streamlit/       ثيم Streamlit وإعدادات الرفع
models/           مكان موديل التصنيف
data/             مكان الداتا سيت
docs/reports/     تقارير BERT والـ baseline الأصلية
tests/            اختبارات سريعة
samples/          الـ CV التجريبي
```

ملاحظة مهمة عن الشغل اللي لسه موصلش: تاسكات استخراج المهارات والمطابقة والـ
Skill Gap ماكانتش وصلت وقت بناء الموقع، فالملفات دي تنفيذ كامل للخطة اللي في
البروبوزال، بنفس توقيعات الدوال المتفق عليها (`extract_skills(text)`،
`classify_domain(text)`، `rank_jobs(...)`، `skill_gap(...)`). لو حد من الفريق
خلّص نسخته، استبدال الملف كفاية والباقي مش هيحس بحاجة.

---

## 7) نسخة FastAPI الاختيارية

الواجهة اللي هتعرض بيها هي Streamlit، زي ما البروبوزال طلب. نسخة FastAPI لسه
موجودة لو احتجت API في أي وقت، وهي بتنده على نفس دالة التحليل بالظبط، فالنتيجتين
مستحيل يختلفوا:

```bash
pip install -r requirements-api.txt
uvicorn app.main:app --reload     # http://127.0.0.1:8000
```

| الطلب | بيعمل إيه |
|---|---|
| `POST /api/analyze` | رفع PDF أو DOCX، ويرجع التقرير كامل |
| `POST /api/analyze-text` | نفس التقرير من نص ملزوق |
| `GET /api/status` | الداتا والموديل والمحرك، زي ما هم على الديسك فعلًا |
| `GET /api/jobs?q=python` | تصفح وبحث في الوظايف المحمّلة |
| `GET /api/metrics` | أرقام تقييم BERT والـ baseline |
| `GET /docs` | توثيق تفاعلي جاهز من FastAPI |

الملف المرفوع بيتحذف فورًا بعد التحليل، حتى لو التحليل فشل. ده كان وعد في
البروبوزال، والموقع بينفذه.

---

## 8) الاختبارات

```bash
pip install -r requirements-api.txt
python tests/test_app.py
```

بتغطي تقسيم الأقسام، توحيد أسماء المهارات، ترتيب الوظايف وتفسير الدرجات، تحميل
CSV بأسماء أعمدة غريبة، ورفع PDF وDOCX حقيقيين من أول الطلب لحد التقرير.

---

## 9) حدود لازم تتقال في العرض

- درجة المطابقة مؤشر تشابه بين الـ CV والإعلان، مش احتمال قبول. الموقع بيكتب
  ده تحت كل تقرير.
- موديل التصنيف بيتنبأ بـ 24 مجال عام من داتا Kaggle، مش بالخمس وظايف التقنية
  اللي في البروبوزال. الواجهة بتعرض المجال العام وبدايله، والمطابقة هي اللي
  بتقربك من الوظيفة نفسها.
- أضعف كلاسات BERT هي أصغرها: BPO ليها مثالين بس في الاختبار وAutomobile تلاتة،
  فأرقامهم بتتحرك بخطوات كبيرة. ده مكتوب في صفحة الموديل بدل ما يتخبى.
- دقة المطابقة نفسها لسه ما اتقاستش على أزواج مراجعة يدويًا، فمفيش رقم دقة
  للمطابقة في الموقع. اللي معروض بأرقام هو التصنيف بس، لأنه هو اللي ليه test set
  وتقارير.

git config --global user.name "ezzattamerai"
git config --global user.email "ezzattamerai@gmail.com"
git commit -m "CareerPath AI: CV analysis, BERT domain classification, job matching"
git branch -M main
ezzattamerai@gmail.com 


echo "# CareerPath-AI" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/ezzattamerai/CareerPath-AI.git
git push -u origin main