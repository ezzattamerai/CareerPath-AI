"""تحليل إضافي للواجهة: توافق الأدوار، تصنيف المهارات، ومراجعة الـ CV نفسه.

موديل BERT بيصنّف المجال العام (24 مجال)، لكن البروبوزال مستهدف خمس وظايف
تقنية. عشان كده ``role_fit`` بيقارن مهارات الـ CV بملف مهارات كل دور من
الخمسة، والنتيجة بتتعرض باسمها الحقيقي: مقارنة مهارات، مش تنبؤ موديل.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache

ROLE_PROFILES: dict[str, dict[str, int]] = {
    "Data Analyst": {"SQL":3,"Power BI":3,"Data Visualization":3,"Excel":2,"Tableau":2,"Pandas":2,"Statistics":2,"Python":2,"Data Cleaning":2,"Business Intelligence":2,"Exploratory Data Analysis":2,"ETL":1,"NumPy":1},
    "Data Scientist": {"Python":3,"Machine Learning":3,"Statistics":3,"Scikit-learn":3,"Pandas":2,"SQL":2,"Feature Engineering":2,"Model Evaluation":2,"Classification":2,"Regression":2,"XGBoost":2,"A/B Testing":2,"NumPy":1},
    "Machine Learning Engineer": {"Python":3,"PyTorch":3,"Deep Learning":3,"MLOps":3,"TensorFlow":2,"NLP":2,"Transformers":2,"BERT":2,"Computer Vision":2,"Docker":2,"FastAPI":2,"Hugging Face":2,"Machine Learning":2,"Git":1},
    "Cybersecurity Analyst": {"Cybersecurity":3,"SOC":3,"SIEM":3,"Network Security":3,"Penetration Testing":2,"Wireshark":2,"Nmap":2,"Incident Response":2,"Vulnerability Assessment":2,"Firewalls":2,"Linux":2,"Networking":2,"Splunk":2,"Threat Intelligence":2,"Kali Linux":1,"Security+":2,"OWASP":1},
    "Penetration Tester": {"Penetration Testing":4,"Kali Linux":3,"Burp Suite":3,"Metasploit":3,"Nmap":2,"OWASP":2,"Cybersecurity":2,"Python":1,"Linux":2,"Networking":2,"Vulnerability Assessment":2},
    "Backend Developer": {"REST APIs":3,"PostgreSQL":3,"SQL":2,"Docker":2,"Authentication":2,"System Design":2,"Redis":2,"Node.js":2,"Django":2,"FastAPI":2,"Spring Boot":2,"CI/CD":2,"Microservices":2,"MongoDB":1,"Git":1},
    "Frontend Developer": {"JavaScript":3,"React":3,"HTML":3,"CSS":3,"TypeScript":2,"Angular":2,"Vue.js":2,"UI/UX Design":1,"Figma":1,"Git":1,"REST APIs":1},
    "Python Developer": {"Python":4,"Django":2,"Flask":2,"FastAPI":2,"REST APIs":2,"SQL":2,"Git":2,"Unit Testing":2,"OOP":2,"Web Scraping":1,"Linux":1,"Algorithms":1},
    "Mobile Developer": {"Flutter":3,"Android Development":3,"iOS Development":3,"Kotlin":2,"Swift":2,"Java":1,"REST APIs":1,"Git":1,"UI/UX Design":1},
    "DevOps / Cloud Engineer": {"Docker":3,"Kubernetes":3,"AWS":3,"CI/CD":3,"Linux":3,"Azure":2,"Google Cloud":2,"Bash":2,"Networking":2,"Python":1,"Git":1},
    "QA / Software Tester": {"Software Testing":4,"Selenium":3,"Unit Testing":2,"Jira":2,"SQL":1,"Python":1,"REST APIs":1,"Agile":1},
    "UI/UX Designer": {"UI/UX Design":4,"Figma":4,"Prototyping":3,"Graphic Design":1,"Photoshop":1,"Illustrator":1,"HTML":1,"CSS":1},
    "Graphic Designer": {"Graphic Design":4,"Photoshop":3,"Illustrator":3,"InDesign":2,"Canva":1,"Typography":2,"Photography":1,"Figma":1},
    "Video Editor": {"Video Editing":4,"Adobe Premiere Pro":4,"After Effects":3,"DaVinci Resolve":3,"Motion Graphics":2,"Color Grading":2,"CapCut":1,"Final Cut Pro":2,"Sound Design":1,"Animation":1,"Videography":1},
    "Digital Marketer": {"Marketing":3,"Social Media":3,"SEO":3,"Paid Ads":3,"Content Writing":2,"Google Analytics":2,"Email Marketing":2,"Canva":1,"CRM":1},
    "HR Specialist": {"Recruitment":4,"Payroll":3,"Communication":2,"Excel":1,"Teamwork":1,"Project Management":1},
    "Sales Representative": {"Sales":4,"Negotiation":3,"CRM":3,"Communication":2,"Customer Service":2,"Marketing":1},
    "Accountant / Finance": {"Accounting":4,"Financial Analysis":3,"Excel":3,"SQL Server":1,"Statistics":1,"Data Entry":1},
    "Project Manager": {"Project Management":4,"Agile":3,"Jira":2,"Communication":2,"Teamwork":1,"Problem Solving":1},
    "IT Support": {"IT Support":4,"Active Directory":3,"Networking":2,"Linux":1,"Customer Service":2,"Firewalls":1},
}

# كلمات في عنوان الوظيفة بتقول المجال على طول، ووزنها كبير في المطابقة.
ROLE_TITLE_KEYWORDS: dict[str, list[str]] = {
    "Data Analyst": ["data analyst", "business intelligence", "bi analyst", "reporting analyst"],
    "Data Scientist": ["data scientist", "data science"],
    "Machine Learning Engineer": ["machine learning", "ml engineer", "ai engineer", "nlp engineer", "computer vision", "deep learning", "artificial intelligence"],
    "Cybersecurity Analyst": ["cybersecurity", "cyber security", "soc analyst", "security analyst", "information security", "security engineer", "network security"],
    "Penetration Tester": ["penetration tester", "pentester", "ethical hacker", "red team"],
    "Backend Developer": ["backend", "back-end", "back end", "server-side", "api developer"],
    "Frontend Developer": ["frontend", "front-end", "front end", "react developer", "web developer", "ui developer"],
    "Python Developer": ["python developer", "python engineer", "django developer"],
    "Mobile Developer": ["mobile developer", "flutter", "android developer", "ios developer"],
    "DevOps / Cloud Engineer": ["devops", "cloud engineer", "site reliability", "sre", "infrastructure engineer", "system administrator"],
    "QA / Software Tester": ["qa", "quality assurance", "software tester", "test engineer"],
    "UI/UX Designer": ["ui/ux", "ux designer", "ui designer", "product designer"],
    "Graphic Designer": ["graphic designer", "visual designer", "brand designer"],
    "Video Editor": ["video editor", "video editing", "motion graphics", "montage", "videographer", "multimedia"],
    "Digital Marketer": ["digital marketing", "social media", "seo", "media buyer", "content writer", "copywriter", "marketing specialist"],
    "HR Specialist": ["human resources", "hr ", "recruiter", "talent acquisition", "personnel"],
    "Sales Representative": ["sales", "business development", "account manager", "telesales"],
    "Accountant / Finance": ["accountant", "accounting", "finance", "financial", "auditor", "bookkeeper"],
    "Project Manager": ["project manager", "product manager", "scrum master", "program manager"],
    "IT Support": ["it support", "help desk", "helpdesk", "technical support", "it specialist"],
}


SKILL_CATEGORIES: dict[str, list[str]] = {
    "Programming": ["Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C",
                    "R", "Go", "PHP", "Ruby", "Swift", "Kotlin", "Scala", "MATLAB",
                    "HTML", "CSS", "Bash"],
    "Databases": ["SQL", "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis",
                  "SQL Server", "Oracle", "Database Design", "NoSQL", "Elasticsearch"],
    "Analytics": ["Excel", "Power BI", "Tableau", "Statistics", "Data Visualization",
                  "Data Cleaning", "A/B Testing", "ETL", "Exploratory Data Analysis",
                  "Matplotlib", "Seaborn", "Plotly", "Business Intelligence"],
    "Data Science": ["Pandas", "NumPy", "Scikit-learn", "Classification", "Regression",
                     "Clustering", "Feature Engineering", "Model Evaluation", "XGBoost",
                     "Time Series", "Apache Spark", "Airflow", "Hadoop", "dbt", "Snowflake"],
    "AI": ["Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "Keras",
           "Hugging Face", "Transformers", "BERT", "NLP", "Computer Vision",
           "Recommender Systems", "LLMs", "MLOps", "OCR"],
    "Web & Backend": ["Django", "Flask", "FastAPI", "Node.js", "Express", "React",
                      "Angular", "Vue.js", "REST APIs", "GraphQL", "Spring Boot",
                      "Laravel", "ASP.NET", "Authentication", "Microservices",
                      "Web Scraping", "Streamlit", "Flutter", "Android Development",
                      "iOS Development"],
    "Cloud & DevOps": ["Git", "Docker", "Kubernetes", "AWS", "Azure", "Google Cloud",
                       "CI/CD", "Linux", "Kafka", "Networking", "Cybersecurity"],
    "Cybersecurity & IT": ["Cybersecurity", "Penetration Testing", "SOC", "SIEM", "Splunk",
                           "Wireshark", "Nmap", "Burp Suite", "Kali Linux", "Metasploit",
                           "Firewalls", "Vulnerability Assessment", "Incident Response",
                           "Threat Intelligence", "Cryptography", "Security+", "Network Security",
                           "OWASP", "Active Directory", "IT Support"],
    "Video & Media": ["Video Editing", "Adobe Premiere Pro", "After Effects", "DaVinci Resolve",
                      "Final Cut Pro", "CapCut", "Motion Graphics", "Color Grading", "Animation",
                      "Sound Design", "Photography", "Videography"],
    "Design": ["Figma", "UI/UX Design", "Photoshop", "Illustrator", "InDesign", "Canva",
               "Graphic Design", "Typography", "Prototyping"],
    "Marketing & Business": ["Marketing", "Social Media", "Content Writing", "SEO",
                             "Google Analytics", "Paid Ads", "Email Marketing", "CRM",
                             "Recruitment", "Payroll", "Sales", "Negotiation", "Accounting",
                             "Financial Analysis", "Data Entry"],
    "Testing": ["Software Testing", "Selenium", "Unit Testing", "Jira"],
    "Soft Skills": ["Communication", "Teamwork", "Problem Solving", "Project Management",
                    "Customer Service", "Agile"],
}


def role_fit(cv_skills: list[str]) -> list[dict]:
    """نسبة توافق الـ CV مع كل دور من الخمسة، مرتبة من الأقرب."""
    have = {s.lower() for s in cv_skills}
    rows = []
    for role, profile in role_profiles().items():
        matched = [s for s in profile if s.lower() in have]
        missing = [s for s, w in sorted(profile.items(), key=lambda kv: -kv[1])
                   if s.lower() not in have]
        earned = sum(profile[s] for s in matched)
        rows.append({
            "role": role,
            "earned": earned,
            "coverage": round(earned / sum(profile.values()) * 100),
            "matched": matched,
            "missing": missing[:6],
        })
    total = sum(r["earned"] for r in rows) or 1
    for row in rows:
        row["share"] = round(row["earned"] / total * 100)
    return sorted(rows, key=lambda r: -r["earned"])


def categorize(cv_skills: list[str]) -> dict[str, list[str]]:
    lookup = {skill: cat for cat, skills in SKILL_CATEGORIES.items() for skill in skills}
    grouped: dict[str, list[str]] = {}
    for skill in cv_skills:
        grouped.setdefault(lookup.get(skill, "Other"), []).append(skill)
    order = list(SKILL_CATEGORIES) + ["Other"]
    return {cat: grouped[cat] for cat in order if cat in grouped}


def cv_review(report: dict) -> dict:
    """درجة جاهزية الـ CV، وإيه الموجود وإيه الناقص وازاي يتصلح.

    الدرجة دي عن اكتمال الـ CV نفسه وجودة عرضه، مش عن قوتك التقنية.
    كل بند ليه وزن وسبب واضح، عشان الرقم ما يبقاش غامض.
    """
    sections = report["sections"]
    text = report["cleaned_text"]
    lowered = text.lower()
    words = report["profile"]["word_count"]
    quantified = len(re.findall(r"\d+\s*(%|percent|users|customers|records|rows|hours|days|projects|models|reports)", lowered))
    has_dates = bool(re.search(r"(19|20)\d{2}\s*[-–]\s*((19|20)\d{2}|present|now)", lowered))

    checks = [
        # (الاسم, الوزن, موجود؟, اقتراح لو ناقص)
        ("بيانات تواصل (Email)", 8, bool(report["profile"]["email"]),
         "حط إيميل مهني واضح في أول الـ CV، من غيره محدش هيعرف يوصلّك."),
        ("روابط شغلك (GitHub / LinkedIn)", 8,
         "github" in lowered or "linkedin" in lowered,
         "ضيف لينك GitHub أو LinkedIn. في الشغل التقني اللينك ده بيوزن أكتر من سطرين وصف."),
        ("ملخص مهني (Summary)", 10, "Professional Summary" in sections,
         "اكتب سطرين تلاتة في الأول: أنت مين، بتشتغل بإيه، وعايز تروح فين."),
        ("التعليم (Education)", 10, "Education" in sections,
         "ضيف قسم تعليم فيه الجامعة والتخصص وسنة التخرج، والمواد اللي ليها علاقة بالوظيفة."),
        ("مهارات واضحة بالاسم (Skills)", 14, len(report["skills"]) >= 8,
         "المهارات المذكورة بالاسم قليلة. سمّي الأدوات والمكتبات اللي استخدمتها فعلًا في مشاريعك بدل كلام عام."),
        ("مشاريع (Projects)", 14, "Projects" in sections,
         "ضيف مشروعين على الأقل: المشكلة، الأدوات، والنتيجة. ده أهم قسم لحديث التخرج."),
        ("خبرة أو تدريب (Experience)", 12, "Experience" in sections,
         "لو مفيش شغل، حط التدريب أو الشغل الحر أو مشاريع الجامعة الكبيرة بصيغة خبرة بتواريخ."),
        ("تواريخ واضحة", 6, has_dates,
         "حط فترة زمنية لكل خبرة ومشروع، زي (Jun 2025 - Aug 2025)، عشان خطك الزمني يتقرأ بسرعة."),
        ("نتائج بأرقام", 10, quantified >= 2,
         "حوّل إنجاز أو اتنين لأرقام: دقة الموديل، حجم الداتا، وقت وفرته. الرقم بيتصدق أسرع من الوصف."),
        ("شهادات أو كورسات (Certifications)", 4, "Certifications" in sections,
         "لو خدت كورس أو شهادة ليها علاقة، حطها. لو لأ، سيب القسم خالص أحسن من حشو."),
        ("طول مناسب", 4, 200 <= words <= 1000,
         ("الـ CV قصير شوية، وسّع وصف المشاريع والنتائج." if words < 200
          else "الـ CV طويل، اختصر للي ليه علاقة بالوظيفة اللي بتقدم عليها.")),
    ]

    score = sum(weight for _, weight, ok, _ in checks if ok)
    return {
        "score": score,
        "present": [name for name, _, ok, _ in checks if ok],
        "missing": [
            {"name": name, "weight": weight, "fix": fix}
            for name, weight, ok, fix in checks if not ok
        ],
        "words": words,
    }


GENERIC_SKILLS = {
    "communication", "teamwork", "problem solving", "critical thinking",
    "time management", "leadership", "documentation", "collaboration",
    "attention to detail", "adaptability", "creativity", "organization",
    "organisation", "customer service", "english", "microsoft office",
    "computer technology", "technical reporting", "analytical skills",
}


def role_vector(cv_skills: list[str], title: str = "") -> dict[str, float]:
    """درجة كل مجال: مهارات موزونة، وعنوان الوظيفة ليه وزن كبير لو موجود."""
    have = {s.lower() for s in cv_skills}
    lowered = f" {title.lower()} "
    vector = {}
    for role, profile in role_profiles().items():
        score = sum(w for skill, w in profile.items()
                    if skill.lower() in have and skill.lower() not in GENERIC_SKILLS)
        if title and any(keyword in lowered for keyword in ROLE_TITLE_KEYWORDS.get(role, [])):
            score += 18
        vector[role] = float(score)
    return vector


def role_alignment(cv_vector: dict[str, float], job_skills: list[str], job_title: str) -> float:
    """من 0 لـ 1: الوظيفة دي من نفس مجال الـ CV ولا لأ؟

    تشابه cosine بين متجهي المجالات، فبتاع السايبر مش هيطلعله وظايف
    مونتاج عشان فيها كلمات مشتركة زي team وprojects.
    """
    import math

    job_vector = role_vector(job_skills, job_title)
    dot = sum(cv_vector[r] * job_vector[r] for r in cv_vector)
    norm = math.sqrt(sum(v * v for v in cv_vector.values())) * math.sqrt(
        sum(v * v for v in job_vector.values()))
    return dot / norm if norm else 0.0


def _role_from_title(title: str) -> str | None:
    lowered = f" {title.lower()} "
    best, best_len = None, 0
    for role, keywords in ROLE_TITLE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lowered and len(keyword) > best_len:
                best, best_len = role, len(keyword)
    return best


@lru_cache(maxsize=1)
def _derived():
    """ملفات المجالات، متعلمة من وظايف الداتا لما تكون موجودة.

    المكتوب يدويًا فوق ده بذرة بس: أسماء المجالات وكلمات العناوين ومهارات
    أساسية. لما الداتا تبقى راكبة، كل وظيفة بتتصنف من عنوانها، والمهارات
    اللي بتتكرر فعلًا في وظايف المجال بتدخل ملفه بوزن على قد تكرارها. كده
    المجال بيوصف سوق الداتا بتاعتك، مش رأيي أنا في المجال.
    """
    profiles = {role: dict(profile) for role, profile in ROLE_PROFILES.items()}
    info = {"source": "seed", "jobs_used": 0, "roles": {}}
    try:
        from . import dataset

        jobs, status = dataset.load_jobs()
    except Exception:
        return profiles, info
    if status["mode"] != "dataset":
        return profiles, info

    by_role: dict[str, list] = defaultdict(list)
    for job in jobs:
        role = _role_from_title(job.title)
        if role:
            by_role[role].append(job)

    for role, role_jobs in by_role.items():
        if len(role_jobs) < 8:   # عينة صغيرة، البذرة أصدق منها
            continue
        counts = Counter(skill for job in role_jobs for skill in set(job.skills))
        learned = 0
        for skill, count in counts.most_common(30):
            share = count / len(role_jobs)
            if share < 0.08:
                continue
            profiles[role][skill] = profiles[role].get(skill, 0) + round(share * 5, 2)
            learned += 1
        info["roles"][role] = {"jobs": len(role_jobs), "learned_skills": learned}
        info["jobs_used"] += len(role_jobs)
    if info["roles"]:
        info["source"] = "dataset"
    return profiles, info


def role_profiles() -> dict:
    return _derived()[0]


def profile_source() -> dict:
    return _derived()[1]
