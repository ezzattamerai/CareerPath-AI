"""Built-in sample postings.

These exist for one reason: the site should be demoable before the collected
dataset is dropped into ``data/``. They're written around the proposal's five
target roles, and the interface labels them as samples whenever they're in
use. The moment real CSVs appear, this file stops mattering.
"""

from .dataset import Job

SAMPLE_JOBS = [
    Job(
        id="sample-1", title="Junior Data Analyst", company="Nile Analytics",
        location="Cairo, Egypt", domain="Data", level="Entry", source="sample",
        skills=["Python", "SQL", "Pandas", "Excel", "Power BI", "Data Visualization", "Statistics"],
        description=(
            "You will clean and prepare datasets from sales and marketing systems, write SQL "
            "queries against our warehouse, and build Power BI dashboards the business actually "
            "opens every morning. The role suits a recent computer science graduate who enjoys "
            "Python and Pandas, can explain a chart in plain language, and wants to grow into "
            "deeper statistical analysis and A/B testing over time."
        ),
    ),
    Job(
        id="sample-2", title="Data Analyst, Business Intelligence", company="Delta Retail Group",
        location="Giza, Egypt", domain="Data", level="Mid", source="sample",
        skills=["SQL", "Power BI", "Tableau", "Excel", "ETL", "Data Visualization", "Business Intelligence", "Statistics"],
        description=(
            "Own the reporting layer for a retail chain: model data for self-service BI, maintain "
            "ETL jobs that feed the warehouse, and design Tableau and Power BI dashboards for "
            "store operations. Strong SQL is essential, along with a feel for which KPI a manager "
            "needs before they ask for it."
        ),
    ),
    Job(
        id="sample-3", title="Data Scientist", company="Cairo Fintech Labs",
        location="New Cairo, Egypt", domain="Data Science", level="Mid", source="sample",
        skills=["Python", "Machine Learning", "Scikit-learn", "Statistics", "SQL", "Feature Engineering", "Model Evaluation", "Pandas"],
        description=(
            "Build classification and regression models for credit risk and churn, from exploratory "
            "data analysis through feature engineering to honest model evaluation. You will work "
            "with product on experiments, present findings to non-technical stakeholders, and keep "
            "an eye on fairness and drift once a model ships."
        ),
    ),
    Job(
        id="sample-4", title="Machine Learning Engineer", company="Sahara AI",
        location="Remote", domain="Artificial Intelligence", level="Mid", source="sample",
        skills=["Python", "PyTorch", "Deep Learning", "NLP", "Transformers", "Docker", "FastAPI", "MLOps", "Git"],
        description=(
            "Take NLP models from notebook to production. You'll fine-tune transformer models such "
            "as BERT with PyTorch and Hugging Face, wrap them in FastAPI services, containerise them "
            "with Docker, and monitor latency and quality in production. Experience with text "
            "classification, embeddings, or semantic search is a strong plus."
        ),
    ),
    Job(
        id="sample-5", title="NLP Engineer, Document Intelligence", company="Sahara AI",
        location="Hybrid, Cairo", domain="Artificial Intelligence", level="Mid", source="sample",
        skills=["Python", "NLP", "BERT", "Hugging Face", "OCR", "PyTorch", "REST APIs", "PostgreSQL"],
        description=(
            "Work on systems that read documents the way people wish computers could: OCR for scanned "
            "pages, layout and section detection, entity and skill extraction, and BERT-based "
            "classification. You'll evaluate extraction quality with precision and recall and ship "
            "improvements behind a REST API."
        ),
    ),
    Job(
        id="sample-6", title="Python Developer", company="Orbit Software",
        location="Alexandria, Egypt", domain="Software Engineering", level="Entry", source="sample",
        skills=["Python", "Django", "REST APIs", "PostgreSQL", "Git", "Unit Testing", "Linux"],
        description=(
            "Join a small product team building Django services for logistics customers. Day to day "
            "that means REST endpoints, PostgreSQL schemas, background jobs, and tests that catch "
            "regressions before customers do. We care more about clean Python and curiosity than "
            "about years of experience."
        ),
    ),
    Job(
        id="sample-7", title="Backend Developer", company="Orbit Software",
        location="Remote", domain="Software Engineering", level="Mid", source="sample",
        skills=["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "Authentication", "System Design", "CI/CD"],
        description=(
            "Design and run the backend behind a high-traffic booking platform: FastAPI services, "
            "PostgreSQL performance work, Redis caching, JWT authentication, and CI/CD that deploys "
            "several times a day. You'll take part in system design reviews and own services in "
            "production, including the pager."
        ),
    ),
    Job(
        id="sample-8", title="Backend Developer, Node.js", company="Waves Digital",
        location="Cairo, Egypt", domain="Software Engineering", level="Mid", source="sample",
        skills=["JavaScript", "TypeScript", "Node.js", "Express", "MongoDB", "REST APIs", "Docker", "Git"],
        description=(
            "Build TypeScript and Node.js APIs for media and e-commerce clients, model data in "
            "MongoDB, and keep response times low under load. You'll pair with frontend developers "
            "on API contracts and help us move older services toward a cleaner microservices shape."
        ),
    ),
    Job(
        id="sample-9", title="Frontend Developer", company="Waves Digital",
        location="Hybrid, Cairo", domain="Software Engineering", level="Entry", source="sample",
        skills=["JavaScript", "TypeScript", "React", "HTML", "CSS", "Git", "UI/UX Design", "Figma"],
        description=(
            "Turn Figma designs into fast, accessible React interfaces. You'll work with TypeScript, "
            "component libraries, and real API data, and you'll have a say in UX decisions rather "
            "than just implementing them."
        ),
    ),
    Job(
        id="sample-10", title="Data Engineer", company="Cairo Fintech Labs",
        location="New Cairo, Egypt", domain="Data", level="Mid", source="sample",
        skills=["Python", "SQL", "ETL", "Apache Spark", "Airflow", "AWS", "PostgreSQL", "Docker"],
        description=(
            "Build the pipelines everyone else depends on: ingestion from APIs and databases, Spark "
            "jobs for large transformations, Airflow scheduling, and data quality checks that fail "
            "loudly. Our stack runs on AWS with PostgreSQL and a lakehouse we're still shaping."
        ),
    ),
    Job(
        id="sample-11", title="AI Research Intern", company="University AI Lab",
        location="Cairo, Egypt", domain="Artificial Intelligence", level="Internship", source="sample",
        skills=["Python", "Machine Learning", "Deep Learning", "PyTorch", "NLP", "Statistics", "Git"],
        description=(
            "A six-month internship for students and fresh graduates who want real research "
            "experience: reproduce a paper, run controlled experiments with PyTorch, and present "
            "results to the lab. Coursework in machine learning and statistics matters more than "
            "industry experience."
        ),
    ),
    Job(
        id="sample-12", title="Computer Vision Engineer", company="VisionWorks",
        location="Smart Village, Egypt", domain="Artificial Intelligence", level="Mid", source="sample",
        skills=["Python", "Computer Vision", "Deep Learning", "PyTorch", "TensorFlow", "Docker", "C++"],
        description=(
            "Develop image classification and object detection models for quality inspection lines, "
            "optimise them for edge hardware, and work with C++ engineers on the runtime. You'll "
            "own dataset quality as much as model quality."
        ),
    ),
    Job(
        id="sample-13", title="Business Analyst", company="Delta Retail Group",
        location="Giza, Egypt", domain="Business", level="Entry", source="sample",
        skills=["Excel", "SQL", "Power BI", "Communication", "Project Management", "Statistics"],
        description=(
            "Sit between the business and the data team: gather requirements, analyse sales and "
            "inventory data in Excel and SQL, and turn findings into recommendations managers can "
            "act on. Clear communication and structured thinking are the core of the job."
        ),
    ),
    Job(
        id="sample-14", title="DevOps Engineer", company="CloudNine MENA",
        location="Remote", domain="Infrastructure", level="Mid", source="sample",
        skills=["Linux", "Docker", "Kubernetes", "AWS", "CI/CD", "Bash", "Python", "Networking"],
        description=(
            "Keep production boring in the best sense: Kubernetes clusters on AWS, CI/CD pipelines, "
            "infrastructure as code, observability, and incident response. You'll automate the "
            "repetitive parts with Bash and Python and help developers ship safely."
        ),
    ),
]

SAMPLE_JOBS += [
    Job(id="sample-15", title="SOC Analyst", company="ShieldSec", location="Cairo, Egypt",
        domain="Cybersecurity", level="Entry", source="sample",
        skills=["Cybersecurity", "SOC", "SIEM", "Splunk", "Wireshark", "Incident Response", "Networking", "Linux"],
        description="Monitor SIEM alerts in our security operations center, triage incidents, analyse packets with Wireshark, and escalate real threats with clear evidence. Security+ and a home lab count for a lot."),
    Job(id="sample-16", title="Penetration Tester", company="ShieldSec", location="Hybrid, Cairo",
        domain="Cybersecurity", level="Mid", source="sample",
        skills=["Penetration Testing", "Kali Linux", "Burp Suite", "Metasploit", "Nmap", "OWASP", "Python"],
        description="Run web and network penetration tests, exploit findings safely in Kali, and write reports developers can actually fix from."),
    Job(id="sample-17", title="Video Editor", company="Frame Studio", location="Cairo, Egypt",
        domain="Media", level="Entry", source="sample",
        skills=["Video Editing", "Adobe Premiere Pro", "After Effects", "Color Grading", "Motion Graphics", "Sound Design"],
        description="Edit social and commercial videos in Premiere Pro, build motion graphics in After Effects, and finish with clean color grading and sound. A showreel matters more than a degree."),
    Job(id="sample-18", title="Graphic Designer", company="Frame Studio", location="Remote",
        domain="Design", level="Mid", source="sample",
        skills=["Graphic Design", "Photoshop", "Illustrator", "Typography", "Canva"],
        description="Design brand identities and social campaigns in Photoshop and Illustrator, with typography that holds up in Arabic and English."),
    Job(id="sample-19", title="Digital Marketing Specialist", company="Waves Digital", location="Cairo, Egypt",
        domain="Marketing", level="Entry", source="sample",
        skills=["Social Media", "SEO", "Paid Ads", "Content Writing", "Google Analytics", "CRM"],
        description="Run social media and paid ads, improve SEO, and report what actually worked using Google Analytics."),
]
