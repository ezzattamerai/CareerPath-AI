"""CareerPath AI — واجهة Streamlit.

ارفع الـ CV وخد أربع حاجات: ملفك ومهاراتك مصنفة مع توافقك مع كل دور،
الوظايف مرتبة، المهارات اللي محتاج تطورها، وتحليل للـ CV نفسه وإيه الناقص فيه.

التشغيل:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import streamlit as st

from app import config, extractor
from app.analysis import analyse
from app.review import categorize, cv_review, role_fit

st.set_page_config(
    page_title="CareerPath AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


st.markdown(
    """
    <style>
    *{box-sizing:border-box;}
    :root{--ink:#16211f; --muted:#6b7a75; --line:#dfe5e0; --pine:#0a3a37;
      --teal:#0f766e; --teal-soft:#d9f0e8; --rose-soft:#f8e7e0;}
    .stApp{background:#f2f5f3; color:var(--ink);
      font-family:"Segoe UI",Tahoma,system-ui,Arial,sans-serif;}
    [data-testid="stAppViewContainer"] .block-container{
      direction:rtl; text-align:right; max-width:1150px; padding-top:2rem;}
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stSidebar"]{display:none;}
    .banner{background:linear-gradient(100deg,#08322f 0%,#0b4f49 55%,#0f766e 100%);
      border-radius:20px; padding:2.1rem 2.3rem; color:#eaf4f0; margin-bottom:1.4rem;}
    .banner h1{margin:0; color:#fff; font-size:2.5rem; letter-spacing:-.02em; direction:ltr; text-align:right;}
    .banner p{margin:.55rem 0 0; color:#c6ded6; font-size:1.05rem;}
    .card{background:#fff; border:1px solid var(--line); border-radius:16px;
      padding:1.15rem 1.3rem; margin-bottom:.9rem;}
    .metric{background:#fff; border:1px solid var(--line); border-radius:16px; padding:1.05rem 1.25rem;}
    .metric small{color:var(--muted); font-size:.88rem;}
    .metric b{display:block; font-size:1.65rem; margin-top:.25rem; letter-spacing:-.02em;}
    .metric b.ltr{direction:ltr; text-align:right;}
    .chips{display:flex; flex-wrap:wrap; gap:.4rem; direction:ltr; justify-content:flex-end; margin:.3rem 0 1rem;}
    .chips span{background:var(--teal-soft); color:#0a4a44; border-radius:999px;
      padding:.3rem .8rem; font-size:.9rem; font-weight:650;}
    .chips span.miss{background:var(--rose-soft); color:#8c3722;}
    .cat{font-weight:700; margin:.9rem 0 .1rem; direction:ltr; text-align:right;}
    .fit{direction:ltr;}
    .fit-row{display:grid; grid-template-columns:165px 1fr 46px; gap:.7rem; align-items:center; margin-bottom:.55rem;}
    .fit-row .name{text-align:right; color:#43524f; font-size:.86rem; line-height:1.25;}
    .fit-row .track{height:34px; background:transparent;}
    .fit-row .fill{height:100%; background:var(--teal); min-width:3px;}
    .fit-row.dim .fill{background:#9fc4ba;}
    .fit-row output{font-size:.88rem; color:var(--muted);}
    .job-head{display:flex; justify-content:space-between; align-items:flex-start; gap:1rem;}
    .job-head h3{margin:0; font-size:1.18rem; direction:ltr; text-align:right;}
    .meta{color:var(--muted); font-size:.88rem; margin:.2rem 0 0; direction:ltr; text-align:right;}
    .score{flex:0 0 auto; text-align:center; background:var(--teal-soft); color:var(--pine);
      border-radius:14px; padding:.5rem .9rem; min-width:88px;}
    .score b{font-size:1.55rem; line-height:1;}
    .score small{display:block; font-size:.72rem; color:var(--muted); margin-top:.2rem;}
    .label{font-size:.84rem; font-weight:700; color:var(--muted); margin:.9rem 0 .3rem;}
    .section-text{white-space:pre-wrap; color:#43524f; font-size:.95rem; line-height:1.7;
      direction:ltr; text-align:left;}
    .check{list-style:none; padding:0; margin:0;}
    .check li{padding:.55rem 0; border-bottom:1px solid #edf1ee; color:#33413d;}
    .check li:last-child{border-bottom:0;}
    .check .fix{color:var(--muted); font-size:.92rem; display:block; margin-top:.15rem;}
    .big-score{font-size:3.2rem; font-weight:800; color:var(--pine); line-height:1;}
    [data-testid="stFileUploaderDropzone"]{background:#fff; border:1px solid #cbd5cf; border-radius:12px;}
    .stButton>button{border-radius:10px; font-weight:650;}
    [data-baseweb="tab-list"]{gap:.5rem;}
    [data-baseweb="tab"]{font-weight:650; font-size:1rem;}
    details summary{cursor:pointer; color:var(--teal); font-weight:650; font-size:.92rem;}
    details p{color:#43524f; font-size:.92rem; direction:ltr; text-align:left; line-height:1.65;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.html(
    """
    <div class="banner">
      <h1>CareerPath AI</h1>
      <p>ارفع الـ CV بتاعك عشان تشوف أنسب الوظايف ليك، والمهارات اللي عندك، وإيه اللي تتعلمه بعد كده.</p>
    </div>
    """,
)


def run_analysis(text: str, filename: str, sample: bool = False) -> None:
    with st.spinner("بنقرأ الـ CV وبنقارنه بالوظايف…"):
        st.session_state["report"] = analyse(text, limit=6, filename=filename)
        st.session_state["sample"] = sample


upload_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
with upload_col:
    uploaded = st.file_uploader("الـ CV بتاعك (PDF أو DOCX)", type=["pdf", "docx"])
with sample_col:
    if st.button("جرّب CV جاهز", width="stretch"):
        path = config.SAMPLES_DIR / "sample_resume.txt"
        run_analysis(path.read_text(encoding="utf-8"), "sample", sample=True)

if uploaded is not None:
    signature = (uploaded.name, uploaded.size)
    if st.session_state.get("uploaded_signature") != signature:
        st.session_state["uploaded_signature"] = signature
        if uploaded.size > config.MAX_UPLOAD_BYTES:
            st.error("الملف أكبر من 10 ميجا.")
        else:
            try:
                suffix = Path(uploaded.name).suffix.lower()
                temp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                        temp.write(uploaded.getvalue())
                        temp_path = temp.name
                    text = extractor.extract_text(temp_path)
                finally:
                    if temp_path:
                        Path(temp_path).unlink(missing_ok=True)
                run_analysis(text, uploaded.name)
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                st.error(str(exc))


def chips(items, kind: str = "", check: bool = True) -> str:
    if not items:
        return '<span style="background:#eef1ee;color:var(--muted)">لا يوجد</span>'
    mark = "✓ " if check and kind != "miss" else ""
    return "".join(f'<span class="{kind}">{mark}{esc(i)}</span>' for i in items)


report = st.session_state.get("report")
if not report:
    st.caption("الملف بيتحذف فورًا بعد التحليل، مش بنحتفظ بيه.")
    st.stop()

if st.session_state.get("sample"):
    st.info("ده CV تجريبي للعرض بس.")
st.caption(
    f"بنقارن مع {report['matching']['considered']:,} وظيفة"
    + (" تجريبية، لأن الداتا الحقيقية لسه مش موجودة." if report["data_mode"] == "sample"
       else " من الداتا اللي جمعتها.")
    + " الملف اتحذف بعد التحليل."
)

roles = role_fit(report["skills"])
review = cv_review(report)
matches = report["matching"]["matches"]
top_score = matches[0]["score"] if matches else 0
classification = report["classification"]

cards = [
    ("أنسب دور ليك", esc(roles[0]["role"]), "ltr"),
    ("المهارات المكتشفة", str(len(report["skills"])), ""),
    ("أعلى نسبة توافق", f"{top_score}%", ""),
    ("جاهزية الـ CV", f"{review['score']}%", ""),
]
for column, (label, value, kind) in zip(st.columns(4, gap="medium"), cards):
    with column:
        st.html(
            f'<div class="metric"><small>{label}</small><b class="{kind}">{value}</b></div>',
        )

st.warning(
    "الدرجات دي تقدير للتشابه عشان تساعدك تقرر، مش ضمان قبول ولا توظيف.",
    icon="⚠️",
)

tab_profile, tab_jobs, tab_gap, tab_cv = st.tabs(
    ["الملف · Profile", "الوظايف · Job matches", "اللي ناقصك · Skill gap", "تحليل الـ CV"]
)

# ---------------------------------------------------------------- Profile
with tab_profile:
    skills_col, fit_col = st.columns(2, gap="large")
    with skills_col:
        st.subheader("مهاراتك")
        grouped = categorize(report["skills"])
        if not grouped:
            st.info("ما لقيناش مهارات مذكورة بالاسم في الـ CV.")
        for category, items in grouped.items():
            st.html(
                f'<p class="cat">{esc(category)}</p><div class="chips">{chips(items)}</div>',
            )
    with fit_col:
        st.subheader("توافقك مع كل دور · Domain fit")
        rows = "".join(
            f"""
            <div class="fit-row {'' if i < 2 else 'dim'}">
              <span class="name">{esc(r['role'])}</span>
              <span class="track"><span class="fill" style="display:block;width:{max(r['share'] * 2.2, 2) if r['share'] else 0}%"></span></span>
              <output>{r['share']}%</output>
            </div>
            """
            for i, r in enumerate(roles[:6])
        )
        st.html(f'<div class="fit">{rows}</div>')
        method = "BERT" if classification["is_trained_model"] else "تصنيف مؤقت"
        if classification.get("model_error"):
            st.warning(f"BERT ما اشتغلش لسه: {classification['model_error']}", icon="🛠️")
        if classification["confidence"] < 25:
            st.caption(
                f"{method} مش متأكد من المجال العام: {classification['domain']} "
                f"({classification['confidence']}%)، فاعتمد على Domain fit فوق."
            )
        else:
            st.caption(
                f"المجال العام: {classification['domain']} "
                f"({classification['confidence']}%) · {method}"
            )
        st.html(
            f"""
            <div class="card">
              <p class="label" style="margin-top:0">ليه {esc(roles[0]['role'])} هو الأقرب؟</p>
              <div class="chips">{chips(roles[0]['matched'])}</div>
              <p class="label">واللي هيقربك منه أكتر</p>
              <div class="chips">{chips(roles[0]['missing'], 'miss')}</div>
            </div>
            """,
        )

    for title, key in [
        ("🎓 التعليم · Education", "Education"),
        ("💼 الخبرات · Experience", "Experience"),
        ("🛠️ المشاريع · Projects", "Projects"),
    ]:
        with st.expander(title):
            content = report["sections"].get(key)
            if content:
                st.html(f'<div class="section-text">{esc(content)}</div>',
                             )
            else:
                st.caption("القسم ده مش موجود في الـ CV.")

# ------------------------------------------------------------------- Jobs
with tab_jobs:
    for index, job in enumerate(matches, start=1):
        meta = " · ".join(str(m) for m in [job["company"], job["location"], job.get("domain"), job.get("level")] if m)
        st.html(
            f"""
            <div class="card">
              <div class="job-head">
                <div><h3>{index}. {esc(job['title'])}</h3><p class="meta">{esc(meta)}</p></div>
                <div class="score"><b>{job['score']}%</b><small>توافق · مجال {job.get('role_alignment', 0)}%</small></div>
              </div>
              <p class="label">✅ عندك</p>
              <div class="chips" style="margin-bottom:.2rem">{chips(job['matched_skills'])}</div>
              <p class="label">❌ ناقصك</p>
              <div class="chips" style="margin-bottom:.2rem">{chips(job['missing_skills'], 'miss')}</div>
              {f'<details style="margin-top:.8rem"><summary>وصف الوظيفة</summary><p>{esc(job["description"])}</p></details>' if job['description'] else ''}
            </div>
            """,
        )

# --------------------------------------------------------------- Skill gap
with tab_gap:
    st.subheader("مهارات محتاج تطورها")
    st.caption("مرتبة حسب عدد أنسب وظايفك اللي كل مهارة واقفة في طريقها دلوقتي.")
    if not report["recommendations"]:
        st.info("الداتا الحالية مفيهاش وظايف قريبة كفاية من مجالك عشان نطلع منها فجوات موثوقة. شوف المهارات الناقصة تحت Domain fit بدل كده.")
    for start in range(0, len(report["recommendations"]), 2):
        columns = st.columns(2, gap="medium")
        for offset, item in enumerate(report["recommendations"][start:start + 2]):
            with columns[offset]:
                st.html(
                    f"""
                    <div class="card">
                      <h3 style="margin:0;direction:ltr;text-align:right">{start + offset + 1}. {esc(item['skill'])}</h3>
                      <p style="color:var(--muted);font-size:.9rem">ناقصة في {item['blocked_jobs']}
                      من أنسب وظايفك، منها <span dir="ltr">{esc(item['example_jobs'][0] if item['example_jobs'] else '')}</span>.</p>
                      <p class="label">ركّز على</p>
                      <p dir="ltr" style="text-align:left;margin:0">{esc(item['focus'])}</p>
                      <p class="label">اثبتها بمشروع</p>
                      <p dir="ltr" style="text-align:left;margin:0">{esc(item['project'])}</p>
                      <p class="label">اتعلم من</p>
                      <p dir="ltr" style="text-align:left;margin:0">{esc(item['resource'])}</p>
                    </div>
                    """,
                )

# -------------------------------------------------------------- CV review
with tab_cv:
    score_col, detail_col = st.columns([1, 2], gap="large")
    with score_col:
        st.html(
            f"""
            <div class="card" style="text-align:center">
              <p class="label" style="margin-top:0">جاهزية الـ CV</p>
              <p class="big-score">{review['score']}%</p>
              <p style="color:var(--muted);font-size:.88rem">اكتمال الـ CV وجودة عرضه،
              مش قوتك التقنية</p>
            </div>
            """,
        )
        st.progress(review["score"] / 100)
        st.markdown("**نسبة توافق الـ CV**")
        for label, value in [
            (f"أعلى وظيفة مناسبة ({matches[0]['title'] if matches else '—'})", top_score),
            (f"تغطية مهارات {roles[0]['role']}", roles[0]["coverage"]),
            ("جاهزية الـ CV نفسه", review["score"]),
        ]:
            st.caption(label)
            st.progress(max(0, min(100, value)) / 100, text=f"{value}%")

    with detail_col:
        if review["missing"]:
            st.subheader("ناقص إيه في الـ CV بتاعك؟")
            items = "".join(
                f"<li>❌ <b>{esc(m['name'])}</b><span class='fix'>{esc(m['fix'])}</span></li>"
                for m in sorted(review["missing"], key=lambda m: -m["weight"])
            )
            st.html(f'<div class="card"><ul class="check">{items}</ul></div>',
                         )
        else:
            st.success("الـ CV مكتمل من ناحية الأقسام والعرض. شغل نضيف 👏")

        st.subheader("اللي موجود وشغال كويس")
        items = "".join(f"<li>✅ {esc(name)}</li>" for name in review["present"])
        st.html(f'<div class="card"><ul class="check">{items}</ul></div>',
                     )
        st.caption(f"طول الـ CV: {review['words']} كلمة.")
