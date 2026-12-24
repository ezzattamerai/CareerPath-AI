"use strict";

/* CareerPath AI front end. Plain JavaScript on purpose: the whole interface
   ships as three static files, so there's no build step between the team and
   a running demo. */

const $ = (selector) => document.querySelector(selector);
const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

let selectedFile = null;
let activeTab = "upload";
let lastReport = null;

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : "Something went wrong. Please try again.");
  }
  return data;
}

/* ---------- Tabs and file picking ---------- */

document.querySelectorAll(".tabs button").forEach((button) => {
  button.addEventListener("click", () => {
    activeTab = button.dataset.tab;
    document.querySelectorAll(".tabs button").forEach((b) =>
      b.setAttribute("aria-selected", String(b === button)));
    $("#tab-upload").hidden = activeTab !== "upload";
    $("#tab-paste").hidden = activeTab !== "paste";
    setNote("");
  });
});

const dropzone = $("#dropzone");
const fileInput = $("#file-input");

function acceptFile(file) {
  if (!file) return;
  if (!/\.(pdf|docx)$/i.test(file.name)) {
    setNote("That format won't work here. Please choose a PDF or DOCX CV.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    setNote("That file is over 10 MB. A text-based CV is usually far smaller.");
    return;
  }
  selectedFile = file;
  dropzone.classList.add("ready");
  $("#drop-title").textContent = file.name;
  $("#drop-sub").textContent = `${(file.size / 1024).toFixed(0)} KB · ready when you are. Drop another file to replace it.`;
  setNote("");
}

fileInput.addEventListener("change", () => acceptFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((event) =>
  dropzone.addEventListener(event, (e) => { e.preventDefault(); dropzone.classList.add("over"); }));
["dragleave", "drop"].forEach((event) =>
  dropzone.addEventListener(event, (e) => { e.preventDefault(); dropzone.classList.remove("over"); }));
dropzone.addEventListener("drop", (e) => acceptFile(e.dataTransfer.files[0]));

function setNote(message, ok = false) {
  const note = $("#form-note");
  note.textContent = message;
  note.classList.toggle("ok", ok);
}

/* ---------- Analysis ---------- */

const pipeline = $("#pipeline");
let pipelineTimer = null;

function startPipeline() {
  const steps = [...pipeline.children];
  steps.forEach((s) => s.className = "");
  pipeline.hidden = false;
  let index = 0;
  steps[0].classList.add("active");
  // The API answers in one response, so this walks the real stages at a
  // readable pace and holds on the last one until the result lands.
  pipelineTimer = setInterval(() => {
    if (index >= steps.length - 1) return;
    steps[index].className = "done";
    index += 1;
    steps[index].classList.add("active");
  }, 550);
}

function finishPipeline(success) {
  clearInterval(pipelineTimer);
  [...pipeline.children].forEach((s) => s.className = success ? "done" : "");
  if (!success) pipeline.hidden = true;
}

async function analyse() {
  const button = $("#analyse-btn");
  let request;

  if (activeTab === "upload") {
    if (!selectedFile) { setNote("Choose a PDF or DOCX first, or try the sample CV."); return; }
    const form = new FormData();
    form.append("file", selectedFile);
    request = () => api("/api/analyze", { method: "POST", body: form });
  } else {
    const text = $("#cv-text").value.trim();
    if (text.length < 80) { setNote("Paste a little more of the CV — there isn't enough to read yet."); return; }
    request = () => api("/api/analyze-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, limit: 8 }),
    });
  }

  button.disabled = true;
  button.textContent = "Reading your CV…";
  setNote("");
  startPipeline();
  try {
    const report = await request();
    finishPipeline(true);
    renderReport(report);
    setNote("Done. Your report is below, and the uploaded file has already been deleted.", true);
  } catch (error) {
    finishPipeline(false);
    setNote(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Analyse my CV";
  }
}

$("#analyse-btn").addEventListener("click", analyse);
$("#sample-btn").addEventListener("click", async () => {
  try {
    const { text } = await api("/api/sample-cv");
    document.querySelector('[data-tab="paste"]').click();
    $("#cv-text").value = text;
    setNote("Sample CV loaded — it's the example from the extraction task. Hit analyse.", true);
  } catch {
    setNote("The sample CV couldn't be loaded.");
  }
});

/* ---------- Report ---------- */

const chips = (items, kind = "") =>
  items.length
    ? items.map((item) => `<span class="${kind}">${esc(item)}</span>`).join("")
    : '<span class="muted small">None listed</span>';

function renderReport(report) {
  lastReport = report;
  const { profile, classification, matching } = report;

  $("#results").hidden = false;
  $("#nav-results").hidden = false;
  $("#results-eyebrow").textContent = report.filename ? `Your report · ${report.filename}` : "Your report";
  $("#results-title").textContent = profile.name
    ? `${profile.name}, here's what your CV says`
    : "Here's what your CV says";
  $("#results-sub").textContent =
    `${profile.word_count} words · ${profile.sections_found.length} sections detected · ` +
    `${report.skills.length} recognised skills · measured against ${matching.considered} postings`;

  const notice = $("#mode-notice");
  if (report.data_mode === "sample") {
    notice.hidden = false;
    notice.innerHTML =
      "<strong>Sample job pool.</strong> The collected dataset isn't in <code>data/</code> yet, " +
      "so these matches come from the built-in sample postings. Drop the CSVs in and restart, " +
      "and the same report runs against the real thing.";
  } else {
    notice.hidden = true;
  }

  $("#domain-name").textContent = classification.domain;
  const engine = $("#domain-engine");
  engine.textContent = classification.engine;
  engine.classList.toggle("warn", !classification.is_trained_model);
  $("#domain-note").textContent = classification.is_trained_model
    ? `The fine-tuned BERT classifier puts ${classification.confidence}% on this domain. The runner-up guesses matter too — a close second usually means a CV that straddles two fields.`
    : "The trained weights aren't installed yet, so this came from the keyword fallback. Add model.safetensors and the same screen shows real BERT probabilities.";
  $("#domain-bars").innerHTML = classification.predictions.map((p, i) => `
    <div class="bar-row ${i ? "dim" : ""}">
      <span>${esc(p.name)}</span><output>${p.confidence}%</output>
      <div class="track"><div class="fill" style="width:${Math.min(100, p.confidence)}%"></div></div>
    </div>`).join("");

  $("#skills-count").textContent = `${report.skills.length} skills`;
  $("#skills-chips").innerHTML = chips(report.skills);
  $("#strengths").innerHTML = report.strengths.map((s) => `<li>${esc(s)}</li>`).join("");

  $("#matches-sub").textContent =
    `Ranked with ${matching.engine} text similarity blended with skill coverage, ` +
    `across ${matching.considered} postings.`;
  $("#matches").innerHTML = matching.matches.map((job, i) => `
    <article class="match ${i === 0 ? "top" : ""}">
      <div class="match-head">
        <div class="ring" style="--value:${job.score}" role="img" aria-label="Match score ${job.score} out of 100">
          <span>${job.score}<small>/100</small></span>
        </div>
        <div>
          <span class="rank">${i === 0 ? "BEST MATCH" : `MATCH ${String(i + 1).padStart(2, "0")}`}</span>
          <h3>${esc(job.title)}</h3>
          <p class="meta">
            ${[job.company, job.location, job.domain, job.level].filter(Boolean)
              .map((m) => `<span>${esc(m)}</span>`).join("")}
            <span>${esc(job.source)} posting</span>
          </p>
        </div>
      </div>
      <div class="score-split">
        <div><b>${job.text_similarity}%</b><span>Text similarity (raw cosine ${job.raw_cosine})</span></div>
        <div><b>${job.skill_coverage}%</b><span>Required skills you already show</span></div>
      </div>
      <div>
        <p class="gap-label">You have</p>
        <div class="chips">${chips(job.matched_skills, "have")}</div>
      </div>
      <div>
        <p class="gap-label">Still missing</p>
        <div class="chips">${chips(job.missing_skills, "miss")}</div>
      </div>
      <ul class="reasons">${job.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      ${job.description ? `<details><summary>Read the posting</summary><p>${esc(job.description)}</p></details>` : ""}
    </article>`).join("");
  $("#disclaimer").textContent = report.disclaimer;

  $("#learning").innerHTML = report.recommendations.length
    ? report.recommendations.map((item, i) => `
      <li>
        <span class="no">STEP ${String(i + 1).padStart(2, "0")}</span>
        <h3>${esc(item.skill)}</h3>
        <p class="blocks">Missing from ${item.blocked_jobs} of your best matches, including ${esc(item.example_jobs[0] || "")}.</p>
        <dl>
          <div><dt>Focus on</dt><dd>${esc(item.focus)}</dd></div>
          <div><dt>Prove it with</dt><dd>${esc(item.project)}</dd></div>
          <div><dt>Learn from</dt><dd>${esc(item.resource)}</dd></div>
        </dl>
      </li>`).join("")
    : '<li class="empty">You already cover the skills in your best matches. Time to aim a level higher.</li>';

  $("#cv-sections").innerHTML = Object.entries(report.sections)
    .map(([name, content]) => `<h4>${esc(name)}</h4><pre>${esc(content)}</pre>`).join("");

  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("#download-btn").addEventListener("click", () => {
  if (!lastReport) return;
  const blob = new Blob([JSON.stringify(lastReport, null, 2)], { type: "application/json" });
  const link = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(blob),
    download: "careerpath-report.json",
  });
  link.click();
  URL.revokeObjectURL(link.href);
});
$("#print-btn").addEventListener("click", () => window.print());

/* ---------- Jobs, model and setup ---------- */

let jobsTimer = null;
async function loadJobs(query = "") {
  try {
    const data = await api(`/api/jobs?limit=24&q=${encodeURIComponent(query)}`);
    $("#jobs-sub").textContent = data.mode === "dataset"
      ? `${data.total} postings from the collected dataset${query ? " match your search" : ""}. Real postings load before synthetic ones, and duplicates are collapsed.`
      : "The collected dataset isn't in place yet, so you're seeing the built-in sample postings around the proposal's five target roles.";
    $("#job-list").innerHTML = data.jobs.length
      ? data.jobs.map((job) => `
        <article class="job">
          <div>
            <h3>${esc(job.title)}</h3>
            <p class="meta">${[job.company, job.location, job.level].filter(Boolean)
              .map((m) => `<span>${esc(m)}</span>`).join("")}</p>
          </div>
          <p>${esc(job.description)}</p>
          <div class="chips">${chips(job.skills.slice(0, 7))}</div>
        </article>`).join("")
      : '<p class="empty">Nothing matches that search yet. Try a skill like SQL, or clear the box.</p>';
  } catch {
    $("#jobs-sub").textContent = "The job pool couldn't be loaded. Is the API running?";
  }
}
$("#jobs-search").addEventListener("input", (e) => {
  clearTimeout(jobsTimer);
  jobsTimer = setTimeout(() => loadJobs(e.target.value.trim()), 250);
});

async function loadMetrics() {
  const data = await api("/api/metrics");
  const [bert, base] = data.models;
  $("#stat-accuracy").textContent = `${bert.accuracy.toFixed(1)}%`;
  $("#model-sub").textContent =
    `Both models saw the same held-out test set: ${data.test_samples} resumes across ` +
    `${data.classes} domains. The original reports ship with the code in docs/reports/.`;

  const rows = [
    ["Accuracy", "accuracy"], ["Macro F1", "macro_f1"],
    ["Macro precision", "macro_precision"], ["Macro recall", "macro_recall"],
  ];
  $("#model-bars").innerHTML = rows.map(([label, key]) => `
    <div class="metric">
      <h4>${label}</h4>
      ${[[bert, "bert"], [base, "base"]].map(([model, kind]) => `
        <div class="bar-row">
          <span>${kind === "bert" ? "BERT" : "TF-IDF baseline"}</span>
          <div class="track"><div class="fill ${kind}" style="width:${model[key]}%"></div></div>
          <output>${model[key].toFixed(1)}%</output>
        </div>`).join("")}
    </div>`).join("");
  $("#model-reading").innerHTML = data.reading.map((p) => `<p>${esc(p)}</p>`).join("");

  $("#class-bars").innerHTML = data.per_class.map((row) => `
    <div class="class-row">
      <span class="name" title="${esc(row.label)}">${esc(row.label.replaceAll("-", " "))} <small>(${row.support})</small></span>
      <span class="tracks">
        <span class="track"><span class="fill" style="display:block;width:${row.bert_f1 * 100}%;background:var(--teal)"></span></span>
        <span class="track"><span class="fill" style="display:block;width:${row.baseline_f1 * 100}%;background:#c9bfa6"></span></span>
      </span>
      <output>${row.bert_f1.toFixed(2)}</output>
    </div>`).join("");
}

async function loadStatus() {
  const status = await api("/api/status");
  const { jobs, model, skills, matching, dataset } = status;

  $("#stat-jobs").textContent = jobs.jobs.toLocaleString();
  $("#stat-jobs-label").textContent = jobs.mode === "dataset"
    ? "Dataset postings loaded" : "Sample postings, dataset pending";

  const pill = $("#status-pill");
  const ready = jobs.mode === "dataset" && model.state === "ready";
  pill.classList.toggle("warn", !ready);
  pill.innerHTML = `<i></i> ${ready ? "Dataset and BERT loaded"
    : jobs.mode === "dataset" ? "Dataset loaded · BERT pending"
    : model.state === "ready" ? "BERT loaded · dataset pending"
    : "Demo mode · samples and fallback"}`;

  const card = (ok, state, title, body, code) => `
    <article class="setup-card ${ok ? "ok" : ""}">
      <span class="state"><i></i>${esc(state)}</span>
      <h3>${esc(title)}</h3><p>${body}</p>${code ? `<pre>${esc(code)}</pre>` : ""}
    </article>`;

  $("#setup-grid").innerHTML = [
    card(jobs.mode === "dataset",
      jobs.mode === "dataset" ? "Loaded" : "Waiting for files",
      "The collected dataset",
      jobs.mode === "dataset"
        ? `${jobs.jobs.toLocaleString()} postings are in memory (${jobs.real_jobs.toLocaleString()} real, ${jobs.synthetic_jobs.toLocaleString()} synthetic) from ${jobs.files.map((f) => f.file).join(", ")}.`
        : `Copy the dataset folder in exactly as you built it — <code>processed</code> and <code>raw</code> keep their names, and the loader already knows your file names and the usual column spellings. ${dataset.processed_count} CSVs are there right now.`,
      "CareerPath-AI/\n└── data/\n    ├── processed/   ← your CSVs\n    └── raw/"),
    card(model.state === "ready",
      model.state === "ready" ? "Trained model in use" : "Keyword fallback in use",
      "BERT domain classifier",
      `${esc(model.message)} The config, tokenizer and 24-label map are already in the folder.`,
      "models/domain_classifier/\n└── model.safetensors   ← add this\n\npip install -r requirements-ml.txt"),
    card(matching.semantic_enabled,
      `${matching.engine} ranking`,
      "Matching engine",
      `${esc(matching.note)} The skill dictionary currently knows ${skills.total_skills.toLocaleString()} skills${skills.esco_loaded ? ", ESCO included" : ", and it will absorb ESCO as soon as the dataset arrives"}.`,
      "pip install -r requirements-ml.txt\nCAREERPATH_USE_SBERT=1 uvicorn app.main:app"),
  ].join("");
}

Promise.allSettled([loadStatus(), loadJobs(), loadMetrics()]);
