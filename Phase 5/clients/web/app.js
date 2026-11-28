/* Paylens web client. It holds no model and no encoding: it builds requests from the form, calls the model service
   (GET /options, POST /predict, POST /whatif, POST /feedback, GET /health, GET /versions, GET /events) and draws the replies. */
const API = new URLSearchParams(location.search).get("api") || location.origin;
const $ = (s, el = document) => el.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const usd = n => "$" + Math.round(n).toLocaleString("en-US");
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const FIELD_LABEL = { job_title: "Job title", experience_level: "Experience", employment_type: "Employment", country: "Country", work_mode: "Work mode", company_size: "Company size" };
const state = {
  options: null, last: null, shown: 0, whatifField: "country", estimated: false, timer: null,
  job: { job_title: "Machine Learning Engineer", experience_level: "Senior", employment_type: "Full-time", country: "United States", work_mode: "Remote", company_size: "Medium" },
  token: localStorage.getItem("paylensAdminToken") || "", health: null, curves: {}, beforeRetrain: null,
};

async function call(path, body, admin) {
  const headers = { "content-type": "application/json" };
  if (admin) headers["X-Admin-Token"] = state.token;
  const r = await fetch(API + path, body === undefined ? { headers } : { method: "POST", headers, body: body === null ? null : JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw { status: r.status, data };
  return data;
}

/* ---------------- form ---------------- */
function segmented(field, values) {
  const box = $("#seg-" + field);
  box.innerHTML = "";
  values.forEach(v => {
    const b = el("button", v === state.job[field] ? "on" : "", esc(v));
    b.type = "button";
    b.onclick = () => { setField(field, v); };
    box.appendChild(b);
  });
}

function setField(field, value, silent) {
  state.job[field] = value;
  if (field === "job_title") $("#title").value = value;
  else if (field === "country") $("#country").value = value;
  else segmented(field, state.options[{ experience_level: "experience_levels", employment_type: "employment_types", work_mode: "work_modes", company_size: "company_sizes" }[field]]);
  if (state.estimated && !silent) { clearTimeout(state.timer); state.timer = setTimeout(estimate, 120); }
}

async function loadOptions() {
  const o = state.options = await call("/options");
  segmented("experience_level", o.experience_levels);
  segmented("employment_type", o.employment_types);
  segmented("work_mode", o.work_modes);
  segmented("company_size", o.company_sizes);
  $("#country").innerHTML = o.countries.map(c => `<option>${esc(c)}</option>`).join("");
  $("#titleList").innerHTML = o.title_examples.map(t => `<option value="${esc(t)}">`).join("");
  $("#title").value = state.job.job_title;
  $("#country").value = state.job.country;
  ["LLM Engineer", "Data Scientist", "Head of Machine Learning", "Junior Data Analyst", "Computer Vision Researcher"].forEach(t => {
    const c = el("button", "chip", esc(t));
    c.type = "button";
    c.onclick = () => { setField("job_title", t, true); estimate(); };
    $("#titleChips").appendChild(c);
  });
  const tabs = $("#whatifTabs");
  [["country", "Country"], ["experience_level", "Experience"], ["work_mode", "Work mode"], ["company_size", "Company size"], ["employment_type", "Employment"]].forEach(([f, name]) => {
    const b = el("button", f === state.whatifField ? "on" : "", name);
    b.type = "button";
    b.onclick = () => { state.whatifField = f; [...tabs.children].forEach(x => x.classList.toggle("on", x === b)); whatIf(); };
    tabs.appendChild(b);
  });
}

function showErrors(e) {
  ["job_title", "country"].forEach(f => { $("#err-" + f).textContent = ""; });
  if (!e) return;
  const problems = (e.data && e.data.problems) || [{ field: "job_title", message: (e.data && e.data.error) || "The server did not answer. Is it running?" }];
  problems.forEach(p => { const box = $("#err-" + p.field) || $("#err-job_title"); box.textContent = p.message; });
}

async function estimate() {
  state.job.job_title = $("#title").value.trim();
  state.job.country = $("#country").value.trim();
  showErrors(null);
  try {
    const d = await call("/predict", state.job);
    state.last = d;
    state.estimated = true;
    renderResult(d);
    whatIf();
    return d;
  } catch (e) { showErrors(e); }
}

async function parsePost() {
  const text = $("#postText").value.trim();
  if (text.length < 10) return;
  try {
    const d = await call("/parse", { text });
    Object.entries(d.job).forEach(([f, v]) => setField(f, v, true));
    const seen = Object.entries(d.found).filter(([, v]) => v).map(([f, v]) => `${FIELD_LABEL[f].toLowerCase()} from <b>${esc(v)}</b>`);
    $("#pasteFound").innerHTML = seen.length ? "Read " + seen.join(", ") + ". The rest are defaults." : "Nothing recognised, the form shows defaults.";
    estimate();
  } catch (e) { $("#pasteFound").textContent = "Could not read the text."; }
}

/* ---------------- result ---------------- */
function countTo(node, to) {
  const from = state.shown, t0 = performance.now(), dur = 900;
  const step = t => {
    const k = Math.min(1, (t - t0) / dur), eased = 1 - Math.pow(1 - k, 4);
    node.textContent = usd(from + (to - from) * eased);
    if (k < 1) requestAnimationFrame(step); else state.shown = to;
  };
  requestAnimationFrame(step);
}

function drawStrip(d) {
  const classes = state.options.salary_classes, lo = d.range_usd[0], hi = d.range_usd[1];
  const max = Math.max(320000, hi * 1.12), W = 700, x = v => 10 + (Math.min(v, max) / max) * (W - 20);
  const shades = ["#eef3ff", "#e2ebff", "#d3e0ff", "#c2d4ff"];
  let s = `<svg viewBox="0 0 ${W} 86" role="img" aria-label="Estimate and range on the salary scale">`;
  classes.forEach((c, i) => {
    const a = x(c.from_usd), b = x(c.to_usd == null ? max : c.to_usd);
    s += `<rect x="${a + 1}" y="30" width="${Math.max(0, b - a - 2)}" height="22" rx="7" fill="${shades[i]}"/>`;
    s += `<text x="${(a + b) / 2}" y="72" text-anchor="middle" font-size="11.5" font-weight="${c.name === d.salary_class ? 800 : 600}" fill="${c.name === d.salary_class ? "#0b1b3a" : "#6b7c9c"}">${c.name}</text>`;
    if (i > 0) s += `<text x="${a}" y="84" text-anchor="middle" font-size="10.5" fill="#6b7c9c">$${c.from_usd / 1000}k</text>`;
  });
  s += `<rect x="${x(lo)}" y="34" width="${Math.max(6, x(hi) - x(lo))}" height="14" rx="7" fill="url(#rg)"><animate attributeName="width" from="0" to="${Math.max(6, x(hi) - x(lo))}" dur="0.8s" fill="freeze" calcMode="spline" keySplines=".2 .8 .2 1" keyTimes="0;1"/></rect>`;
  s += `<circle cx="${x(d.salary_usd)}" cy="41" r="9" fill="#fff" stroke="#2f6bff" stroke-width="4"/>`;
  s += `<text x="${Math.min(W - 60, Math.max(60, x(d.salary_usd)))}" y="18" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0b1b3a">estimate ${usd(d.salary_usd)}</text>`;
  s += `<defs><linearGradient id="rg" x1="0" x2="1"><stop offset="0" stop-color="#5b8cff"/><stop offset="1" stop-color="#2f6bff"/></linearGradient></defs></svg>`;
  $("#strip").innerHTML = s;
}

function renderResult(d) {
  const sec = $("#result");
  if (sec.hidden) { sec.hidden = false; requestAnimationFrame(() => sec.classList.add("show")); setTimeout(() => sec.scrollIntoView({ behavior: "smooth", block: "start" }), 80); }
  countTo($("#salary"), d.salary_usd);
  $("#classBadge").textContent = d.salary_class + " class";
  $("#rangeText").innerHTML = `Half of similar jobs pay between <b>${usd(d.range_usd[0])}</b> and <b>${usd(d.range_usd[1])}</b>.`;
  $("#versionLine").textContent = `Prediction ${d.prediction_id} from model version ${d.model_version}.`;
  drawStrip(d);

  const top = Object.entries(d.class_chances).sort((a, b) => b[1] - a[1])[0][0];
  $("#chances").innerHTML = Object.entries(d.class_chances).map(([n, p]) =>
    `<div class="bar-row ${n === top ? "top" : ""}"><span>${n}</span><div class="track"><i data-w="${p * 100}"></i></div><em>${Math.round(p * 100)}%</em></div>`).join("");

  const ex = d.explanation;
  if (ex) {
    $("#whyBase").innerHTML = `An average job in the data: <b>${usd(ex.reference_usd)}</b>. Your answers moved it to <b>${usd(d.salary_usd)}</b>.`;
    const rows = [...ex.fields].sort((a, b) => Math.abs(b.log_effect) - Math.abs(a.log_effect));
    const maxAbs = Math.max(0.05, ...rows.map(r => Math.abs(r.log_effect)));
    $("#why").innerHTML = rows.map(r => {
      const w = Math.abs(r.log_effect) / maxAbs * 50, sign = r.percent > 0 ? "+" : "";
      return `<div class="why-row"><div class="name">${FIELD_LABEL[r.field]}<span title="${esc(r.value)}">${esc(r.value)}</span></div>
        <div class="div-track"><i class="${r.log_effect >= 0 ? "up" : "down"}" data-w="${w}"></i></div><em>${sign}${r.percent.toFixed(Math.abs(r.percent) < 10 ? 1 : 0)}%</em></div>`;
    }).join("");
  }
  $("#closest").innerHTML = d.closest_titles.map(([t, s]) => `<div class="title-row">${esc(t)}<span>${Math.round(s * 100)}% similar</span></div>`).join("");
  $("#notes").innerHTML = d.notes.map(n => `<div class="note">${esc(n)}</div>`).join("");
  requestAnimationFrame(() => requestAnimationFrame(() => document.querySelectorAll("#result [data-w]").forEach(i => { i.style.width = i.dataset.w + "%"; })));
  $("#fbForm").hidden = false; $("#fbDone").hidden = true; $("#actual").value = ""; $("#err-feedback").textContent = "";
}

async function whatIf() {
  if (!state.estimated) return;
  try {
    const d = await call("/whatif", { ...state.job, field: state.whatifField });
    const max = Math.max(...d.options.map(o => o.salary_usd));
    const box = $("#whatif");
    box.innerHTML = "";
    d.options.forEach(o => {
      const b = el("button", "wi-row" + (o.selected ? " on" : ""), `<span>${esc(o.value)}</span><div class="track"><i data-w="${o.salary_usd / max * 100}"></i></div><em>${usd(o.salary_usd)}</em>`);
      b.type = "button";
      b.title = `Switch ${FIELD_LABEL[d.field].toLowerCase()} to ${o.value}`;
      b.onclick = () => setField(d.field, o.value);
      box.appendChild(b);
    });
    requestAnimationFrame(() => requestAnimationFrame(() => box.querySelectorAll("[data-w]").forEach(i => { i.style.width = i.dataset.w + "%"; })));
  } catch (e) { /* the estimate already shows the error */ }
}

async function sendFeedback() {
  const v = Number($("#actual").value), [lo, hi] = state.options.feedback_salary_usd;
  $("#err-feedback").textContent = "";
  if (!state.last) return;
  if (!(v >= lo && v <= hi)) { $("#err-feedback").textContent = `Enter a yearly salary between ${usd(lo)} and ${usd(hi)}.`; return; }
  try {
    const r = await call("/feedback", { prediction_id: state.last.prediction_id, actual_salary_usd: v });
    $("#fbForm").hidden = true;
    const done = $("#fbDone");
    done.hidden = false;
    done.textContent = `Thank you. ${usd(v)} was stored as a new labelled example (${r.feedback_waiting} new, the server retrains from ${r.needed_for_retraining}).`;
  } catch (e) { $("#err-feedback").textContent = (e.data && (e.data.error || (e.data.problems || [{}])[0].message)) || "Could not send the feedback."; }
}

/* ---------------- model lab ---------------- */
function log(text) {
  const ul = $("#log");
  ul.insertBefore(el("li", "", `${new Date().toLocaleTimeString("en-GB")}  ${esc(text)}`), ul.firstChild);
  while (ul.children.length > 6) ul.removeChild(ul.lastChild);
}

function renderHealth(h) {
  if (!h) return;
  state.health = h;
  $("#navVersion").textContent = h.retraining ? "retraining" : "model " + h.model_version;
  $("#navStatus").classList.toggle("busy", !!h.retraining);
  $("#stVersion").textContent = h.model_version;
  $("#stTrained").textContent = "trained " + h.trained_at.slice(5, 16) + (h.check_r2 != null ? `, check R² ${Number(h.check_r2).toFixed(3)}` : "");
  $("#stRows").textContent = h.training_rows.toLocaleString("en-US");
  $("#stFbRows").textContent = `${h.feedback_rows_in_model.toLocaleString("en-US")} of them from feedback`;
  $("#stWaiting").textContent = h.feedback_waiting.toLocaleString("en-US");
  $("#stMeter").style.width = Math.min(100, h.feedback_waiting / h.min_new_feedback * 100) + "%";
  $("#stNeeded").textContent = `${h.min_new_feedback} needed to retrain` + (h.feedback_quarantined ? `, ${h.feedback_quarantined.toLocaleString("en-US")} quarantined` : "");
  const s = h.next_check_in_s;
  $("#stNext").textContent = s == null ? "..." : s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`;
  const ev = h.check_every_s;
  $("#stCheck").textContent = ev >= 86400 ? "every day at midnight" : ev >= 3600 ? `every ${Math.round(ev / 3600)} h` : ev >= 120 ? `every ${Math.round(ev / 60)} min` : `every ${ev} s`;
}

const CURVE_COLORS = ["#ffffff", "#a9c3ff", "#7da5ff", "#5b8cff", "#dbe6ff"];
function drawCurves() {
  const seeds = Object.keys(state.curves).sort();
  if (!seeds.length) return;
  const all = seeds.flatMap(s => state.curves[s]), maxE = Math.max(12, ...seeds.map(s => state.curves[s].length));
  const lo = Math.min(...all), hi = Math.max(...all.slice(0, 400).filter((v, i) => true)), W = 640, H = 190, pad = 16;
  const y = v => H - pad - (Math.min(v, lo + (hi - lo)) - lo) / Math.max(1e-6, hi - lo) * (H - 2 * pad - 14);
  const x = i => pad + i / (maxE - 1) * (W - 2 * pad);
  let s = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  seeds.forEach((sd, k) => {
    const pts = state.curves[sd].map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    s += `<polyline points="${pts}" fill="none" stroke="${CURVE_COLORS[k % 5]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke" opacity=".95"/>`;
  });
  s += `</svg>`;
  $("#curves").innerHTML = s;
  $("#curveLegend").innerHTML = seeds.map((sd, k) => `<span><i style="background:${CURVE_COLORS[k % 5]}"></i>network ${Number(sd) + 1}: ${state.curves[sd].length} passes</span>`).join("");
}

function setCheck(id, passed, text) {
  const c = $(id);
  c.classList.remove("pass", "fail");
  if (passed != null) c.classList.add(passed ? "pass" : "fail");
  $("em", c).textContent = text || "";
}

async function refreshVersions() {
  try {
    const d = await call("/versions");
    $("#versions").innerHTML = d.versions.slice().reverse().map(v => {
      const g = v.gate || {}, status = v.status || "retired";
      return `<div class="version ${status}"><span class="tag">${status === "serving" ? "serving now" : status}</span><b>${v.version}</b>
        <span>${v.rows.toLocaleString("en-US")} rows, ${(v.feedback_rows || 0).toLocaleString("en-US")} from feedback</span>
        <span>check R² ${g.check_r2 != null ? Number(g.check_r2).toFixed(4) : "n/a"}</span><span>trained in ${v.train_seconds} s, ${v.created.slice(11, 16)}</span></div>`;
    }).join("");
  } catch (e) { /* ignore */ }
}

async function showDelta() {
  if (!state.beforeRetrain) return;
  const before = state.beforeRetrain, after = await estimate();
  if (!after) return;
  const diff = after.salary_usd - before.salary_usd, box = $("#delta");
  box.hidden = false;
  box.innerHTML = `The job in the form (${esc(state.job.job_title)}): <b>${usd(before.salary_usd)}</b> with ${before.model_version}, now <b>${usd(after.salary_usd)}</b> with ${after.model_version} (${diff >= 0 ? "+" : ""}${usd(diff).replace("$-", "-$")}).`;
}

function onEvent(e) {
  if (e.health) renderHealth(e.health);
  switch (e.type) {
    case "feedback_count": case "simulation_done":
      if (state.health) renderHealth({ ...state.health, feedback_waiting: e.feedback_waiting, feedback_quarantined: e.feedback_quarantined });
      if (e.type === "simulation_done") log(`simulator finished: ${e.sent.toLocaleString("en-US")} people reported a salary`);
      break;
    case "simulation_started": log(`simulator started (${e.scenario}): ${e.n.toLocaleString("en-US")} predictions, each followed by feedback`); break;
    case "retrain_started":
      state.curves = {}; state.beforeRetrain = state.last;
      $("#decision").hidden = true; $("#delta").hidden = true;
      setCheck("#gateA", null, ""); setCheck("#gateB", null, "");
      $("#liveState").textContent = `training candidate ${e.candidate} on ${e.rows.toLocaleString("en-US")} rows`;
      $("#curves").innerHTML = `<p class="curves-empty">Starting five networks, one process each.</p>`;
      $("#curveLegend").innerHTML = "";
      if (state.health) renderHealth({ ...state.health, retraining: true });
      log(`retraining started (${e.trigger}): ${e.feedback_train} feedback rows added, the newest ${e.feedback_holdout} held out for the gate`);
      break;
    case "training":
      if (e.epoch) { (state.curves[e.seed] = state.curves[e.seed] || []).push(e.val_loss); drawCurves(); }
      break;
    case "training_done":
      $("#liveState").textContent = `five networks trained in ${e.seconds} s, checking the gate`;
      break;
    case "gate":
      setCheck("#gateA", e.check_passed, `candidate ${e.check_r2.toFixed(4)}, served ${e.check_r2_served.toFixed(4)} (allowed drop ${e.tolerance})`);
      setCheck("#gateB", e.feedback_passed, e.feedback_r2 == null ? `only ${e.feedback_rows} rows, not compared`
        : `${e.feedback_rows} rows: average error ${usd(e.feedback_mae_usd)} against ${usd(e.feedback_mae_usd_served)} served (z = ${e.feedback_z})`);
      break;
    case "decision": {
      const box = $("#decision");
      box.hidden = false;
      box.className = "decision " + e.decision;
      box.innerHTML = e.decision === "promoted"
        ? `Promoted. The server now answers with ${e.serving}.<span>The swap happened without a restart; the previous version stays in the registry.</span>`
        : `Rejected. The server keeps ${e.serving}.<span>${e.quarantined.toLocaleString("en-US")} new feedback rows were set aside for review and will not be used again.</span>`;
      $("#liveState").textContent = `finished in ${e.seconds} s`;
      log(`gate decision: ${e.decision} (${e.candidate})`);
      refreshVersions();
      if (e.decision === "promoted") showDelta();
      break;
    }
    case "retrain_skipped": log(`no retraining: ${e.feedback_waiting} new feedback rows, ${e.needed} needed`); break;
    case "schedule_check": log(`scheduled check: ${e.feedback_waiting} new feedback rows, ${e.needed} needed, nothing to do`); break;
    case "retrain_failed": log("retraining failed: " + e.error); break;
    case "reset": log("demo reset to the first version"); refreshVersions(); $("#decision").hidden = true; $("#delta").hidden = true; if (state.estimated) estimate(); break;
  }
}

function connectEvents() {
  // live stream first; some proxies hold streams back, so if nothing arrives in 3 s ask for the same events instead
  let alive = false;
  const es = new EventSource(API + "/events");
  es.onmessage = m => { alive = true; onEvent(JSON.parse(m.data)); };
  es.onerror = () => { if (alive) $("#navVersion").textContent = "reconnecting"; };
  setTimeout(() => { if (!alive) { es.close(); pollEvents(); } }, 3000);
}

async function pollEvents() {
  let after = -1;
  for (;;) {
    try {
      const d = await (await fetch(API + "/events/poll?after=" + after, { cache: "no-store" })).json();
      d.events.forEach(onEvent);
      after = d.last;
    } catch (err) { after = -1; $("#navVersion").textContent = "reconnecting"; }
    await new Promise(ok => setTimeout(ok, 700));
  }
}

function labError(e) { $("#err-lab").textContent = e ? (e.status === 401 ? "The admin token is missing or wrong." : (e.data && e.data.error) || (e.data && e.data.reason) || "The server refused the request.") : ""; }

function tokenChanged() {
  state.token = $("#token").value;
  localStorage.setItem("paylensAdminToken", state.token);
  $("#tokenState").textContent = state.token ? "saved in this browser" : "needed for the buttons below";
}

async function simulate(scenario) {
  labError(null);
  const body = { scenario, n: scenario === "poison" ? 3000 : scenario === "replay" ? 1000 : 400 };
  if (scenario === "shift") { body.job_title = $("#shiftTitle").value.trim() || "AI Agent Engineer"; body.percent = Number($("#shiftPct").value) || 40; }
  try { await call("/demo/simulate", body, true); } catch (e) { labError(e); }
}

/* ---------------- start ---------------- */
document.addEventListener("mousemove", e => {
  const g = e.target.closest && e.target.closest(".glass");
  if (!g) return;
  const r = g.getBoundingClientRect();
  g.style.setProperty("--mx", e.clientX - r.left + "px");
  g.style.setProperty("--my", e.clientY - r.top + "px");
});

window.addEventListener("DOMContentLoaded", async () => {
  const io = new IntersectionObserver(es => es.forEach((x, i) => { if (x.isIntersecting) { setTimeout(() => x.target.classList.add("in"), i * 90); io.unobserve(x.target); } }), { threshold: .12 });
  document.querySelectorAll(".reveal").forEach(n => io.observe(n));
  $("#go").onclick = estimate;
  $("#title").addEventListener("keydown", e => { if (e.key === "Enter") estimate(); });
  $("#country").addEventListener("change", () => { if (state.estimated) estimate(); });
  $("#pasteToggle").onclick = () => { $("#pasteBox").hidden = !$("#pasteBox").hidden; };
  $("#parseGo").onclick = parsePost;
  $("#sendFb").onclick = sendFeedback;
  $("#actual").addEventListener("keydown", e => { if (e.key === "Enter") sendFeedback(); });
  $("#token").value = state.token; tokenChanged();
  $("#token").addEventListener("input", tokenChanged);
  document.querySelectorAll("[data-sim]").forEach(b => { b.onclick = () => simulate(b.dataset.sim); });
  $("#retrainNow").onclick = async () => { labError(null); $("#decision").hidden = true; $("#delta").hidden = true; try { const r = await call("/retrain", null, true); if (!r.started) labError({ data: r }); } catch (e) { labError(e); } };
  $("#resetDemo").onclick = async () => { labError(null); try { await call("/demo/reset", null, true); } catch (e) { labError(e); } };
  try {
    await loadOptions();
    renderHealth(await call("/health"));
    refreshVersions();
    connectEvents();
    setInterval(async () => { try { renderHealth(await call("/health")); } catch (e) { /* server restarting */ } }, 1000);
  } catch (e) { showErrors(e); }
});
