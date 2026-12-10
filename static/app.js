/* Mortgage Decision Explainer: client. Talks to /api/meta and /api/explain. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, html = "") => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (html) n.innerHTML = html;
  return n;
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p, d = 0) => `${(p * 100).toFixed(d)}%`;
const pts = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} pts`;
const money = (v) => Number(v).toLocaleString("en-US", { maximumFractionDigits: 0 });

const SHORT = {
  lien_status: { 1: "First", 2: "Second" },
  construction_method: { 1: "Site-built", 2: "Manufactured" },
  occupancy_type: { 1: "Main home", 2: "Second home", 3: "Investment" },
};
const YES_NO = ["has_co_applicant", "submission_of_application", "adjustable_rate", "interest_only_payment",
                "open_end_line_of_credit", "business_or_commercial_purpose"];
const SELECTS = ["loan_type", "aus", "credit_score_model"];
const SEGMENTED = ["lien_status", "construction_method", "occupancy_type", ...YES_NO];
const MONEY = ["loan_amount", "property_value", "income"];
const ICONS = {
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/></svg>',
  cross: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 9 6 6m0-6-6 6"/></svg>',
  up: '<svg viewBox="0 0 24 24"><path d="M12 19V5m-6 6 6-6 6 6"/></svg>',
  down: '<svg viewBox="0 0 24 24"><path d="M12 5v14m-6-6 6 6 6-6"/></svg>',
  warn: '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
};

const state = { meta: null, result: null, timer: null, requestId: 0, example: null };

/* ------------------------------------------------------------------ setup */
async function init() {
  state.meta = await (await fetch("/api/meta")).json();
  const f = state.meta.fields;

  for (const name of SELECTS) {
    const s = $(`#${name}`);
    for (const [code, label] of Object.entries(f.categorical[name].options)) s.append(new Option(label, code));
    s.value = String(f.categorical[name].default);
  }
  for (const m of f.metros) $("#metro").append(new Option(m, m));

  for (const name of SEGMENTED) {
    const options = f.categorical[name].options;
    const entries = YES_NO.includes(name) ? [["0", "No"], ["1", "Yes"]] : Object.entries(options).map(([c, l]) => [c, SHORT[name]?.[c] ?? l]);
    buildSegmented(name, entries, String(f.categorical[name].default), name in SHORT ? options : null);
  }
  buildSegmented("neighborhood", f.neighborhoods.map((n) => [n, n.split(" ")[0]]), "Middle (80-120%)",
                 Object.fromEntries(f.neighborhoods.map((n) => [n, n])));

  const dti = $("#dti");
  dti.max = f.dti_options.length - 1;
  dti.addEventListener("input", () => { $("#dti-out").textContent = f.dti_options[dti.value].label; dti.setAttribute("aria-valuetext", f.dti_options[dti.value].label); });

  setValues({ loan_amount: 350000, property_value: 425000, income: 110000, debt_to_income_ratio: 36, loan_term: 360,
              metro: "Phoenix-Mesa-Chandler", neighborhood: "Middle (80-120%)", ltv_override: null });

  buildExamples();
  buildModelCard();
  $("#limitations").innerHTML = state.meta.limitations.map((t) => `<li>${md(t)}</li>`).join("");

  // events
  const form = $("#form");
  form.addEventListener("submit", (e) => { e.preventDefault(); run(); });
  form.addEventListener("input", onEdit);
  form.addEventListener("change", onEdit);
  for (const name of MONEY) {
    const i = $(`#${name}`);
    i.addEventListener("blur", () => { const v = parseMoney(i.value); if (v !== null) i.value = money(v); });
  }
  $("#ltv-edit").addEventListener("click", () => {
    const box = $("#ltv-override-box"), open = box.hidden;
    box.hidden = !open; $("#ltv-edit").setAttribute("aria-expanded", String(open));
    $("#ltv-edit").textContent = open ? "Done" : "Edit";
    if (open) $("#ltv_override").focus();
  });
  $("#reseed").addEventListener("click", reseed);
  setupTabs();
  setupTooltip();

  // deep link: /?example=N opens example N (1-based)
  const params = new URLSearchParams(location.search);
  const n = Number(params.get("example"));
  if (n >= 1 && n <= state.meta.examples.length) document.querySelectorAll(".chip")[n - 1].click();
  const tab = params.get("tab");                       // ?tab=lime | agree | input
  if (tab && $(`#tab-${tab}`)) $(`#tab-${tab}`).click();
}

function buildSegmented(name, entries, selected, titles) {
  const box = $(`.segmented[data-name="${name}"]`);
  box.innerHTML = entries.map(([value, label]) => `
    <label${titles ? ` title="${esc(titles[value])}"` : ""}>
      <input type="radio" name="${name}" value="${esc(value)}"${value === selected ? " checked" : ""}>
      <span>${esc(label)}</span>
    </label>`).join("");
}

function buildExamples() {
  const box = $("#example-chips");
  state.meta.examples.forEach((ex, i) => {
    const b = el("button", { type: "button", class: "chip", "aria-pressed": "false" },
      `<span class="dot ${ex.actual}" aria-hidden="true"></span>${esc(ex.title)}<span class="sr">, actually ${ex.actual}</span>`);
    b.title = `Real test application, actually ${ex.actual} by the lender`;
    b.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      state.example = ex;
      setValues(ex.values);
      run();
    });
    box.append(b);
  });
}

function buildModelCard() {
  const m = state.meta.model;
  $("#model-stats").innerHTML = [
    ["Accuracy", pct(m.metrics.accuracy, 1), `on ${money(m.test_size)} unseen applications`],
    ["ROC-AUC", m.metrics.roc_auc.toFixed(3), "0.5 = random, 1 = perfect"],
    ["PR-AUC", m.metrics.pr_auc.toFixed(3), `random = ${m.denial_rate.toFixed(2)}`],
    ["Precision", pct(m.metrics.precision), "predicted denials that were denied"],
  ].map(statHTML).join("");
  const check = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4.5 4.5L19 7"/></svg>';
  $("#trust").innerHTML = [
    `<b>${pct(m.metrics.accuracy)}</b> accurate on ${money(m.test_size)} applications it never saw`,
    `ROC-AUC <b>${m.metrics.roc_auc.toFixed(2)}</b>`,
    `Explanations checked against lenders' real denial reasons`,
  ].map((t) => `<li>${check}<span>${t}</span></li>`).join("");
  $("#model-threshold").textContent = `Decision line: ${pct(m.threshold, 1)} denial risk (maximises F1 on training data; only ${pct(m.denial_rate)} of applications are denied, so 50% would miss most denials).`;
  $("#model-facts").innerHTML = [
    `<b>Data:</b> HMDA public mortgage records, Arizona 2025, home-purchase applications that were approved or denied (${money(m.train_size + m.test_size)} applications).`,
    `<b>Model:</b> ${m.name} with ${m.n_features} features, tuned with 5-fold cross-validation and chosen over logistic regression, random forest and an FT-Transformer.`,
    `<b>Excluded:</b> race, ethnicity, sex and age (illegal in US lending), and every field only known after the decision (interest rate, fees, denial reasons).`,
    `<b>Explanations:</b> SHAP: ${esc(m.explainers.shap)}. LIME: ${esc(m.explainers.lime)}.`,
    `<b>Serving:</b> the server loads saved artifacts and never retrains. Trained ${m.trained_at}.`,
  ].map((t) => `<li>${t}</li>`).join("");
}

/* ------------------------------------------------------------------ form values */
function parseMoney(s) {
  const d = String(s).replace(/[^0-9.]/g, "");
  return d === "" ? null : Math.round(Number(d));
}

function setValues(v) {
  const f = state.meta.fields;
  for (const name of MONEY) if (v[name] != null) $(`#${name}`).value = money(v[name]);
  if (v.loan_term != null) {
    const sel = $("#loan_term");
    if (![...sel.options].some((o) => Number(o.value) === Number(v.loan_term)))
      sel.append(new Option(`${v.loan_term} months`, String(v.loan_term)));
    sel.value = String(Number(v.loan_term));
  }
  if (v.debt_to_income_ratio != null) {
    const i = f.dti_options.findIndex((o) => o.value === v.debt_to_income_ratio);
    $("#dti").value = i >= 0 ? i : 0;
    $("#dti").dispatchEvent(new Event("input"));
  }
  if (v.metro) $("#metro").value = v.metro;
  for (const name of SELECTS) if (v[name] != null) $(`#${name}`).value = String(v[name]);
  for (const name of [...SEGMENTED, "neighborhood"]) {
    if (v[name] == null) continue;
    const r = document.querySelector(`input[name="${name}"][value="${CSS.escape(String(v[name]))}"]`);
    if (r) r.checked = true;
  }
  $("#ltv_override").value = v.ltv_override ?? "";
  updateLTV();
}

function readValues() {
  const radio = (n) => document.querySelector(`input[name="${n}"]:checked`)?.value;
  const v = {
    loan_amount: parseMoney($("#loan_amount").value), property_value: parseMoney($("#property_value").value),
    income: parseMoney($("#income").value), loan_term: Number($("#loan_term").value),
    debt_to_income_ratio: state.meta.fields.dti_options[$("#dti").value].value,
    metro: $("#metro").value, neighborhood: radio("neighborhood"),
    ltv_override: $("#ltv_override").value === "" ? null : Number($("#ltv_override").value),
  };
  for (const n of SELECTS) v[n] = Number($(`#${n}`).value);
  for (const n of SEGMENTED) v[n] = Number(radio(n));
  return v;
}

function updateLTV() {
  const loan = parseMoney($("#loan_amount").value), prop = parseMoney($("#property_value").value);
  const o = $("#ltv_override").value;
  let text = "–";
  if (o !== "") text = `${Number(o).toFixed(1)}% (entered)`;
  else if (loan && prop) text = `${((100 * loan) / prop).toFixed(1)}%`;
  $("#ltv-value").textContent = text;
}

function clientErrors(v) {
  const e = {};
  if (!v.loan_amount) e.loan_amount = "Enter the loan amount.";
  if (!v.property_value) e.property_value = "Enter the property value.";
  if (v.income === null) e.income = "Enter the annual income (0 if none).";
  return e;
}

function showErrors(errors) {
  document.querySelectorAll(".field.invalid").forEach((f) => f.classList.remove("invalid"));
  document.querySelectorAll(".error").forEach((p) => (p.textContent = ""));
  for (const [name, msg] of Object.entries(errors)) {
    const p = $(`#${name}-error`);
    if (p) { p.textContent = msg; p.closest(".field")?.classList.add("invalid"); }
    else showWarnings([msg]);
  }
  const first = Object.keys(errors)[0];
  if (first) $(`#${first}`)?.focus();
}

function onEdit(e) {
  if (e.target.closest(".seed-row")) return;
  updateLTV();
  if (e.target.dataset.money !== undefined && e.type === "input") return void debounce();
  document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", "false"));
  debounce();
}

function debounce() {
  if (!state.result) return;             // live updates start after the first decision
  clearTimeout(state.timer);
  state.timer = setTimeout(run, 450);
}

/* ------------------------------------------------------------------ API */
async function run(seed) {
  const v = readValues();
  const ce = clientErrors(v);
  showErrors(ce);
  if (Object.keys(ce).length) return;
  if (seed !== undefined) v.seed = seed;

  const id = ++state.requestId;
  setBusy(true);
  try {
    const res = await fetch("/api/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(v) });
    const data = await res.json();
    if (id !== state.requestId) return;   // a newer request superseded this one
    if (res.status === 422) { showErrors(data.errors || {}); return; }
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (seed !== undefined) return data;
    state.result = data;
    render(data);
  } catch (err) {
    showWarnings([`Something went wrong: ${err.message}. Please try again.`]);
  } finally {
    if (id === state.requestId) setBusy(false);
  }
}

function setBusy(b) {
  $("#submit").classList.toggle("loading", b);
  $("#results").classList.toggle("busy", b);
  $("#results").setAttribute("aria-busy", String(b));
}

/* ------------------------------------------------------------------ render */
function render(d) {
  const first = $("#result").hidden;
  $("#empty").hidden = true;
  $("#result").hidden = false;
  $("#details").hidden = false;
  showWarnings(d.warnings);
  renderVerdict(d.prediction);
  renderReasons(d.reasons);
  renderShap(d.shap);
  renderLime(d.lime);
  renderAgreement(d.agreement);
  $("#inputs").innerHTML = d.inputs.map((r) => `<tr><td>${esc(r.label)}</td><td>${esc(r.value)}</td></tr>`).join("");
  if (first && window.innerWidth < 980) $("#results").scrollIntoView({ block: "start" });
}

function showWarnings(list) {
  $("#warnings").innerHTML = (list || []).map((w) => `<div class="warning" role="status">${ICONS.warn}<span>${esc(w)}</span></div>`).join("");
}

function renderVerdict(p) {
  const denied = p.label === "denied";
  const color = denied ? "var(--bad)" : "var(--good)";
  const main = denied ? p.p_denied : p.p_approved;            // the number matches the verdict
  const word = denied ? "denial" : "approval";
  const other = denied
    ? `Chance of approval ${pct(p.p_approved, 1)}. A typical applicant's denial risk is ${pct(p.base_rate, 1)}.`
    : `Denial risk ${pct(p.p_denied, 1)}, compared with ${pct(p.base_rate, 1)} for a typical applicant.`;
  const r = 54, c = 2 * Math.PI * r, off = c * (1 - main);
  $("#verdict").innerHTML = `
    <svg class="gauge" viewBox="0 0 132 132" role="img" aria-label="${pct(main)} chance of ${word}">
      <circle class="gauge-track" cx="66" cy="66" r="${r}"/>
      <circle class="gauge-value" cx="66" cy="66" r="${r}" stroke="${color}" stroke-dasharray="${c}" stroke-dashoffset="${off}" transform="rotate(-90 66 66)"/>
      <text class="gauge-text" x="66" y="64" text-anchor="middle">${pct(main)}</text>
      <text class="gauge-sub" x="66" y="81" text-anchor="middle">chance of</text>
      <text class="gauge-sub" x="66" y="94" text-anchor="middle">${word}</text>
    </svg>
    <div>
      <span class="status ${denied ? "denied" : "approved"}">${denied ? ICONS.cross : ICONS.check}${denied ? "Likely denied" : "Likely approved"}</span>
      <h2>${pct(main)} chance of ${word}</h2>
      <p class="verdict-sub">${other}</p>
      <div class="meter" role="img" aria-label="Denial risk ${pct(p.p_denied, 1)}; decision line ${pct(p.threshold)}">
        <div class="meter-threshold" style="left:${p.threshold * 100}%"></div>
        <div class="meter-marker" style="left:${Math.min(Math.max(p.p_denied * 100, 1), 99)}%"></div>
      </div>
      <div class="meter-legend"><span>0% denial risk</span><span>Decision line ${pct(p.threshold)}: above it, the model predicts denial</span><span>100%</span></div>
    </div>`;
}

function renderReasons(rs) {
  const all = [...rs.raises, ...rs.lowers];
  const max = Math.max(1, ...all.map((r) => Math.abs(r.points)));
  const col = (title, list, up) => `
    <div class="reason-col">
      <h3><span class="tag ${up ? "up" : "down"}" aria-hidden="true">${up ? ICONS.up : ICONS.down}</span>${title}</h3>
      ${list.length ? list.map((r) => `
        <div class="reason">
          <div class="reason-top"><span class="reason-name">${esc(r.label)}</span><span class="reason-pts ${up ? "up" : "down"}">${pts(r.points)}</span></div>
          <div class="reason-val">${esc(r.value)}</div>
          <div class="reason-bar"><i style="width:${(100 * Math.abs(r.points)) / max}%;background:${up ? "var(--raises)" : "var(--lowers)"}"></i></div>
        </div>`).join("") : `<p class="none">No factor moves the risk by more than 0.5 points in this direction.</p>`}
    </div>`;
  $("#reasons").innerHTML = col("Raising the denial risk", rs.raises, true) + col("Lowering the denial risk", rs.lowers, false);
}

function statHTML([label, value, note]) {
  return `<div class="stat"><div class="stat-label">${label}</div><div class="stat-value">${value}</div>${note ? `<div class="stat-note">${note}</div>` : ""}</div>`;
}

function renderShap(s) {
  $("#shap-stats").innerHTML = [
    ["Baseline E[f(X)]", s.base_value.toFixed(4), "average prediction"],
    ["Baseline + Σ SHAP", s.reconstructed.toFixed(6), "reconstructed output"],
    ["Model output f(x)", s.model_output.toFixed(6), "XGBoost prediction"],
    ["|Reconstruction error|", s.abs_error.toExponential(1), "≈ 0: SHAP is exact"],
    ["Scale", "Probability", "of denial"],
  ].map(statHTML).join("");
  $("#shap-chart").innerHTML = legend() + waterfallSVG(s);
}

function renderLime(l) {
  $("#lime-stats").innerHTML = [
    ["Local fidelity R²", l.fidelity_r2.toFixed(3), "weighted, on perturbed samples"],
    ["Surrogate prediction", l.surrogate_prediction.toFixed(3), "LIME's linear model at x"],
    ["Black-box prediction", l.model_prediction.toFixed(3), "XGBoost at x"],
    ["Gap", Math.abs(l.surrogate_prediction - l.model_prediction).toFixed(3), "|surrogate − black box|"],
    ["Setup", `${money(l.num_samples)} samples`, `kernel width ${l.kernel_width}, seed ${l.seed}`],
  ].map(statHTML).join("");
  $("#lime-note").innerHTML = l.fidelity_r2 < 0.5
    ? `<div class="callout">Low fidelity (R² = ${l.fidelity_r2.toFixed(2)}): a straight-line model only partly imitates XGBoost here, because XGBoost combines features non-linearly. Treat LIME's ranking as indicative; SHAP's contributions are exact.</div>` : "";
  $("#lime-chart").innerHTML = legend() + limeSVG(l.rules);
}

function renderAgreement(a) {
  $("#agree-stats").innerHTML = [
    ["Top-3 agreement", pct(a.top3_agreement), `${a.shared.length} of 3 features shared`],
    ["Direction agreement", a.directional_agreement == null ? "n/a" : pct(a.directional_agreement), "among shared features"],
  ].map(statHTML).join("");
  const list = (title, items) => `<div><h3>${title}</h3><ol>${items.map((i) =>
    `<li class="${i.shared ? "shared" : ""}">${esc(i.label)} <span class="badge">${i.direction === "raises" ? "↑ raises" : "↓ lowers"}</span></li>`).join("")}</ol></div>`;
  $("#top3").innerHTML = list("SHAP top 3", a.top_shap) + list("LIME top 3", a.top_lime);
  $("#agree-chart").innerHTML = `<div class="legend"><span><i style="background:var(--series-1)"></i>SHAP</span><span><i style="background:var(--series-2)"></i>LIME</span><span>Bars right = raises the risk, left = lowers it (share of total importance)</span></div>` + compareSVG(a.compare);
}

async function reseed() {
  const seed = Number($("#seed").value);
  if (!Number.isInteger(seed) || seed < 0) return;
  const before = state.result.lime;
  const d = await run(seed);
  if (!d) return;
  state.result = d;
  renderLime(d.lime);
  renderAgreement(d.agreement);
  const top = (l) => l.rules.slice(0, 3).map((r) => esc(r.label)).join(", ");
  let out = $("#seed-result");
  if (!out) { out = el("p", { class: "seed-result", id: "seed-result" }); $(".seed-row").after(out); }
  out.innerHTML = `Seed ${before.seed}: <b>${top(before)}</b> (R² ${before.fidelity_r2.toFixed(3)}) → seed ${seed}: <b>${top(d.lime)}</b> (R² ${d.lime.fidelity_r2.toFixed(3)})`;
}

/* ------------------------------------------------------------------ charts (SVG) */
const W = 900, LABEL = 330, PAD_R = 80, ROW = 34;
const legend = () => `<div class="legend"><span><i style="background:var(--raises)"></i>Raises the denial risk</span><span><i style="background:var(--lowers)"></i>Lowers the denial risk</span></div>`;
const truncate = (s, n = 44) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

function scale(lo, hi, a, b) { return (v) => a + ((v - lo) / (hi - lo || 1)) * (b - a); }
function niceTicks(lo, hi, n = 5) {
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n || 1)));
  const err = ((hi - lo) / n) / step;
  const s = step * (err >= 7 ? 10 : err >= 3 ? 5 : err >= 1.5 ? 2 : 1);
  const out = [];
  for (let t = Math.ceil(lo / s) * s; t <= hi + 1e-12; t += s) out.push(+t.toFixed(10));
  return out;
}

function waterfallSVG(s, maxRows = 10) {
  const c = s.contributions;
  const top = c.slice(0, maxRows - 1);
  const rest = c.slice(maxRows - 1);
  const rows = top.map((r) => ({ label: `${r.label} = ${r.value}`, phi: r.phi }));
  if (rest.length) rows.push({ label: `${rest.length} other features`, phi: rest.reduce((a, r) => a + r.phi, 0) });
  // cumulative from the baseline, bottom row first (largest effect at the top)
  let cum = s.base_value;
  const placed = rows.slice().reverse().map((r) => { const start = cum; cum += r.phi; return { ...r, start, end: cum }; }).reverse();
  const vals = [s.base_value, s.model_output, ...placed.flatMap((r) => [r.start, r.end])];
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.06 || 0.01; lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const H = placed.length * ROW + 70, x = scale(lo, hi, LABEL, W - PAD_R);
  let g = "";
  for (const t of niceTicks(lo, hi)) g += `<line x1="${x(t)}" x2="${x(t)}" y1="20" y2="${H - 36}" stroke="#eef0f3"/><text x="${x(t)}" y="${H - 18}" text-anchor="middle" font-size="12" fill="#5d6679">${pct(t, t < 0.1 ? 1 : 0)}</text>`;
  placed.forEach((r, i) => {
    const y = 24 + i * ROW, up = r.phi >= 0;
    const x0 = x(Math.min(r.start, r.end)), w = Math.max(2, Math.abs(x(r.end) - x(r.start)));
    const tip = `${r.label}: ${pts(r.phi * 100)} (from ${pct(r.start, 1)} to ${pct(r.end, 1)})`;
    g += `<g data-tip="${esc(tip)}" tabindex="0" aria-label="${esc(tip)}">
      <rect x="0" y="${y - 4}" width="${W}" height="${ROW}" fill="transparent"/>
      <text x="${LABEL - 12}" y="${y + 15}" text-anchor="end" font-size="13" fill="#344054">${esc(truncate(r.label))}</text>
      <rect x="${x0}" y="${y}" width="${w}" height="${ROW - 12}" rx="4" fill="${up ? "#ec4647" : "#257de0"}"/>
      <text x="${Math.max(x(r.start), x(r.end)) + 6}" y="${y + 15}" font-size="12" font-weight="600" fill="#344054">${pts(r.phi * 100)}</text></g>`;
  });
  const yb = 16, ye = H - 36;
  g += `<line x1="${x(s.base_value)}" x2="${x(s.base_value)}" y1="${yb}" y2="${ye}" stroke="#5d6679" stroke-dasharray="4 4"/>
        <line x1="${x(s.model_output)}" x2="${x(s.model_output)}" y1="${yb}" y2="${ye}" stroke="#101828" stroke-width="1.5"/>
        <text x="${x(s.model_output)}" y="12" font-size="11.5" font-weight="600" fill="#101828" text-anchor="middle">prediction ${pct(s.model_output, 1)}</text>
        <text x="${x(s.base_value)}" y="${H - 2}" font-size="11.5" fill="#5d6679" text-anchor="middle">baseline ${pct(s.base_value, 1)} (start)</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="SHAP waterfall from the baseline to the prediction">${g}</svg>`;
}

function limeSVG(rules) {
  const max = Math.max(...rules.map((r) => Math.abs(r.weight)), 1e-6);
  const H = rules.length * ROW + 40, mid = LABEL + (W - PAD_R - LABEL) / 2, x = scale(-max * 1.15, max * 1.15, LABEL, W - PAD_R);
  let g = `<line x1="${mid}" x2="${mid}" y1="8" y2="${H - 26}" stroke="#5d6679"/>`;
  rules.forEach((r, i) => {
    const y = 12 + i * ROW, up = r.weight >= 0, x0 = Math.min(x(0), x(r.weight)), w = Math.max(2, Math.abs(x(r.weight) - x(0)));
    const tip = `${r.rule}: weight ${r.weight >= 0 ? "+" : ""}${r.weight.toFixed(3)} (${up ? "raises" : "lowers"} the denial risk)`;
    g += `<g data-tip="${esc(tip)}" tabindex="0" aria-label="${esc(tip)}">
      <rect x="0" y="${y - 4}" width="${W}" height="${ROW}" fill="transparent"/>
      <text x="${LABEL - 12}" y="${y + 15}" text-anchor="end" font-size="13" fill="#344054">${esc(truncate(r.rule))}</text>
      <rect x="${x0}" y="${y}" width="${w}" height="${ROW - 12}" rx="4" fill="${up ? "#ec4647" : "#257de0"}"/>
      <text x="${up ? x(r.weight) + 6 : x(r.weight) - 6}" y="${y + 15}" font-size="12" font-weight="600" fill="#344054" text-anchor="${up ? "start" : "end"}">${r.weight >= 0 ? "+" : "−"}${Math.abs(r.weight).toFixed(3)}</text></g>`;
  });
  g += `<text x="${mid}" y="${H - 6}" text-anchor="middle" font-size="12" fill="#5d6679">LIME weight (probability units)</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="LIME local surrogate weights">${g}</svg>`;
}

function compareSVG(items) {
  const sS = items.reduce((a, r) => a + Math.abs(r.shap), 0) || 1, sL = items.reduce((a, r) => a + Math.abs(r.lime), 0) || 1;
  const rows = items.map((r) => ({ ...r, s: r.shap / sS, l: r.lime / sL }));
  const max = Math.max(...rows.flatMap((r) => [Math.abs(r.s), Math.abs(r.l)]), 1e-6);
  const RH = 40, H = rows.length * RH + 30, mid = LABEL + (W - PAD_R - LABEL) / 2, x = scale(-max * 1.1, max * 1.1, LABEL, W - PAD_R);
  let g = `<line x1="${mid}" x2="${mid}" y1="4" y2="${H - 22}" stroke="#5d6679"/>`;
  rows.forEach((r, i) => {
    const y = 8 + i * RH;
    const bar = (v, dy, color, name) => `<rect x="${Math.min(x(0), x(v))}" y="${y + dy}" width="${Math.max(1.5, Math.abs(x(v) - x(0)))}" height="13" rx="3" fill="${color}"><title>${name}: ${pct(v, 1)}</title></rect>`;
    const tip = `${r.label}: SHAP ${pct(r.s, 1)}, LIME ${pct(r.l, 1)} of total importance`;
    g += `<g data-tip="${esc(tip)}" tabindex="0" aria-label="${esc(tip)}"><rect x="0" y="${y - 2}" width="${W}" height="${RH}" fill="transparent"/>
      <text x="${LABEL - 12}" y="${y + 19}" text-anchor="end" font-size="13" fill="#344054">${esc(truncate(r.label))}</text>
      ${bar(r.s, 2, "#257de0", "SHAP")}${bar(r.l, 17, "#f47230", "LIME")}</g>`;
  });
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="SHAP versus LIME importance">${g}</svg>`;
}

/* ------------------------------------------------------------------ tabs + tooltip */
function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const select = (t) => {
    tabs.forEach((x) => {
      const on = x === t;
      x.setAttribute("aria-selected", String(on));
      x.tabIndex = on ? 0 : -1;
      $(`#${x.getAttribute("aria-controls")}`).hidden = !on;
    });
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      const n = tabs[(i + d + tabs.length) % tabs.length];
      select(n); n.focus();
    });
  });
}

function setupTooltip() {
  const tip = $("#tooltip");
  const show = (target, x, y) => {
    tip.textContent = target.dataset.tip; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(x + 14, window.innerWidth - r.width - 8)}px`;
    tip.style.top = `${Math.max(8, y - r.height - 10)}px`;
  };
  document.addEventListener("mousemove", (e) => {
    const t = e.target.closest("[data-tip]");
    if (t) show(t, e.clientX, e.clientY); else tip.hidden = true;
  });
  document.addEventListener("focusin", (e) => {
    const t = e.target.closest("[data-tip]");
    if (!t) return void (tip.hidden = true);
    const r = t.getBoundingClientRect();
    show(t, r.left + r.width / 2, r.top);
  });
}

function md(s) { return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>"); }

init().catch((e) => showWarnings([`Could not load the model: ${e.message}`]));
