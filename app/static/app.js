const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = (v) => (v === "" || v == null ? null : Number(v));
const api = async (path, body) => {
  const res = await fetch("/api" + path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (res.status === 401 && !path.startsWith("/auth/")) { showLogin(); throw new Error("Please sign in"); }
  if (!res.ok) { const t = await res.text(); let msg = t; try { msg = JSON.parse(t).detail || t; } catch (e) {} throw new Error(String(msg).slice(0, 300)); }
  return res.json();
};
const FTYPE = {none:"No problem", diverged_nan:"Loss NaN / exploded", oom:"Out of GPU memory", no_learning:"Did not learn",
  overfitting:"Overfitting", data_leakage:"Data leakage", label_mismatch:"Labels vs output size",
  shape_mismatch:"Shape mismatch", class_imbalance:"Class imbalance", other:"Other"};
const METRIC = {val_acc:"val accuracy", test_acc:"test accuracy", accuracy:"accuracy", f1:"F1", auc:"AUC", pr_auc:"PR AUC",
  recall:"recall", map:"mAP", bleu:"BLEU", rouge_l:"ROUGE-L", wer:"WER", rmse:"RMSE", val_loss:"val loss"};
const fmtMetric = (m) => !m ? "" : (m.value <= 1 && !/loss|wer|rmse/.test(m.name) ? (m.value * 100).toFixed(1) + "%" : m.value) + " " + (METRIC[m.name] || m.name);
const inr = (v) => v == null ? "" : "₹" + Math.round(v).toLocaleString("en-IN");
let FIXES = {};
let USE_MEMORY = true;
try { USE_MEMORY = localStorage.getItem("runmemory.memory") !== "off"; } catch (e) {}
function applyMemoryToggle() {
  $("memToggle").checked = USE_MEMORY;
  $("memLabel").textContent = USE_MEMORY ? "Memory ON" : "Memory OFF";
  $("memToggle").parentElement.classList.toggle("off", !USE_MEMORY);
  $("memOffBanner").style.display = USE_MEMORY ? "none" : "block";
}
$("memToggle").onchange = () => { USE_MEMORY = $("memToggle").checked; try { localStorage.setItem("runmemory.memory", USE_MEMORY ? "on" : "off"); } catch (e) {} applyMemoryToggle(); };
applyMemoryToggle();
async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
  catch (e) { btn.textContent = "Select and copy the code above"; }
}

/* ---------- tabs & status ---------- */
document.querySelectorAll("#nav button").forEach((b) => b.onclick = () => showTab(b.dataset.tab));
function showTab(t) {
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  document.querySelectorAll("main > section").forEach((s) => s.classList.toggle("active", s.id === t));
  if (t === "models") loadRuns();
  if (t === "docs") loadDocs();
  if (t === "dash") loadDash();
  if (t === "learned") loadLearned();
  if (t === "map") loadMap();
}
async function loadStatus() {
  try {
    const s = await api("/status");
    $("chips").innerHTML =
      `<span class="chip ${s.memory_backend === "hindsight" ? "ok" : "warn"}">Memory: ${esc(s.memory_label)}</span>` +
      `<span class="chip ${s.llm !== "none" ? (s.llm_error ? "warn" : "ok") : ""}" title="${esc(s.llm_error || "")}">LLM: ${esc(s.llm_label)}${s.llm_error ? " (error)" : ""}</span>` +
      `<span class="chip">${s.runs} runs · ${s.documents ?? 0} docs</span>`;
  } catch (e) { $("chips").innerHTML = `<span class="chip warn">Server unreachable</span>`; }
}
const busy = (btn, on, label) => { if (!btn.dataset.label) btn.dataset.label = btn.textContent; btn.disabled = on; btn.innerHTML = on ? `<span class="spin"></span>${label}` : btn.dataset.label; };

/* ---------- shared pieces ---------- */
function docLinks(docs) {
  return (docs || []).map((d) => `<button class="doclink" data-open="doc:${esc(d.doc_id)}">📄 ${esc(d.title)}</button>`).join("");
}
function modelCard(c, opts = {}) {
  const diffs = (c.differences || []).map((d) => `<span class="diff">${esc(d.label)}: yours ${esc(d.yours)} · theirs ${esc(d.theirs)}</span>`).join("");
  return `<div class="mcard" data-open="model:${esc(c.run_id)}">
    <h3>${esc(c.name)}</h3>
    <div class="hint">${esc(c.run_id)} · ${esc(c.author)} · ${esc(c.date)}${c.task ? " · " + esc(c.task) : ""}${c.visibility && c.visibility !== "org" ? ` · ${c.visibility === "private" ? "🔒 only owner" : "👥 team only"}` : ""}</div>
    ${c.metric ? `<div class="metric">${esc(fmtMetric(c.metric))}</div>` : ""}
    <div class="kv">
      <b>Setup</b><span>${esc(c.model)} on ${esc(c.dataset)}${c.dataset_version ? " (" + esc(c.dataset_version) + ")" : ""} · ${esc(c.optimizer || "-")} lr ${esc(c.learning_rate ?? "-")} · batch ${esc(c.batch_size ?? "-")} · ${esc(c.epochs ?? "-")} epochs</span>
      ${c.gpu_hours ? `<b>Cost</b><span>${esc(c.gpu_hours)} GPU-hours on ${esc(c.gpu || "?")}${c.cost_inr ? ` (≈ ${inr(c.cost_inr)})` : ""}</span>` : ""}
      ${c.checkpoint ? `<b>Saved at</b><span><span class="ckpt">${esc(c.checkpoint)}</span></span>` : ""}
    </div>
    ${diffs ? `<div style="margin-top:6px">${diffs}</div>` : ""}
    ${c.better ? `<div class="note better">A better model exists on this dataset: <a href="#" data-open="model:${esc(c.better.run_id)}">${esc(c.better.name)}</a> by ${esc(c.better.author)} (${esc(fmtMetric(c.better.metric))} vs ${esc(fmtMetric(c.better.yours))})</div>` : ""}
    ${c.stale ? `<div class="note stale">Trained ${esc(c.age_days)} days ago. Check the data and code haven't changed since.</div>` : ""}
    ${(c.documents || []).length ? `<div style="margin-top:6px">${docLinks(c.documents)}</div>` : ""}
    ${c.reuse_code ? `<details style="margin-top:6px" onclick="event.stopPropagation()"><summary class="hint">Code to reuse this model</summary><pre class="code">${esc(c.reuse_code)}</pre><button class="ghost copy" data-copy="${esc(c.reuse_code)}">Copy code</button></details>` : ""}
    ${opts.reuse ? `<div class="row"><button class="primary" data-reuse="${esc(c.run_id)}">Use this model instead of training</button></div>` : ""}
  </div>`;
}
document.addEventListener("click", (e) => {
  const cp = e.target.closest("[data-copy]");
  if (cp) { e.stopPropagation(); copyText(cp.dataset.copy, cp); return; }
  const reuse = e.target.closest("[data-reuse]");
  if (reuse) { e.stopPropagation(); doReuse(reuse); return; }
  const confirmBtn = e.target.closest("[data-confirm]");
  if (confirmBtn) { e.stopPropagation(); api(`/runs/${confirmBtn.dataset.confirm}/lesson/confirm`, {}).then(() => { loadRuns(); if ($("detail").open) openNode("model:" + confirmBtn.dataset.confirm); }); return; }
  const lesson = e.target.closest("[data-lesson]");
  if (lesson) { e.stopPropagation(); openLesson(lesson.dataset.lesson); return; }
  const open = e.target.closest("[data-open]");
  if (open) { e.preventDefault(); openNode(open.dataset.open); }
});

/* ---------- check before training ---------- */
const EX = {
  dup: "fine-tune distilbert on sst-2 with adamw, lr 5e-5, batch 32, 3 epochs",
  telugu: "fine-tune indicbert on telugu-reviews, adamw lr 3e-5, batch 32, 4 epochs on a T4",
  risky: "resnet18 on cifar-100 with adam, lr 0.003, batch 128, 30 epochs on a T4",
  new: "train a unet for road segmentation on kitti, adam lr 1e-4, batch 8",
};
document.querySelectorAll("[data-ex]").forEach((b) => b.onclick = () => {
  $("p_text").value = EX[b.dataset.ex];
  ["p_model", "p_dataset", "p_optimizer", "p_lr", "p_bs", "p_epochs", "p_gpu"].forEach((id) => $(id).value = "");
  $("p_go").click();
});
$("p_text").onkeydown = (e) => { if (e.key === "Enter") $("p_go").click(); };
let LAST_CHECK = null;
$("p_go").onclick = async () => {
  const btn = $("p_go"); busy(btn, true, "Checking the organization's memory...");
  try {
    const r = await api("/check", {
      use_memory: USE_MEMORY, text: $("p_text").value, model: $("p_model").value || null, dataset: $("p_dataset").value || null,
      optimizer: $("p_optimizer").value || null, learning_rate: num($("p_lr").value),
      batch_size: num($("p_bs").value), epochs: num($("p_epochs").value), gpu: $("p_gpu").value || null, notes: ""});
    LAST_CHECK = r; renderCheck(r); loadStatus();
  } catch (e) { $("p_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
function renderCheck(r) {
  if (r.memory_off) {
    $("p_out").innerHTML = `<div class="verdict new" style="background:#fdecea;border-color:#f3b8b2;color:#7a1d14"><h2>Memory is off</h2>
      <div>This is all a generic assistant can tell you. It doesn't know what your organization has already trained, what failed, or where models are saved.</div></div>
      <div class="pane without"><h3>Generic answer <span class="tag">${r.without_memory_source === "llm" ? "LLM, no memory" : "generic tips"}</span></h3><div class="text">${esc(r.without_memory)}</div></div>
      <p class="hint">Turn memory back on (top right) and check again to see the difference.</p>`;
    return;
  }
  let verdict;
  if (r.verdict === "already_trained") {
    const s = r.savings;
    verdict = `<div class="verdict already_trained"><h2>Already trained. Reuse it instead of training again.</h2>
      ${s ? `<div class="save">Saves ${esc(s.gpu_hours)} GPU-hours ≈ ${inr(s.inr)}</div><div class="hint">at an assumed ${inr(s.rate_inr)} per ${esc(s.gpu || "GPU")}-hour (change in .env: GPU_RATES)</div>` : ""}
      <div style="margin-top:6px">${r.exact.length} trained model${r.exact.length > 1 ? "s" : ""} match${r.exact.length > 1 ? "" : "es"} your plan exactly.${r.exact.length > 1 ? " It has already been trained more than once." : ""}</div></div>
      <div class="mcards">${r.exact.map((c, i) => modelCard(c, {reuse: i === 0})).join("")}</div>`;
  } else if (r.verdict === "similar_exists") {
    verdict = `<div class="verdict similar_exists"><h2>Not trained exactly like this, but close models exist.</h2>
      <div>Check the differences below. Starting from one of these checkpoints may be cheaper than training from scratch.</div></div>
      <div class="mcards">${r.similar_models.map((c) => modelCard(c)).join("")}</div>`;
  } else {
    verdict = `<div class="verdict new"><h2>New. Nobody has trained this yet.</h2>
      <div>Go ahead. Log the run so the next person finds it${r.warnings.length ? ", and read the warnings below first" : ""}.</div></div>`;
  }
  const alts = (r.alternatives || []).length ? `<div class="card"><h2>Other models already trained on ${esc(r.alternatives[0].dataset)}</h2>
      <div class="mcards">${r.alternatives.map((c) => modelCard(c)).join("")}</div></div>` : "";
  const warns = r.warnings.map((w) => `
    <div class="warncard"><div class="big">${w.count} of ${w.of_similar} similar runs: ${esc(w.label)}</div>
      ${w.symptom ? `<div>Seen as: ${esc(w.symptom)}</div>` : ""}
      ${w.root_cause ? `<div>Why: ${esc(w.root_cause)}</div>` : ""}
      ${w.fix ? `<div class="fix"><b>Fix that worked:</b> ${esc(w.fix)} ${w.fix_auto ? `<span class="tag">learned automatically</span>` : ""}</div>` : ""}
      ${(w.did_not_work || []).map((t) => `<div class="hint">Tried without success: ${esc(t)}</div>`).join("")}
      <div>${w.run_ids.map((i) => `<button class="doclink model" data-open="model:${esc(i)}">${esc(i)}</button>`).join("")}</div></div>`).join("");
  const mem = (r.memories_used || []).map((m) => `<div class="mem">${esc(m.text)} <span class="tag">${esc(m.type || "")}</span></div>`).join("");
  $("p_out").innerHTML = `${verdict}
    ${warns ? `<div class="card"><h2><span class="badge b-${esc(r.risk)}">${esc(r.risk)} risk</span> &nbsp;What went wrong on similar setups</h2>${warns}</div>` : ""}
    ${alts}
    <div class="card"><h2>What the memory says</h2>
      ${r.memory_error ? `<div class="alert err">Memory service problem: ${esc(r.memory_error)}</div>` : ""}
      <div class="compare">
        <div class="pane without"><h3>Without memory <span class="tag">${r.without_memory_source === "llm" ? "generic LLM" : "generic tips"}</span></h3><div class="text">${esc(r.without_memory)}</div></div>
        <div class="pane with"><h3>With the organization's memory <span class="tag">${esc(r.memory_backend)}</span></h3><div class="text">${esc(r.reflect || r.structured_advice)}</div></div>
      </div>
      ${mem ? `<details style="margin-top:10px"><summary class="hint">Memories recalled (${r.memories_used.length})</summary>${mem}</details>` : ""}
      <p class="hint">Plan read as: ${esc(r.plan)}</p>
    </div>`;
}
async function doReuse(btn) {
  if (!LAST_CHECK || !LAST_CHECK.check_id) return;
  busy(btn, true, "Saving...");
  try {
    const r = await api(`/checks/${LAST_CHECK.check_id}/reuse`, {run_id: btn.dataset.reuse});
    btn.outerHTML = `<div class="alert ok">Reusing ${esc(btn.dataset.reuse)}. Saved ${esc(r.saved_gpu_hours)} GPU-hours (≈ ${inr(r.saved_inr)}). Counted on the dashboard.</div>`;
  } catch (e) { busy(btn, false); alert(e.message); }
}

/* ---------- ask ---------- */
document.querySelectorAll("[data-q]").forEach((b) => b.onclick = () => { $("a_q").value = b.dataset.q; $("a_go").click(); });
$("a_go").onclick = async () => {
  const q = $("a_q").value.trim(); if (!q) return;
  const btn = $("a_go"); busy(btn, true, "Thinking...");
  try {
    const r = await api("/ask", {question: q, language: $("a_lang").value, use_memory: USE_MEMORY});
    const src = (r.sources || []).map((s) => `<button class="doclink ${s.kind === "model" ? "model" : ""}" data-open="${s.kind}:${esc(s.id)}">${s.kind === "doc" ? "📄" : "🧠"} ${esc(s.title)}</button>`).join("");
    $("a_out").innerHTML = `<div class="pane with" style="margin-top:14px"><h3>Answer <span class="tag">${esc(r.memory_backend)}</span></h3>
      <div class="answer">${esc(r.answer)}</div>${src ? `<div style="margin-top:10px"><b style="font-size:13px">Sources</b><br>${src}</div>` : ""}</div>
      ${(r.experts || []).length ? `<h3 style="margin-top:14px">People who know about this</h3>` + r.experts.map((x) => `<div class="expert"><button class="doclink" data-open="person:${esc(x.person)}">👤 ${esc(x.person)}</button> ${x.evidence.map((ev) => `<button class="doclink ${ev.kind === "model" ? "model" : ""}" data-open="${ev.kind}:${esc(ev.id)}">${ev.kind === "doc" ? "📄" : "🧠"} ${esc(ev.title)}</button>`).join("")}</div>`).join("") : ""}
      ${r.error ? `<div class="alert err">${esc(r.error)}</div>` : ""}`;
  } catch (e) { $("a_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
$("a_q").onkeydown = (e) => { if (e.key === "Enter") $("a_go").click(); };

/* ---------- models ---------- */
let RUNS = [];
$("r_filter").onchange = renderRuns;
$("r_search").oninput = renderRuns;
async function loadRuns() { RUNS = await api("/runs"); renderRuns(); }
const isTrained = (r) => r.status === "success" && (Object.keys(r.metrics || {}).length || r.checkpoint || r.gpu_hours);
function headline(m) {
  for (const k of ["val_acc", "final_val_acc", "test_acc", "f1", "pr_auc", "final_val_pr_auc", "auc"]) if (typeof (m || {})[k] === "number") return {name: k.replace("final_", ""), value: m[k]};
  return null;
}
function renderRuns() {
  const f = $("r_filter").value, q = $("r_search").value.toLowerCase();
  const rows = RUNS.filter((r) => (f === "all" || (f === "trained" && isTrained(r)) || (f === "failed" && ["failed", "unstable"].includes(r.status)) ||
    (f === "nolesson" && ["failed", "unstable"].includes(r.status) && !r.fix) || (f === "auto" && ["auto", "confirmed"].includes(r.fix_source)) ||
    (f === "documented" && (r.doc_ids || []).length)) &&
    (!q || [r.name, r.model, r.dataset, r.author, r.run_id, r.task].join(" ").toLowerCase().includes(q)));
  $("r_table").innerHTML = `<tr><th>Model / run</th><th>Who</th><th>Setup</th><th>Result</th><th>Cost</th><th>Docs</th><th></th></tr>` +
    rows.map((r) => {
      const m = headline(r.metrics);
      const result = ["failed", "unstable"].includes(r.status)
        ? `<span class="badge b-${esc(r.status)}">${esc(r.status)}</span><div class="hint">${esc(FTYPE[r.failure_type] || r.failure_type)}</div>${r.fix ? `<div class="fix" style="font-size:12.5px">${esc(r.fix)}</div>${r.fix_source === "auto" ? `<div class="hint">learned automatically</div>` : ""}` : ""}`
        : (m ? `<b>${esc(fmtMetric(m))}</b>` : `<span class="badge b-success">${esc(r.status)}</span>`);
      return `<tr class="click" data-open="model:${esc(r.run_id)}"><td><b>${esc(r.name || r.model + " / " + r.dataset)}</b><div class="hint">${esc(r.run_id)} · ${esc((r.created_at || "").slice(0, 10))}</div></td>
        <td>${esc(r.author)}</td><td>${esc(r.model)} / ${esc(r.dataset)}<div class="hint">${esc(r.optimizer || "")} lr ${esc(r.learning_rate ?? "-")} bs ${esc(r.batch_size ?? "-")} ${esc(r.gpu || "")}</div></td>
        <td>${result}</td><td>${r.gpu_hours ? esc(r.gpu_hours) + " GPU-h" : ""}</td><td>${(r.doc_ids || []).length ? "📄 " + r.doc_ids.length : ""}</td>
        <td>${["failed", "unstable"].includes(r.status) ? `${r.fix_source === "auto" ? `<button class="ghost" data-confirm="${esc(r.run_id)}">Looks right</button> ` : ""}<button class="ghost" data-lesson="${esc(r.run_id)}">${r.fix ? "Edit" : "Add lesson"}</button>` : ""}</td></tr>`;
    }).join("") + (rows.length ? "" : `<tr><td colspan="7" class="hint">Nothing here yet.</td></tr>`);
}

/* ---------- documents ---------- */
let PICKED = [];
$("d_files").onchange = (e) => setPicked([...e.target.files]);
function setPicked(files) { PICKED = files; $("d_picked").textContent = files.length ? files.map((f) => f.name).join(", ") : "No files chosen"; }
const dz = $("d_drop");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", (e) => setPicked([...e.dataTransfer.files]));
$("d_upload").onclick = async () => {
  if (!PICKED.length) { $("d_out").innerHTML = `<div class="alert err">Choose or drop at least one file.</div>`; return; }
  const btn = $("d_upload"); busy(btn, true, "Reading documents...");
  const fd = new FormData();
  PICKED.forEach((f) => fd.append("files", f));
  fd.append("uploaded_by", $("d_author").value || "");
  fd.append("visibility", $("d_vis").value || "");
  try {
    const res = await fetch("/api/documents", {method: "POST", body: fd});
    if (!res.ok) throw new Error((await res.text()).slice(0, 300));
    const r = await res.json();
    $("d_out").innerHTML = r.results.map(uploadResult).join("");
    setPicked([]); $("d_files").value = ""; loadDocs(); loadStatus();
  } catch (e) { $("d_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
$("d_paste").onclick = async () => {
  if (!$("d_text").value.trim()) return;
  try {
    const r = await api("/documents/text", {title: $("d_title").value || "Pasted notes", text: $("d_text").value, uploaded_by: $("d_author").value || "", visibility: $("d_vis").value || null});
    $("d_out").innerHTML = uploadResult({filename: $("d_title").value || "Pasted notes", ...r});
    $("d_text").value = ""; loadDocs(); loadStatus();
  } catch (e) { $("d_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
};
function uploadResult(r) {
  if (r.error) return `<div class="alert err">${esc(r.filename)}: ${esc(r.error)}</div>`;
  if (r.duplicate) return `<div class="alert info">${esc(r.filename)} was already uploaded as <a href="#" data-open="doc:${esc(r.document.doc_id)}">${esc(r.document.title)}</a>.</div>`;
  const created = r.created.map((i) => `<button class="doclink model" data-open="model:${esc(i)}">new: ${esc(i)}</button>`).join("");
  const linked = r.linked.map((i) => `<button class="doclink model" data-open="model:${esc(i)}">linked: ${esc(i)}</button>`).join("");
  return `<div class="alert ok"><b>${esc(r.document.title)}</b> (${esc(r.document.kind)}) read and saved to memory.
    ${r.created.length + r.linked.length ? `<br>Models found: ${created}${linked}` : "<br>No model details found. It's stored as reference notes and is still searchable."}
    ${r.memory_error ? `<br>Memory service said: ${esc(r.memory_error)}` : ""}
    ${r.document.secrets_removed ? `<br>🔒 Removed ${esc(r.document.secrets_removed)} secret${r.document.secrets_removed > 1 ? "s" : ""} (keys or passwords) before storing.` : ""}
    <br><a href="#" data-open="doc:${esc(r.document.doc_id)}">Open the document</a></div>`;
}
const IMPORT_HINT = {huggingface: ["Model id", "ai4bharat/indic-bert"], github: ["GitHub link", "https://github.com/owner/repo"],
  mlflow: ["Tracking server URL", "http://localhost:5000"], wandb: ["entity/project", "acme/cifar-experiments"]};
$("i_src").onchange = () => { const [l, ph] = IMPORT_HINT[$("i_src").value]; $("i_tlabel").textContent = l; $("i_target").placeholder = ph; $("i_expwrap").hidden = $("i_src").value !== "mlflow"; };
$("i_go").onclick = async () => {
  if (!$("i_target").value.trim()) return;
  const btn = $("i_go"); busy(btn, true, "Importing...");
  try {
    const r = await api("/import", {source: $("i_src").value, target: $("i_target").value.trim(), experiment: $("i_exp").value,
      token: $("i_token").value, uploaded_by: $("d_author").value});
    $("i_token").value = "";
    if (r.source === "huggingface") $("i_out").innerHTML = uploadResult({filename: $("i_target").value, ...r});
    else if (r.source === "github") $("i_out").innerHTML = r.files.length ? `<div class="alert ok">Imported ${r.files.length} file${r.files.length > 1 ? "s" : ""} from ${esc(r.repo)}: ${r.files.map((f) => `<a href="#" data-open="doc:${esc(f.doc_id)}">${esc(f.title)}</a>${f.duplicate ? " (already had it)" : ""}`).join(", ")}</div>` : `<div class="alert info">No README or model card files found in ${esc(r.repo)}.</div>`;
    else $("i_out").innerHTML = `<div class="alert ok">Imported ${r.imported} run${r.imported === 1 ? "" : "s"} from ${esc(r.source)}.${r.memory_error ? " Memory: " + esc(r.memory_error) : ""} See them on the Models tab.</div>`;
    loadDocs(); loadStatus();
  } catch (e) { $("i_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
async function loadDocs() {
  const docs = await api("/documents");
  $("d_list").innerHTML = docs.length ? docs.map((d) => `<div class="doccard" data-open="doc:${esc(d.doc_id)}">
    <b>📄 ${esc(d.title)}</b> <span class="tag">${esc(d.kind)}</span>
    <div class="meta">${esc(d.filename)} · by ${esc(d.uploaded_by)} · ${esc((d.created_at || "").slice(0, 10))} · ${(d.model_ids || []).length} model${(d.model_ids || []).length === 1 ? "" : "s"} · ${d.related_count || 0} related doc${d.related_count === 1 ? "" : "s"}</div>
    <div class="hint" style="margin-top:4px">${esc(d.summary)}</div></div>`).join("") : `<p class="sub">No documents yet. Upload one above, or load the demo history on the Dashboard.</p>`;
}

/* ---------- organization map (simple force layout) ---------- */
let MAP = null, SIM = null;
["m_failed", "m_people", "m_data"].forEach((id) => $(id).onchange = loadMap);
$("m_find").oninput = () => highlightMap($("m_find").value.toLowerCase());
async function loadMap() {
  const g = await api("/graph/all?include_failed=" + $("m_failed").checked);
  const hide = new Set([...(!$("m_people").checked ? ["person"] : []), ...(!$("m_data").checked ? ["dataset"] : [])]);
  const nodes = g.nodes.filter((n) => !hide.has(n.kind));
  const ids = new Set(nodes.map((n) => n.id));
  const edges = g.edges.filter((e) => ids.has(e.from) && ids.has(e.to));
  const W = 1000, H = 680, idx = {};
  nodes.forEach((n, i) => { idx[n.id] = i; const a = i * 2.39996; const r = 30 + 9 * Math.sqrt(i); n.x = W / 2 + r * Math.cos(a); n.y = H / 2 + r * Math.sin(a); n.vx = 0; n.vy = 0; });
  for (let step = 0; step < 320; step++) {               // springs + repulsion + centering, free space
    const alpha = 1 - step / 320;
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j]; const dx = a.x - b.x, dy = a.y - b.y; const d2 = dx * dx + dy * dy || 1;
      if (d2 > 62500) continue; const f = 420 / d2 * alpha; a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
    }
    edges.forEach((e) => { const a = nodes[idx[e.from]], b = nodes[idx[e.to]]; const dx = b.x - a.x, dy = b.y - a.y; const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (d - 55) * 0.04 * alpha; a.vx += dx / d * f; a.vy += dy / d * f; b.vx -= dx / d * f; b.vy -= dy / d * f; });
    nodes.forEach((n) => { n.vx += (W / 2 - n.x) * 0.012 * alpha; n.vy += (H / 2 - n.y) * 0.012 * alpha;
      n.x += Math.max(-25, Math.min(25, n.vx)); n.y += Math.max(-25, Math.min(25, n.vy)); n.vx *= 0.55; n.vy *= 0.55; });
  }
  // fit the finished layout into the frame, leaving room on the right for labels
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (W - 190) / Math.max(1, x1 - x0), sy = (H - 60) / Math.max(1, y1 - y0);
  nodes.forEach((n) => { n.x = 30 + (n.x - x0) * sx; n.y = 30 + (n.y - y0) * sy; });
  MAP = {nodes, edges, idx}; drawMap();
}
function nodeColor(n) { return n.kind === "model" && ["failed", "unstable"].includes(n.status) ? "#d97706" : (KIND_COLOR[n.kind] || "#666"); }
function drawMap() {
  const {nodes, edges, idx} = MAP;
  const short = (s) => (s.length > 22 ? s.slice(0, 21) + "…" : s);
  $("m_svg").innerHTML = edges.map((e, i) => { const a = nodes[idx[e.from]], b = nodes[idx[e.to]];
    return `<line data-e="${i}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#d5d9e4" stroke-width="1"/>`; }).join("") +
    nodes.map((n, i) => { const r = n.kind === "model" ? 6 : n.kind === "doc" ? 8 : 7 + Math.min(n.degree, 20) * 0.4;
      const big = n.kind !== "model" || n.degree > 3;
      return `<g class="n" data-i="${i}" data-open="${esc(n.id)}"><circle cx="${n.x}" cy="${n.y}" r="${r}" fill="${nodeColor(n)}"/>
        ${big ? `<text x="${n.x + r + 3}" y="${n.y + 4}" font-size="10.5" fill="#1b2033" paint-order="stroke" stroke="#fbfbfe" stroke-width="3">${esc(short(n.label))}</text>` : ""}
        <title>${esc(n.kind)}: ${esc(n.label)}</title></g>`; }).join("");
  enableDrag();
  highlightMap($("m_find").value.toLowerCase());
}
function highlightMap(q) {
  if (!MAP) return;
  const hit = new Set(); MAP.nodes.forEach((n, i) => { if (q && n.label.toLowerCase().includes(q)) hit.add(i); });
  const near = new Set(hit); MAP.edges.forEach((e) => { const a = MAP.idx[e.from], b = MAP.idx[e.to]; if (hit.has(a)) near.add(b); if (hit.has(b)) near.add(a); });
  document.querySelectorAll("#m_svg .n").forEach((g) => g.classList.toggle("dim", !!q && !near.has(+g.dataset.i)));
  document.querySelectorAll("#m_svg line").forEach((l) => { const e = MAP.edges[+l.dataset.e]; l.classList.toggle("dim", !!q && !(near.has(MAP.idx[e.from]) && near.has(MAP.idx[e.to]))); });
}
function enableDrag() {
  const svg = $("m_svg"); let drag = null, moved = false;
  const pt = (ev) => { const p = svg.createSVGPoint(); p.x = ev.clientX; p.y = ev.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
  svg.onmousedown = (ev) => { const g = ev.target.closest(".n"); if (g) { drag = +g.dataset.i; moved = false; ev.preventDefault(); } };
  svg.onmousemove = (ev) => { if (drag === null) return; const p = pt(ev); const n = MAP.nodes[drag]; n.x = Math.max(10, Math.min(990, p.x)); n.y = Math.max(10, Math.min(670, p.y)); moved = true; drawMap(); };
  svg.onmouseup = () => { if (moved) { setTimeout(() => {}, 0); } drag = null; };
  svg.addEventListener("click", (ev) => { if (moved) { ev.stopPropagation(); moved = false; } }, true);
}

/* ---------- learned (playbooks + beliefs) ---------- */
function md(text) {
  const inline = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*(.+?)\*/g, "<i>$1</i>").replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\b(run-[0-9a-f]{3,8})\b/g, '<a href="#" data-open="model:$1">$1</a>');
  const out = []; let list = false, table = null;
  const flush = () => { if (list) { out.push("</ul>"); list = false; } if (table) { out.push("<table>" + table.join("") + "</table>"); table = null; } };
  for (const line of (text || "").split("\n")) {
    if (/^\s*\|/.test(line)) {
      if (/^\s*\|?\s*:?-{2,}/.test(line)) continue;
      const cells = line.trim().replace(/^\||\|$/g, "").split("|");
      if (!table) { if (list) { out.push("</ul>"); list = false; } table = ["<tr>" + cells.map((c) => `<th>${inline(c.trim())}</th>`).join("") + "</tr>"]; }
      else table.push("<tr>" + cells.map((c) => `<td>${inline(c.trim())}</td>`).join("") + "</tr>");
      continue;
    }
    if (table) { out.push("<table>" + table.join("") + "</table>"); table = null; }
    const h = line.match(/^(#{1,3})\s+(.*)/);
    if (h) { flush(); out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); continue; }
    const li = line.match(/^\s*[-*]\s+(.*)/);
    if (li) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(li[1])}</li>`); continue; }
    flush();
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  flush();
  return out.join("");
}
let LEARNED = null, LEARNED_PAGE = 0;
async function loadLearned(refresh = false) {
  $("l_note").textContent = refresh ? "Rebuilding..." : "";
  try {
    LEARNED = await api("/learned" + (refresh ? "?refresh=true" : ""));
    $("l_src").innerHTML = LEARNED.source === "hindsight" ? "Written by <b>Hindsight</b> (pages and observations)." : "Built locally from the ledger. Add a Hindsight key to let Hindsight write them.";
    $("l_note").textContent = LEARNED.error ? "Hindsight problem: " + LEARNED.error : (refresh ? "Rebuilding in the background. Check back in a minute." : "");
    $("l_tabs").innerHTML = LEARNED.pages.map((p, i) => `<button class="ghost ptab ${i === LEARNED_PAGE ? "active" : ""}" data-page="${i}">${esc(p.name)}</button>`).join("");
    document.querySelectorAll("[data-page]").forEach((b) => b.onclick = () => { LEARNED_PAGE = +b.dataset.page; renderLearned(); });
    $("l_bsrc").textContent = LEARNED.beliefs_source === "hindsight" ? "Hindsight observations" : "local";
    $("l_beliefs").innerHTML = LEARNED.beliefs.length ? LEARNED.beliefs.map((b) => `<div class="belief"><div>${md(b.text)}</div>
      <div class="ev">Evidence: ${b.evidence_count} fact${b.evidence_count === 1 ? "" : "s"}${b.evidence.some((x) => /^run-/.test(x)) ? " · " + b.evidence.slice(0, 8).map((x) => `<a href="#" data-open="model:${esc(x)}">${esc(x)}</a>`).join(", ") : ""}</div>
      ${(b.history || []).map((h) => `<div class="tl">${esc(h.date)} · ${esc(h.change)}</div>`).join("")}</div>`).join("") : `<p class="hint">No patterns yet. They appear once the same thing happens more than once.</p>`;
    renderLearned();
  } catch (e) { $("l_page").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
}
function renderLearned() {
  document.querySelectorAll("[data-page]").forEach((b) => b.classList.toggle("active", +b.dataset.page === LEARNED_PAGE));
  const p = LEARNED.pages[LEARNED_PAGE];
  $("l_page").innerHTML = md(p.markdown) + (p.status === "building" ? `<p class="hint">Hindsight is writing this page.</p>` : "");
}
$("l_refresh").onclick = () => loadLearned(true);

/* ---------- detail view + link graph ---------- */
const KIND_COLOR = {doc: "#4f46e5", model: "#12805c", dataset: "#a15c07", person: "#b42318"};
const KIND_ICON = {doc: "📄", model: "🧠", dataset: "🗂", person: "👤"};
function graphSvg(g) {
  if (!g || !g.center) return "";
  const W = 600, H = 440, cx = W / 2, cy = H / 2, R = 150;
  const others = g.nodes.slice(1);
  const pos = {[g.center.id]: [cx, cy]}, ang = {};
  others.forEach((n, i) => { const a = (2 * Math.PI * i) / Math.max(others.length, 1) - Math.PI / 2; ang[n.id] = a; pos[n.id] = [cx + R * Math.cos(a), cy + R * Math.sin(a)]; });
  const short = (s) => (s.length > 24 ? s.slice(0, 23) + "…" : s);
  const edges = g.edges.map((e) => { const [x1, y1] = pos[e.from] || [cx, cy], [x2, y2] = pos[e.to] || [cx, cy];
    const mx = x1 + (x2 - x1) * 0.55, my = y1 + (y2 - y1) * 0.55;
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${e.label === "mentions" ? "#e4e7ee" : "#cfd4e0"}" stroke-width="1.5" ${e.label === "mentions" ? 'stroke-dasharray="4 3"' : ""}/>
      <text x="${mx}" y="${my - 3}" font-size="9" fill="#9aa1b2" text-anchor="middle">${esc(e.label)}</text>`; }).join("");
  const nodes = g.nodes.map((n, i) => { const [x, y] = pos[n.id]; const c = KIND_COLOR[n.kind] || "#666"; const center = i === 0;
    let tx = x, ty = y + 28, anchor = "middle";
    if (!center) { const a = ang[n.id], ca = Math.cos(a); tx = x + 14 * ca; ty = y + 16 * Math.sin(a) + 4; anchor = ca > 0.25 ? "start" : ca < -0.25 ? "end" : "middle"; if (anchor === "middle") ty = y + (Math.sin(a) > 0 ? 22 : -14); }
    return `<g class="node" data-open="${esc(n.id)}"><circle cx="${x}" cy="${y}" r="${center ? 14 : 9}" fill="${c}" opacity="${center ? 1 : 0.85}"/>
      <text x="${tx}" y="${ty}" font-size="${center ? 12.5 : 11}" font-weight="${center ? 700 : 500}" text-anchor="${anchor}" fill="#1b2033" paint-order="stroke" stroke="#fff" stroke-width="3">${esc(short(n.label))}</text>
      <title>${esc(n.kind)}: ${esc(n.label)}</title></g>`; }).join("");
  return `<div class="graph"><svg viewBox="0 0 ${W} ${H}">${edges}${nodes}</svg>
    <div class="legend" style="text-align:center">${Object.entries(KIND_COLOR).map(([k, c]) => `<span><i class="dot" style="background:${c}"></i>${k}</span>`).join("")}<span>click a node to open it</span></div></div>`;
}
async function openNode(id) {
  const [kind, ...rest] = id.split(":"); const key = rest.join(":");
  const body = $("detail_body");
  body.innerHTML = `<p class="hint">Loading...</p>`;
  if (!$("detail").open) $("detail").showModal();
  try {
    if (kind === "doc") body.innerHTML = renderDoc(await api(`/documents/${encodeURIComponent(key)}`));
    else if (kind === "model") body.innerHTML = renderModel(await api(`/runs/${encodeURIComponent(key)}`));
    else body.innerHTML = renderEntity(await api(`/graph?node=${encodeURIComponent(id)}`));
  } catch (e) { body.innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
}
$("detail_close").onclick = () => $("detail").close();
function renderDoc(d) {
  const rel = d.related.map((r) => `<div class="doccard" data-open="doc:${esc(r.doc_id)}"><b>📄 ${esc(r.title)}</b><div class="meta">${esc(r.reason)}</div></div>`).join("");
  return `<h2>📄 ${esc(d.title)}</h2><p class="sub">${esc(d.kind)} · ${esc(d.filename)} · uploaded by ${esc(d.uploaded_by)} on ${esc((d.created_at || "").slice(0, 10))} · <a href="/api/documents/${esc(d.doc_id)}/file" target="_blank">open original file</a></p>
    <p>${esc(d.summary)}</p>
    <div class="two"><div>
      <h3>Models documented here (${d.models.length})</h3>
      ${d.models.length ? `<div class="mcards" style="grid-template-columns:1fr">${d.models.map((c) => modelCard(c)).join("")}</div>` : `<p class="hint">None found: kept as reference notes, still searchable.</p>`}
      ${(d.mentioned || []).length ? `<h3 style="margin-top:14px">Other runs it mentions</h3>${d.mentioned.map((m) => `<button class="doclink ${m.status === "success" ? "model" : ""}" data-open="model:${esc(m.run_id)}">${esc(m.run_id)} · ${esc(m.label)} · ${esc(m.status)}</button>`).join("")}` : ""}
      ${(d.people || []).length ? `<h3 style="margin-top:14px">People</h3>${d.people.map((p) => `<button class="doclink" data-open="person:${esc(p)}">👤 ${esc(p)}</button>`).join("")}` : ""}
      ${(d.datasets || []).length ? `<h3 style="margin-top:14px">Datasets</h3>${d.datasets.map((p) => `<button class="doclink" data-open="dataset:${esc(p.replace(/[^a-z0-9]/gi, "").toLowerCase())}">🗂 ${esc(p)}</button>`).join("")}` : ""}
    </div><div>
      <h3>How it connects</h3>${graphSvg(d.graph)}
      <h3 style="margin-top:12px">Related documents</h3>${rel || `<p class="hint">No related documents yet.</p>`}
    </div></div>
    <details style="margin-top:14px"><summary class="hint">Full text (${esc(d.words)} words)</summary><pre class="doctext">${esc(d.text)}</pre></details>`;
}
function renderModel(m) {
  const r = m.run, c = m.card;
  const failed = ["failed", "unstable"].includes(r.status);
  const lesson = failed ? `<div class="card" style="margin-top:12px"><h3>${esc(FTYPE[r.failure_type] || r.failure_type)}: ${esc(r.symptom)}</h3>
      ${r.root_cause ? `<div>Why: ${esc(r.root_cause)}</div>` : ""}
      ${r.fix ? `<div class="fix"><b>Fix:</b> ${esc(r.fix)}</div>${r.fix_source === "auto" ? `<div class="hint">Learned automatically from ${esc(r.fixed_by)} (${esc(r.fix_confidence)} confidence) <button class="ghost" data-confirm="${esc(r.run_id)}">Looks right</button></div>` : ""}` : `<div class="hint">No fix recorded yet.</div>`}
      ${(r.tried || []).map((t) => `<div class="hint">Tried: ${esc(t)}</div>`).join("")}
      <div class="row"><button class="ghost" data-lesson="${esc(r.run_id)}">${r.fix ? "Edit lesson" : "Add lesson"}</button></div></div>` : "";
  const related = m.related_models.map((x) => `<button class="doclink model" data-open="model:${esc(x.run_id)}">🧠 ${esc(x.label)} · ${esc(x.author)} · ${esc(x.status)}</button>`).join("");
  return `<h2>🧠 ${esc(c.name)}</h2><p class="sub">${esc(r.run_id)} · trained by ${esc(r.author)} · ${esc((r.created_at || "").slice(0, 10))} · source: ${esc(r.source)}</p>
    <div class="two"><div>${modelCard(c)}${lesson}
      ${related ? `<h3 style="margin-top:12px">Similar models</h3>${related}` : ""}
      ${(r.techniques || []).length ? `<h3 style="margin-top:12px">Techniques</h3><p>${esc(r.techniques.join(", "))}</p>` : ""}
    </div><div><h3>How it connects</h3>${graphSvg(m.graph)}</div></div>`;
}
function renderEntity(g) {
  const c = g.center;
  const list = g.nodes.slice(1).map((n) => `<button class="doclink ${n.kind === "model" ? "model" : ""}" data-open="${esc(n.id)}">${KIND_ICON[n.kind] || ""} ${esc(n.label)}</button>`).join("");
  return `<h2>${KIND_ICON[c.kind] || ""} ${esc(c.label)}</h2><p class="sub">${esc(c.kind)} · ${g.nodes.length - 1} connection${g.nodes.length === 2 ? "" : "s"}</p>
    <div class="two"><div>${list}</div><div>${graphSvg(g)}</div></div>`;
}
/* ---------- log a run ---------- */
$("l_file").onchange = async (e) => { const f = e.target.files[0]; if (f) $("l_text").value = await f.text(); };
$("l_parse").onclick = async () => {
  const text = $("l_text").value.trim();
  if (!text && !$("l_code").value.trim()) { $("l_detect").innerHTML = `<div class="alert err">Paste a log or code first.</div>`; return; }
  const btn = $("l_parse"); busy(btn, true, "Reading...");
  try {
    const p = await api("/parse-log", {log_text: text, code: $("l_code").value || null});
    const f = p.fields;
    const set = (id, v) => { if (v != null && v !== "") $(id).value = v; };
    set("l_model", f.model); set("l_dataset", f.dataset); set("l_optimizer", f.optimizer);
    set("l_lr", f.learning_rate); set("l_bs", f.batch_size); set("l_epochs", f.epochs); set("l_gpu", f.gpu);
    $("l_status").value = p.status; $("l_ftype").value = p.failure_type;
    set("l_symptom", p.llm_symptom || p.symptom); set("l_cause", p.llm_root_cause);
    renderFixChips(p.failure_type, p.suggested_fixes);
    const found = Object.keys(f).length;
    $("l_detect").innerHTML = `<div class="alert ${p.status === "success" ? "ok" : "info"}">
      Found ${found} setting${found === 1 ? "" : "s"}. Detected: <b>${esc(FTYPE[p.failure_type] || p.failure_type)}</b>${p.symptom ? ` (${esc(p.symptom)})` : ""}.
      ${(p.techniques || []).length ? `<br>Techniques in your code: ${esc(p.techniques.join(", "))}.` : ""}
      Check Step 2, then save. The lesson is optional.</div>`;
  } catch (e) { $("l_detect").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
function renderFixChips(ftype, fixes, targetId = "l_fixchips", inputId = "l_fix") {
  const list = fixes || FIXES[ftype] || [];
  $(targetId).innerHTML = list.map((f) => `<button type="button">${esc(f)}</button>`).join("");
  $(targetId).querySelectorAll("button").forEach((b) => b.onclick = () => {
    const el = $(inputId); el.value = el.value ? el.value + "; " + b.textContent : b.textContent; });
}
$("l_ftype").onchange = () => renderFixChips($("l_ftype").value);
$("l_save").onclick = async () => {
  const btn = $("l_save"); busy(btn, true, "Saving...");
  try {
    const status = $("l_status").value;
    const body = {
      author: $("l_author").value || "unknown", model: $("l_model").value, dataset: $("l_dataset").value,
      optimizer: $("l_optimizer").value, learning_rate: num($("l_lr").value), batch_size: num($("l_bs").value),
      epochs: num($("l_epochs").value), gpu: $("l_gpu").value, status,
      failure_type: status === "success" ? "none" : $("l_ftype").value,
      symptom: $("l_symptom").value, root_cause: $("l_cause").value, fix: $("l_fix").value, notes: $("l_notes").value,
      log_tail: $("l_text").value.slice(-1500), code: $("l_code").value || null,
      gpu_hours: num($("l_hours").value), checkpoint: $("l_ckpt").value || null, visibility: $("l_vis").value || null};
    const r = await api("/runs", body);
    const learned = (r.auto_lessons || []).map((l) => l.fix
      ? `<div class="alert ok"><b>Learned automatically:</b> ${esc(l.run_id)} (${esc(l.failure)}) was fixed by: ${esc(l.fix)}${l.root_cause ? `<br>${esc(l.root_cause)}` : ""}</div>`
      : `<div class="alert info">Noted on ${esc(l.run_id)}: ${esc(l.tried)}</div>`).join("");
    $("l_out").innerHTML = `<div class="alert ok">Saved as <b>${esc(r.run.run_id)}</b>. ${r.memory_backend === "hindsight" ? "Sent to Hindsight." : "Saved in the local ledger."}
      ${r.memory_error ? `<br>Memory service said: ${esc(r.memory_error)} (the run is safe in the local ledger).` : ""}
      ${r.secrets_removed ? `<br>🔒 Removed ${esc(r.secrets_removed)} secret${r.secrets_removed > 1 ? "s" : ""} from the code and log before saving.` : ""}</div>
      ${learned}
      ${r.run.status !== "success" && !learned ? `<div class="alert info">Fix it and log your next attempt. RunMemory will compare the two and record what fixed it.</div>` : ""}
      <div class="row"><button class="ghost" id="l_pf">Run a pre-flight check for this setup</button></div>`;
    $("l_pf").onclick = () => {
      $("p_text").value = ""; $("p_model").value = $("l_model").value; $("p_dataset").value = $("l_dataset").value;
      $("p_optimizer").value = $("l_optimizer").value; $("p_lr").value = $("l_lr").value;
      $("p_bs").value = $("l_bs").value; $("p_epochs").value = $("l_epochs").value; $("p_gpu").value = $("l_gpu").value;
      document.querySelector("details")?.setAttribute("open", ""); showTab("check"); $("p_go").click(); };
    loadStatus();
  } catch (e) { $("l_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};

let lessonRun = null;
async function openLesson(id) {
  lessonRun = RUNS.find((r) => r.run_id === id) || (await api(`/runs/${id}`)).run;
  $("lessonTitle").textContent = `Lesson for ${id}`;
  $("lessonSub").textContent = `${lessonRun.symptom || FTYPE[lessonRun.failure_type]}`;
  $("ls_cause").value = lessonRun.root_cause || ""; $("ls_fix").value = lessonRun.fix || "";
  renderFixChips(lessonRun.failure_type, null, "ls_chips", "ls_fix");
  $("lessonDlg").showModal();
}
$("ls_cancel").onclick = () => $("lessonDlg").close();
$("ls_save").onclick = async () => {
  const btn = $("ls_save"); busy(btn, true, "Saving...");
  try {
    await api(`/runs/${lessonRun.run_id}/lesson`, {root_cause: $("ls_cause").value, fix: $("ls_fix").value});
    $("lessonDlg").close(); loadRuns(); if ($("detail").open) openNode("model:" + lessonRun.run_id);
  } catch (e) { alert(e.message); }
  busy(btn, false);
};


/* ---------- dashboard ---------- */
async function loadDash() {
  const s = await api("/stats");
  $("d_stats").innerHTML = [["Models trained", s.models_trained], ["Documents", s.documents], ["Duplicate trainings caught", s.duplicates_caught],
    ["GPU-hours saved by reuse", s.gpu_hours_saved + (s.inr_saved ? ` <span class="hint">≈ ${inr(s.inr_saved)}</span>` : "")],
    ["Lessons learned automatically", s.auto_lessons], ["GPU-hours lost to failed runs", s.gpu_hours_failed]]
    .map(([l, v]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("d_dupes").innerHTML = `<h2>Trained twice before RunMemory</h2>` + (s.past_duplicates.length
    ? `<p class="sub">These models were retrained with identical settings after someone had already trained them: ${esc(s.past_duplicate_gpu_hours)} GPU-hours spent for nothing.</p>` +
      s.past_duplicates.map((d) => `<div class="warncard"><b>${esc(d.name)}</b>: ${esc(d.author)} retrained <button class="doclink model" data-open="model:${esc(d.duplicate_of)}">${esc(d.duplicate_of)}</button> (by ${esc(d.duplicate_of_author)}) as <button class="doclink model" data-open="model:${esc(d.run_id)}">${esc(d.run_id)}</button> · ${esc(d.gpu_hours)} GPU-hours</div>`).join("")
    : `<p class="sub">No duplicate trainings found.</p>`);
  const max = Math.max(1, ...Object.values(s.failure_types));
  $("d_types").innerHTML = Object.entries(s.failure_types).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
    `<div class="bar"><div style="width:190px">${esc(FTYPE[k] || k)}</div><div class="track"><div class="fill" style="width:${(v / max) * 100}%"></div></div><b>${v}</b></div>`).join("")
    || `<p class="sub">Nothing yet. Load the demo history or log a run.</p>`;
  loadCurve();
}
async function loadCurve() {
  const q = new URLSearchParams({model: $("c_model").value, dataset: $("c_dataset").value, optimizer: $("c_opt").value,
    learning_rate: $("c_lr").value || 0.003, batch_size: $("c_bs").value || 128});
  const c = await api("/learning-curve?" + q);
  $("d_curve").innerHTML = c.points.length ? curveSvg(c.points) : `<p class="sub">No history yet.</p>`;
}
$("c_go").onclick = loadCurve;
function curveSvg(pts) {
  const W = 720, H = 260, L = 44, R = 16, T = 16, B = 40;
  const xs = pts.map((p) => p.runs_in_memory), xm = Math.max(...xs, 1);
  const ym = Math.max(1, ...pts.map((p) => Math.max(p.similar_runs, p.failures_matched, p.fixes_known)));
  const X = (v) => L + (v / xm) * (W - L - R), Y = (v) => H - B - (v / ym) * (H - T - B);
  const line = (key, color) => `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts.map((p) => `${X(p.runs_in_memory)},${Y(p[key])}`).join(" ")}"/>` +
    pts.map((p) => `<circle cx="${X(p.runs_in_memory)}" cy="${Y(p[key])}" r="3.5" fill="${color}"/>`).join("");
  const grid = [0, 0.25, 0.5, 0.75, 1].map((f) => `<line x1="${L}" x2="${W - R}" y1="${Y(f * ym)}" y2="${Y(f * ym)}" stroke="#e4e7ee"/><text x="${L - 8}" y="${Y(f * ym) + 4}" font-size="11" text-anchor="end" fill="#667085">${Math.round(f * ym)}</text>`).join("");
  const xl = pts.map((p) => `<text x="${X(p.runs_in_memory)}" y="${H - B + 18}" font-size="11" text-anchor="middle" fill="#667085">${p.runs_in_memory}</text>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px">${grid}${xl}
    <text x="${W / 2}" y="${H - 4}" font-size="12" text-anchor="middle" fill="#667085">runs in team memory</text>
    ${line("similar_runs", "#9aa3ff")}${line("failures_matched", "#b42318")}${line("fixes_known", "#12805c")}</svg>
    <div class="row" style="margin-top:4px"><span><b style="color:#9aa3ff">&#9632;</b> similar past runs found</span>
    <span><b style="color:#b42318">&#9632;</b> of those, failures the agent can warn about</span>
    <span><b style="color:#12805c">&#9632;</b> failure types with a known fix</span></div>`;
}
$("h_go").onclick = async () => {
  const btn = $("h_go"); busy(btn, true, "Checking (up to a minute)...");
  try {
    const r = await api("/health?full=true");
    $("h_out").innerHTML = `<ul class="check">${r.steps.map((x) => `<li>${x.ok ? "✅" : "❌"} <b>${esc(x.name)}</b>: ${esc(x.detail)} <span class="hint">(${esc(x.seconds)}s)</span></li>`).join("")}</ul>
      <div class="alert ${r.ok ? "ok" : "err"}">${r.ok ? "Everything works." : "Something needs fixing. Read the ❌ lines."}</div>`;
    loadStatus();
  } catch (e) { $("h_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
  busy(btn, false);
};
$("d_seed").onclick = () => seed(false);
$("d_reseed").onclick = () => { if (confirm("This deletes the local ledger and stored documents, then reloads the demo history. Continue?")) seed(true); };
async function seed(reset) {
  $("d_seedout").textContent = "Loading...";
  try {
    const r = await api("/seed", {reset});
    $("d_seedout").textContent = `Loaded ${r.loaded} runs and ${r.documents} documents (${r.memory_backend}).` + (r.memory_errors.length ? ` Memory errors: ${r.memory_errors[0]}` : "");
    loadStatus(); loadDash();
  } catch (e) { $("d_seedout").textContent = e.message; }
}

/* ---------- sign-in (only when AUTH=on) ---------- */
let REGISTER = false;
function showLogin() { if (!$("loginDlg").open) $("loginDlg").showModal(); }
$("lg_switch").onclick = (e) => { e.preventDefault(); REGISTER = !REGISTER; $("lg_teamwrap").hidden = !REGISTER;
  $("lg_go").textContent = REGISTER ? "Create account" : "Sign in"; $("lg_switch").textContent = REGISTER ? "I have an account" : "New here? Create an account"; };
$("lg_go").onclick = async () => {
  try {
    await api(REGISTER ? "/auth/register" : "/auth/login", {username: $("lg_user").value, password: $("lg_pw").value, team: $("lg_team").value});
    $("loginDlg").close(); $("lg_pw").value = ""; loadMe(); loadStatus();
  } catch (e) { $("lg_out").innerHTML = `<div class="alert err">${esc(e.message)}</div>`; }
};
$("lg_pw").onkeydown = (e) => { if (e.key === "Enter") $("lg_go").click(); };
async function loadMe() {
  const me = await api("/auth/me");
  if (!me.enabled) { $("userbox").hidden = true; return; }
  if (!me.user) { showLogin(); return; }
  $("userbox").hidden = false;
  $("userbox").innerHTML = `<span class="chip ok">👤 ${esc(me.user.username)} · ${esc(me.user.team)}${me.user.role === "admin" ? " · admin" : ""}</span>
    <button class="chip" id="u_token" style="border:0;cursor:pointer">API token</button><button class="chip" id="u_out" style="border:0;cursor:pointer">Sign out</button>`;
  $("d_author").value = $("d_author").value || me.user.username; $("l_author").value = $("l_author").value || me.user.username;
  $("u_out").onclick = async () => { await api("/auth/logout", {}); location.reload(); };
  $("u_token").onclick = async () => {
    const t = await api("/tokens", {});
    $("detail_body").innerHTML = `<h2>Your API token</h2><p class="sub">For the Colab helper (<code>runlog.setup(SERVER, author, token=...)</code>), the MCP server (<code>RUNMEMORY_TOKEN</code>) and the BAND agent. It's shown only once and is valid for ${t.expires_in_days} days.</p><pre class="code">${esc(t.token)}</pre><button class="ghost copy" data-copy="${esc(t.token)}">Copy token</button>`;
    $("detail").showModal();
  };
}

/* ---------- boot ---------- */
(async () => { try { await loadMe(); } catch (e) {} try { FIXES = await api("/fixes"); } catch (e) {} renderFixChips($("l_ftype").value); loadStatus(); })();
