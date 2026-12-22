/* ModelGuard AI — front-end logic (vanilla JS + Chart.js) */
'use strict';

const G = { R: null, samples: null, status: null, slots: { train: null, prod: null, model: null },
            charts: {}, alertFilter: { level: new Set(['CRITICAL', 'WARNING', 'INFO']), type: null } };
const C = { green: '#00ff88', amber: '#ffb800', red: '#ff3d5a', blue: '#4da6ff', violet: '#b57aff',
            orange: '#ff8a4c', mid: '#93a3c4', dim: '#5b6d90', grid: 'rgba(30,42,58,.85)' };
const PALETTE = [C.blue, C.green, C.violet, C.amber, C.orange, '#3dd6d0', C.red, '#e879f9'];

// ── utils ─────────────────────────────────────────────────
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = v => String(v ?? '—').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const f = (v, n = 3) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(n);
const pct = (v, n = 0) => (v === null || v === undefined) ? '—' : (v * 100).toFixed(n) + '%';
const blabel = i => (G.R?.meta?.batch_labels?.[i - 1] ?? `Batch ${i}`).replace(/^Batch /, 'B');

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let d;
  try { d = await r.json(); } catch { throw new Error(`Server returned ${r.status}`); }
  if (!r.ok || d.ok === false) throw new Error(d.error || `Request failed (${r.status})`);
  return d;
}
function toast(msg, good = false) {
  const t = $('#toast'); t.textContent = msg; t.className = 'toast show' + (good ? ' ok' : '');
  clearTimeout(t._h); t._h = setTimeout(() => t.className = 'toast', good ? 3000 : 7000);
}

// ── charts ────────────────────────────────────────────────
Chart.defaults.color = C.mid;
Chart.defaults.font.family = "'Space Mono', monospace";
Chart.defaults.font.size = 10.5;
Chart.defaults.borderColor = C.grid;
Chart.defaults.plugins.legend.labels.boxWidth = 10;
Chart.defaults.maintainAspectRatio = false;
function chart(id, cfg) {
  if (G.charts[id]) G.charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  return (G.charts[id] = new Chart(el, cfg));
}
const line = (label, data, color, extra = {}) => ({ label, data, borderColor: color, backgroundColor: color,
  tension: .25, pointRadius: 3.5, pointHoverRadius: 5, borderWidth: 2, spanGaps: true, ...extra });
const thrLine = (label, v, n, color) => ({ label, data: Array(n).fill(v), borderColor: color, borderDash: [5, 5],
  borderWidth: 1.2, pointRadius: 0, fill: false });

// ── navigation ────────────────────────────────────────────
function show(view) {
  $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  $$('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.view === view));
  document.body.classList.remove('nav-open');
  $('#main').scrollTop = 0;
  if (view === 'history') loadHistory();
  // Charts inside hidden views need a resize once visible
  setTimeout(() => Object.values(G.charts).forEach(c => c?.resize()), 30);
}
$$('.nav-item').forEach(n => n.addEventListener('click', () => show(n.dataset.view)));
function setRunNav(enabled) { $$('.needs-run').forEach(n => n.classList.toggle('disabled', !enabled)); }
setRunNav(false);

// ── status & samples ─────────────────────────────────────
async function init() {
  try {
    G.status = await api('/api/status');
    $('#status-dot').className = 'dot ' + (G.status.ready ? 'green' : 'amber');
    $('#status-text').textContent = G.status.ready ? 'System ready' : 'Sample data missing';
    $('#version').textContent = 'v' + G.status.version;
    fillThresholds();
  } catch (e) {
    $('#status-dot').className = 'dot red'; $('#status-text').textContent = 'Server offline';
  }
  try {
    G.samples = await api('/api/samples');
    renderScenarios(); renderSampleTable(); fillSamplePickers();
  } catch (e) { $('#scenarios').innerHTML = `<div class="muted">${esc(e.message)}</div>`; }
}

function fillThresholds() {
  const t = G.status.thresholds, w = G.status.health_weights?.weights || {};
  $$('.thr').forEach(s => {
    const [grp, key] = s.dataset.k.split('.');
    const v = grp === 'w' ? w[key] : t[grp]?.[key];
    s.textContent = v === undefined ? '?' : (s.dataset.pct ? Math.round(v * 100) + '%' : v);
  });
  $('#cfg-dump').textContent = Object.entries(t).map(([g, o]) =>
    g + ':\n' + Object.entries(o).map(([k, v]) => `  ${k}: ${v}`).join('\n')).join('\n\n');
}

function renderScenarios() {
  $('#scenarios').innerHTML = G.samples.scenarios.map(s => `
    <div class="scn" data-id="${esc(s.id)}" tabindex="0" role="button">
      <div class="scn-e">${s.emoji}</div><div class="scn-t">${esc(s.title)}</div>
      <div class="scn-d">${esc(s.desc)}</div>
      <div class="scn-f">${esc(s.prod)}${s.model ? '' : ' · auto-trained model'}</div>
      <div class="scn-go">Run scenario →</div></div>`).join('');
  $$('.scn').forEach(el => {
    const go = () => {
      const s = G.samples.scenarios.find(x => x.id === el.dataset.id);
      runAnalysis({ train: { kind: 'sample', name: s.train }, prod: { kind: 'sample', name: s.prod },
        model: s.model ? { kind: 'sample', name: s.model } : null, target_col: s.target,
        sensitive_feat: s.sensitive, n_batches: s.batches, batch_col: s.batch_col || null });
    };
    el.addEventListener('click', go);
    el.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
  });
}
function renderSampleTable() {
  $('#sample-table tbody').innerHTML = G.samples.files.map(x => `<tr>
    <td><code>${esc(x.name)}</code></td><td class="muted">${esc(x.desc)}</td>
    <td class="num">${x.size_kb} KB</td>
    <td>${x.available ? `<a class="btn sm ghost" href="/api/sample/${encodeURIComponent(x.name)}">⬇ Download</a>` : '<span class="pill dim">missing</span>'}</td></tr>`).join('');
}
function fillSamplePickers() {
  $$('.sample-pick').forEach(sel => {
    const slot = sel.dataset.slot;
    const files = G.samples.files.filter(x => x.available && (slot === 'model' ? x.kind === 'model' : x.kind === 'csv'));
    sel.insertAdjacentHTML('beforeend', files.map(x => `<option value="${esc(x.name)}">${esc(x.name)}</option>`).join(''));
    sel.addEventListener('change', async () => {
      if (!sel.value) { setSlot(slot, null); return; }
      try {
        setSlotState(slot, '<span class="muted">Reading…</span>');
        const info = await api(`/api/sample/${encodeURIComponent(sel.value)}/inspect`);
        setSlot(slot, { kind: 'sample', name: sel.value, label: sel.value, info });
      } catch (e) { setSlotState(slot, `<span class="err">${esc(e.message)}</span>`); }
    });
  });
}

// ── upload slots ─────────────────────────────────────────
$$('.drop').forEach(d => {
  const slot = d.dataset.slot, input = $('input', d);
  input.addEventListener('change', () => input.files[0] && uploadFile(slot, input.files[0]));
  ['dragenter', 'dragover'].forEach(ev => d.addEventListener(ev, e => { e.preventDefault(); d.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => d.addEventListener(ev, e => { e.preventDefault(); d.classList.remove('over'); }));
  d.addEventListener('drop', e => e.dataTransfer.files[0] && uploadFile(slot, e.dataTransfer.files[0]));
});
async function uploadFile(slot, file) {
  setSlotState(slot, `<span class="muted">Uploading ${esc(file.name)}…</span>`);
  const fd = new FormData(); fd.append('file', file);
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd });
    if (slot === 'model' && info.kind !== 'model') throw new Error('Please upload a .pkl model here.');
    if (slot !== 'model' && info.kind !== 'csv') throw new Error('Please upload a .csv file here.');
    $(`.sample-pick[data-slot=${slot}]`).value = '';
    setSlot(slot, { kind: 'upload', id: info.id, label: info.name, info });
  } catch (e) { setSlotState(slot, `<span class="err">✗ ${esc(e.message)}</span>`); setSlot(slot, null, true); }
}
function setSlotState(slot, html) { $('#state-' + slot).innerHTML = html; }
function setSlot(slot, val, keepMsg = false) {
  G.slots[slot] = val;
  $('#slot-' + slot).classList.toggle('ready', !!val);
  if (!keepMsg) {
    if (!val) setSlotState(slot, slot === 'model' ? '<span class="muted">A model will be auto-trained.</span>' : '');
    else if (val.info.kind === 'model') {
      const m = val.info.model;
      setSlotState(slot, `<span class="okk">✓ ${esc(val.label)}</span><br>${esc(m.name)} · ${m.n_features || '?'} features`
        + (m.warnings?.length ? `<br><span class="err">⚠ ${esc(m.warnings[0])}</span>` : ''));
    } else setSlotState(slot, `<span class="okk">✓ ${esc(val.label)}</span><br>${val.info.rows.toLocaleString()} rows · ${val.info.columns.length} columns`);
  }
  updateOptions();
}
function updateOptions() {
  const tr = G.slots.train?.info, pr = G.slots.prod?.info, md = G.slots.model?.info?.model;
  const tSel = $('#opt-target'), sSel = $('#opt-sensitive'), bSel = $('#opt-batchcol');
  if (tr) {
    const cols = tr.columns.map(c => c.name);
    const want = md?.target_col && cols.includes(md.target_col) ? md.target_col : tr.suggested.target;
    tSel.innerHTML = cols.map(c => `<option ${c === want ? 'selected' : ''}>${esc(c)}</option>`).join('');
    tSel.disabled = false;
    const cur = sSel.value;
    sSel.innerHTML = `<option value="">— none (skip fairness) —</option>` + tr.columns.filter(c => c.name !== tSel.value)
      .map(c => `<option value="${esc(c.name)}" ${c.name === (cur || tr.suggested.sensitive) ? 'selected' : ''}>${esc(c.name)} (${c.dtype}, ${c.unique} values)</option>`).join('');
    sSel.disabled = false;
  } else {
    tSel.innerHTML = '<option>— upload training data —</option>'; tSel.disabled = true;
    sSel.innerHTML = '<option>—</option>'; sSel.disabled = true;
  }
  if (pr) {
    const cands = pr.columns.filter(c => c.dtype === 'categorical' && c.unique >= 2 && c.unique <= 24
      && (!tr || !tr.columns.some(t => t.name === c.name) || pr.batch_candidates.includes(c.name)));
    bSel.innerHTML = `<option value="">Equal-size batches</option>` + cands.map(c =>
      `<option value="${esc(c.name)}" ${pr.batch_candidates[0] === c.name ? 'selected' : ''}>${esc(c.name)} (${c.unique} batches)</option>`).join('');
    bSel.disabled = false;
  } else { bSel.innerHTML = '<option value="">Equal-size batches</option>'; bSel.disabled = true; }
  $('#opt-batches').disabled = !!bSel.value;
  const ready = tr && pr;
  $('#run-btn').disabled = !ready;
  $('#run-hint').textContent = ready
    ? `Ready: ${G.slots.train.label} → ${G.slots.prod.label}` + (G.slots.model ? ` with ${G.slots.model.label}` : ' (model will be auto-trained)')
    : 'Choose training and production data to begin.';
}
$('#opt-target').addEventListener('change', updateOptions);
$('#opt-batchcol').addEventListener('change', () => { $('#opt-batches').disabled = !!$('#opt-batchcol').value; });
$('#opt-batches').addEventListener('input', e => $('#opt-batches-val').textContent = e.target.value);
$('#run-btn').addEventListener('click', () => {
  const src = s => s ? (s.kind === 'upload' ? { kind: 'upload', id: s.id } : { kind: 'sample', name: s.name }) : null;
  runAnalysis({ train: src(G.slots.train), prod: src(G.slots.prod), model: src(G.slots.model),
    target_col: $('#opt-target').value, sensitive_feat: $('#opt-sensitive').value || null,
    batch_col: $('#opt-batchcol').value || null, n_batches: +$('#opt-batches').value });
});
setSlot('model', null);

// ── run ───────────────────────────────────────────────────
async function runAnalysis(payload) {
  const ov = $('#overlay'), sub = $('#ld-sub');
  const msgs = ['Loading data…', 'Checking data quality…', 'Preparing model…', 'Running KS / Chi-square drift tests…',
    'Measuring accuracy, F1, ROC-AUC…', 'Analysing fairness across groups…', 'Generating alerts…', 'Computing health score…'];
  let i = 0; sub.textContent = msgs[0];
  const tick = setInterval(() => { if (i < msgs.length - 1) sub.textContent = msgs[++i]; }, 450);
  ov.classList.add('show');
  try {
    const d = await api('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    renderAll(d); show('overview');
    toast(`Analysis complete — health ${d.health.score}/100 (${d.health.status})`, true);
  } catch (e) { toast('⚠ ' + e.message); }
  finally { clearInterval(tick); ov.classList.remove('show'); }
}

// ── render all ────────────────────────────────────────────
function renderAll(d) {
  G.R = d;
  setRunNav(true);
  const s = d.summary, m = d.meta;
  $('#run-pill').hidden = false;
  $('#run-pill').textContent = `Run ${d.run_id} · ${m.prod_name} · ${s.n_batches} batches`;
  const badge = (id, n, cls) => { const b = $('#nb-' + id); b.textContent = n || ''; b.className = 'nb ' + (n ? cls : ''); };
  badge('drift', s.n_drift_alerts, 'w'); badge('bias', s.n_bias_alerts, 'c');
  badge('perf', s.n_perf_alerts, 'w'); badge('quality', d.data_quality.issues.length, 'w');
  badge('alerts', s.critical_alerts + s.warning_alerts, s.critical_alerts ? 'c' : 'w');
  const hb = $('#nb-overview'); hb.textContent = Math.round(d.health.score);
  hb.className = 'nb ' + (d.health.score >= 80 ? 'g' : d.health.score >= 60 ? 'w' : 'c');
  for (const fn of [renderOverview, renderDrift, renderPerf, renderBias, renderQuality, renderAlerts, renderData]) {
    try { fn(d); } catch (e) { console.error(fn.name, e); }
  }
}

// ── overview ──────────────────────────────────────────────
function healthColor(v) { return v >= 80 ? C.green : v >= 60 ? C.amber : C.red; }
function gauge(score) {
  const r = 62, c = 2 * Math.PI * r, col = healthColor(score), off = c * (1 - score / 100);
  return `<svg viewBox="0 0 150 150"><circle cx="75" cy="75" r="${r}" fill="none" stroke="#1c2537" stroke-width="12"/>
    <circle cx="75" cy="75" r="${r}" fill="none" stroke="${col}" stroke-width="12" stroke-linecap="round"
      stroke-dasharray="${c}" stroke-dashoffset="${off}" transform="rotate(-90 75 75)" style="filter:drop-shadow(0 0 6px ${col}88)"/>
    <text x="75" y="80" text-anchor="middle" font-family="Syne, system-ui, sans-serif" font-weight="800" font-size="38" fill="${col}">${Math.round(score)}</text>
    <text x="75" y="101" text-anchor="middle" font-size="10" fill="${C.dim}">/ 100</text></svg>`;
}
function kpi(label, value, sub, cls = '') {
  return `<div class="kpi ${cls}"><div class="kpi-label">${esc(label)}</div><div class="kpi-value">${value}</div><div class="kpi-sub">${sub}</div></div>`;
}
function renderOverview(d) {
  const s = d.summary, m = d.meta, h = d.health, model = d.model;
  $('#ov-sub').innerHTML = `${esc(m.train_name)} (${m.train_rows.toLocaleString()} rows) → <b>${esc(m.prod_name)}</b> (${m.prod_rows.toLocaleString()} rows) · model: ${esc(model.algorithm)} <span class="pill ${model.source === 'auto-trained' ? 'info' : 'dim'}">${esc(model.source)}</span> · ${esc(d.created_at)}`;
  $('#dl-report').href = `/api/report/${d.run_id}`;
  $('#view-report').href = `/api/report/${d.run_id}?view=1`;
  $('#dl-scored').href = `/api/download/${d.run_id}/scored`;
  $('#dl-alerts').href = `/api/download/${d.run_id}/alerts`;
  $('#ov-notices').innerHTML = (m.notices || []).map(n => `<div class="notice ${/version/i.test(n) ? 'warn' : ''}">ℹ️ ${esc(n)}</div>`).join('');

  $('#gauge').innerHTML = gauge(h.score);
  $('#health-status').textContent = h.status; $('#health-status').style.color = healthColor(h.score);
  const names = { drift: 'Data drift', performance: 'Performance', bias: 'Fairness', data_quality: 'Data quality' };
  $('#comp-bars').innerHTML = Object.entries(h.components).map(([k, v]) => `<div class="cb"><span>${names[k] || k}</span>
    <div class="cb-track"><div class="cb-fill" style="width:${v ?? 0}%;background:${v === null ? C.dim : healthColor(v)}"></div></div>
    <span class="num">${v === null ? 'n/a' : Math.round(v)}</span></div>`).join('');

  const icon = { high: '🔴', medium: '🟡', low: '🔵', ok: '🟢' };
  $('#recs').innerHTML = d.recommendations.map(r => `<li><span>${icon[r.priority] || '•'}</span><div>
    <div class="rt">${esc(r.title)}</div><div class="rd">${esc(r.detail)}</div></div></li>`).join('');

  const lastD = d.drift[d.drift.length - 1], lastB = d.bias[d.bias.length - 1];
  $('#kpis').innerHTML = [
    kpi('Batches analysed', s.n_batches, `${m.prod_rows.toLocaleString()} production rows`, 'info'),
    kpi('Batches with drift', `${s.n_drift_alerts}/${s.n_batches}`, `latest: ${lastD.pct_drifted.toFixed(0)}% of features`, s.n_drift_alerts ? (lastD.severity === 'high' ? 'bad' : 'warn') : 'good'),
    kpi('Latest accuracy', s.last_accuracy === null ? 'n/a' : f(s.last_accuracy), s.last_accuracy === null ? 'no labels in production' : `F1 ${f(s.last_f1)}`,
      s.last_accuracy === null ? '' : (d.perf[d.perf.length - 1].alerts && Object.values(d.perf[d.perf.length - 1].alerts).some(Boolean) ? 'warn' : 'good')),
    kpi('Batches with bias', d.bias.length ? `${s.n_bias_alerts}/${s.n_batches}` : 'n/a', lastB ? `latest gap ${pct(lastB.dpd, 1)}` : 'no sensitive column', s.n_bias_alerts ? 'bad' : (d.bias.length ? 'good' : '')),
    kpi('Alerts', s.total_alerts, `${s.critical_alerts} critical · ${s.warning_alerts} warning · ${s.info_alerts} info`, s.critical_alerts ? 'bad' : s.warning_alerts ? 'warn' : 'good'),
  ].join('');

  const labels = d.drift.map(x => blabel(x.batch_id));
  const dthr = d.thresholds.drift.drift_share_threshold;
  chart('ov-drift', { type: 'bar', data: { labels, datasets: [
    { label: '% features drifted', data: d.drift.map(x => x.pct_drifted / 100),
      backgroundColor: d.drift.map(x => x.drift_detected ? (x.severity === 'high' ? C.red : C.amber) : C.green + '99'), borderRadius: 4 },
    { ...thrLine('limit', dthr, labels.length, C.amber), type: 'line' }] },
    options: { plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 1, ticks: { callback: v => Math.round(v * 100) + '%' } } } } });

  $('#ov-perf-empty').hidden = d.perf.length > 0;
  chart('ov-perf', { type: 'line', data: { labels: d.perf.map(p => blabel(p.batch_id)), datasets: [
    line('Accuracy', d.perf.map(p => p.accuracy), C.blue), line('F1', d.perf.map(p => p.f1_score), C.green),
    thrLine('min F1', d.thresholds.performance.min_f1_score, d.perf.length, C.red)] },
    options: { scales: { y: { min: 0, max: 1 } } } });

  $('#ov-bias-empty').hidden = d.bias.length > 0;
  chart('ov-bias', { type: 'line', data: { labels: d.bias.map(b => blabel(b.batch_id)), datasets: [
    line('Approval-rate gap (DPD)', d.bias.map(b => b.insufficient_data ? null : b.dpd), C.violet,
      { pointBackgroundColor: d.bias.map(b => b.bias ? C.red : C.green) }),
    thrLine('limit', d.thresholds.bias.demographic_parity_threshold, d.bias.length, C.red)] },
    options: { scales: { y: { min: 0, suggestedMax: .3 } } } });

  // Timeline: one row per check, one column per batch
  const n = d.drift.length;
  const cols = `grid-template-columns:120px repeat(${n},minmax(54px,1fr))`;
  const cell = (cls, txt, title = '') => `<div class="tl-cell ${cls}" title="${esc(title)}">${txt}</div>`;
  const rows = [
    ['Data drift', d.drift.map(x => x.drift_detected ? cell(x.severity === 'high' ? 'bad' : 'warn', x.pct_drifted.toFixed(0) + '%', x.drifted_features.join(', ')) : cell('ok', x.pct_drifted.toFixed(0) + '%'))],
    ['Decisions', d.drift.map(x => !x.prediction_drift ? cell('na', '—') : cell(x.prediction_drift.drift ? 'warn' : 'ok', pct(x.prediction_drift.current_positive_rate), 'share predicted positive'))],
    ['Performance', d.drift.map(x => { const p = d.perf.find(p => p.batch_id === x.batch_id);
      return !p ? cell('na', 'no labels') : cell(Object.values(p.alerts).some(Boolean) ? (p.f1_score < d.thresholds.performance.min_f1_score - .1 ? 'bad' : 'warn') : 'ok', 'F1 ' + f(p.f1_score, 2)); })],
    ['Fairness', d.drift.map(x => { const b = d.bias.find(b => b.batch_id === x.batch_id);
      return !b ? cell('na', '—') : b.insufficient_data ? cell('na', 'too few') : cell(b.bias ? 'bad' : 'ok', 'gap ' + pct(b.dpd), (b.reasons || []).join(' ')); })],
  ];
  $('#timeline').innerHTML = `<div class="tl-row head" style="${cols}"><div></div>${d.drift.map(x => `<div style="text-align:center">${esc(d.meta.batch_labels[x.batch_id - 1])}</div>`).join('')}</div>` +
    rows.map(([name, cells]) => `<div class="tl-row" style="${cols}"><div class="muted">${name}</div>${cells.join('')}</div>`).join('');
}

// ── drift ─────────────────────────────────────────────────
function psiColor(p) {
  // < 0.10 small (dark → muted), 0.10–0.25 moderate (amber), ≥ 0.25 large (red)
  p = p || 0;
  const lerp = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * Math.min(1, Math.max(0, t))));
  const dark = [24, 32, 48], muted = [92, 78, 30], amber = [214, 150, 0], red = [235, 50, 80];
  const c = p < .1 ? lerp(dark, muted, p / .1) : p < .25 ? lerp(amber, [240, 110, 40], (p - .1) / .15) : lerp([240, 90, 60], red, (p - .25) / .25);
  return `rgb(${c.join(',')})`;
}
function renderDrift(d) {
  const last = d.drift[d.drift.length - 1];
  const pdOn = d.drift.filter(x => x.prediction_drift?.drift).length;
  const top = [...last.features].sort((a, b) => (b.psi || 0) - (a.psi || 0))[0];
  $('#drift-kpis').innerHTML = [
    kpi('Batches with dataset drift', `${d.summary.n_drift_alerts}/${d.drift.length}`, `limit: ≥ ${pct(d.thresholds.drift.drift_share_threshold)} of features drifted`, d.summary.n_drift_alerts ? 'warn' : 'good'),
    kpi('Latest batch', `${last.drifted_features.length}/${last.total_features_tested}`, `features drifted · severity ${last.severity}`, last.drift_detected ? (last.severity === 'high' ? 'bad' : 'warn') : 'good'),
    kpi('Biggest shift (latest)', top ? esc(top.name) : '—', top ? `PSI ${f(top.psi)} · ${top.test}` : '', top && top.psi >= .25 ? 'bad' : top && top.psi >= .1 ? 'warn' : 'good'),
    kpi('Prediction drift', `${pdOn}/${d.drift.length}`, 'batches where decisions shifted', pdOn ? 'warn' : 'good'),
  ].join('');

  const labels = d.drift.map(x => blabel(x.batch_id));
  chart('drift-trend', { type: 'bar', data: { labels, datasets: [
    { label: '% features drifted', data: d.drift.map(x => x.pct_drifted / 100), backgroundColor: d.drift.map(x => x.drift_detected ? C.amber + 'cc' : C.green + '88'), borderRadius: 4, yAxisID: 'y' },
    { ...line('Avg drift score (KS / TVD)', d.drift.map(x => x.overall_score), C.blue), type: 'line', yAxisID: 'y' },
    { ...line('Max PSI', d.drift.map(x => x.max_psi), C.red), type: 'line', yAxisID: 'y1' },
    { ...thrLine('dataset-drift limit', d.thresholds.drift.drift_share_threshold, labels.length, C.amber), type: 'line', yAxisID: 'y' }] },
    options: { scales: { y: { min: 0, max: 1, title: { display: true, text: 'share / score' } },
      y1: { position: 'right', min: 0, grid: { drawOnChartArea: false }, title: { display: true, text: 'PSI' } } } } });

  const pd = d.drift.map(x => x.prediction_drift);
  chart('pred-trend', { type: 'line', data: { labels, datasets: [
    line('Predicted positive rate', pd.map(p => p?.current_positive_rate ?? null), C.violet, { pointBackgroundColor: pd.map(p => p?.drift ? C.red : C.green) }),
    thrLine('Training predicted positive rate', pd[0]?.reference_positive_rate ?? null, labels.length, C.mid)] },
    options: { scales: { y: { min: 0, max: 1, ticks: { callback: v => Math.round(v * 100) + '%' } } } } });

  // heatmap
  const feats = last.features.map(x => x.name);
  $('#heatmap').innerHTML = `<table class="heat"><tr><th>feature</th>${labels.map(l => `<th>${esc(l)}</th>`).join('')}</tr>` +
    feats.map(fn => `<tr><th>${esc(fn)}</th>${d.drift.map(b => { const x = b.features.find(z => z.name === fn);
      return x ? `<td style="background:${psiColor(x.psi)}" title="${esc(fn)} · ${esc(x.test)} p=${f(x.p, 4)} · PSI ${f(x.psi)}">${f(x.psi, 2)}${x.drift ? ' ●' : ''}</td>` : '<td>—</td>'; }).join('')}</tr>`).join('') + '</table>';

  // distribution
  const sel = $('#dist-feature');
  const keys = Object.keys(d.distributions || {});
  const ranked = [...keys].sort((a, b) => (last.features.find(x => x.name === b)?.psi || 0) - (last.features.find(x => x.name === a)?.psi || 0));
  sel.innerHTML = ranked.map(k => `<option>${esc(k)}</option>`).join('');
  sel.onchange = () => renderDist(sel.value);
  if (ranked.length) renderDist(ranked[0]);

  const bs = $('#drift-batch');
  bs.innerHTML = d.drift.map(x => `<option value="${x.batch_id}" ${x === last ? 'selected' : ''}>${esc(d.meta.batch_labels[x.batch_id - 1])}</option>`).join('');
  bs.onchange = () => renderDriftTable(+bs.value);
  renderDriftTable(last.batch_id);
}
function renderDist(name) {
  const dist = G.R.distributions[name];
  if (!dist) return;
  let labels, tr, pr;
  const all = dist.type === 'numerical' ? dist.train.concat(dist.prod) : [];
  const uniq = [...new Set(all)];
  if (dist.type === 'numerical' && uniq.length <= 30 && uniq.every(Number.isInteger)) {
    // small integer feature (e.g. number of accounts) → one bar per value
    labels = uniq.sort((a, b) => a - b);
    const share = arr => labels.map(v => arr.filter(x => x === v).length / arr.length);
    tr = share(dist.train); pr = share(dist.prod);
  } else if (dist.type === 'numerical') {
    let lo = Math.min(...all), hi = Math.max(...all); if (lo === hi) hi = lo + 1;
    const bins = 24, w = (hi - lo) / bins;
    const hist = arr => { const h = Array(bins).fill(0); arr.forEach(v => h[Math.min(bins - 1, Math.floor((v - lo) / w))]++); return h.map(c => c / arr.length); };
    labels = Array.from({ length: bins }, (_, i) => (lo + w * (i + .5)).toLocaleString(undefined, { maximumFractionDigits: w < 1 ? 2 : 0 }));
    tr = hist(dist.train); pr = hist(dist.prod);
  } else { labels = dist.categories; tr = dist.train; pr = dist.prod; }
  chart('dist-chart', { type: 'bar', data: { labels, datasets: [
    { label: 'Training (reference)', data: tr, backgroundColor: C.blue + '99', borderRadius: 2, barPercentage: 1, categoryPercentage: .9 },
    { label: 'Production (all batches)', data: pr, backgroundColor: C.red + '99', borderRadius: 2, barPercentage: 1, categoryPercentage: .9 }] },
    options: { scales: { y: { title: { display: true, text: 'share of rows' }, ticks: { callback: v => Math.round(v * 100) + '%' } }, x: { title: { display: true, text: name } } } } });
}
function renderDriftTable(bid) {
  const b = G.R.drift.find(x => x.batch_id === bid);
  const sev = s => `<span class="pill ${s === 'high' ? 'bad' : s === 'moderate' ? 'warn' : 'ok'}">${s}</span>`;
  $('#drift-table').innerHTML = `<thead><tr><th>Feature</th><th>Type</th><th>Test</th><th class="num">Score</th><th class="num">p-value</th><th class="num">PSI</th><th>Size</th><th>Drift?</th><th>Change</th></tr></thead><tbody>` +
    [...b.features].sort((a, c) => (c.psi || 0) - (a.psi || 0)).map(x => `<tr><td><b>${esc(x.name)}</b></td><td class="muted">${x.type}</td><td>${x.test}</td>
      <td class="num">${f(x.score)}</td><td class="num">${x.p < 0.0001 ? '&lt;0.0001' : f(x.p, 4)}</td><td class="num">${f(x.psi)}</td><td>${sev(x.severity)}</td>
      <td>${x.drift ? '<span class="pill bad">drift</span>' : '<span class="pill ok">stable</span>'}</td>
      <td class="muted">${x.ref_mean !== null ? `mean ${f(x.ref_mean, 2)} → ${f(x.cur_mean, 2)}` : esc(x.top_shift)}</td></tr>`).join('') + '</tbody>';
}

// ── performance ───────────────────────────────────────────
function renderPerf(d) {
  const has = d.perf.length > 0;
  $('#perf-empty').hidden = has; $('#perf-body').hidden = !has;
  if (!has) return;
  const t = d.thresholds.performance, last = d.perf[d.perf.length - 1], bm = d.model.baseline_metrics || {};
  const k = (label, v, min, base) => kpi(label, f(v), `min ${min ?? '—'} · baseline ${f(base)}`, v === null ? '' : (min !== undefined && v < min ? (v < min - .1 ? 'bad' : 'warn') : 'good'));
  $('#perf-kpis').innerHTML = [k('Accuracy', last.accuracy, t.min_accuracy, bm.accuracy), k('Precision', last.precision, t.min_precision, bm.precision),
    k('Recall', last.recall, t.min_recall, bm.recall), k('F1-score', last.f1_score, t.min_f1_score, bm.f1_score),
    kpi('ROC-AUC', f(last.roc_auc), `baseline ${f(bm.roc_auc)}`, last.roc_auc === null ? '' : last.roc_auc < .7 ? 'warn' : 'good')].join('');
  const labels = d.perf.map(p => blabel(p.batch_id));
  chart('perf-trend', { type: 'line', data: { labels, datasets: [
    line('Accuracy', d.perf.map(p => p.accuracy), C.blue), line('Precision', d.perf.map(p => p.precision), C.violet),
    line('Recall', d.perf.map(p => p.recall), C.orange), line('F1', d.perf.map(p => p.f1_score), C.green),
    line('ROC-AUC', d.perf.map(p => p.roc_auc), '#3dd6d0', { borderDash: [2, 2] }),
    thrLine('min accuracy', t.min_accuracy, labels.length, C.blue), thrLine('min F1', t.min_f1_score, labels.length, C.green)] },
    options: { scales: { y: { min: 0, max: 1.02 } } } });

  const cs = $('#cm-batch');
  cs.innerHTML = d.perf.map(p => `<option value="${p.batch_id}" ${p === last ? 'selected' : ''}>${esc(d.meta.batch_labels[p.batch_id - 1])}</option>`).join('');
  cs.onchange = () => renderCM(+cs.value); renderCM(last.batch_id);

  const g = d.degradation;
  const tc = { degrading: C.red, improving: C.green, stable: C.amber };
  $('#degr').innerHTML = `<div style="font-family:var(--font-display);font-weight:800;font-size:20px;color:${tc[g.trend] || C.mid};margin-bottom:10px">${{ degrading: '📉', improving: '📈', stable: '➡️' }[g.trend] || '…'} ${esc((g.trend || '').replace('_', ' ').toUpperCase())}</div>
    <div class="degr"><div><span>Baseline accuracy</span><b>${f(g.baseline_accuracy)}</b></div><div><span>Latest accuracy</span><b>${f(g.latest_accuracy)}</b></div>
    <div><span>Accuracy slope / batch</span><b>${f(g.acc_slope, 4)}</b></div><div><span>F1 slope / batch</span><b>${f(g.f1_slope, 4)}</b></div>
    <div><span>Accuracy drop vs baseline</span><b>${f(g.acc_drop_from_baseline)}</b></div><div><span>F1 drop vs baseline</span><b>${f(g.f1_drop_from_baseline)}</b></div></div>
    <p class="muted small" style="margin-top:8px">Baseline = ${esc(g.baseline_source || '—')}. Trend uses the last ${g.batches_analyzed} batches.</p>`;

  $('#perf-table').innerHTML = `<thead><tr><th>Batch</th><th class="num">Rows</th><th class="num">Acc</th><th class="num">Prec</th><th class="num">Rec</th><th class="num">F1</th><th class="num">AUC</th><th class="num">Actual +</th><th class="num">Predicted +</th><th></th></tr></thead><tbody>` +
    d.perf.map(p => `<tr><td>${esc(d.meta.batch_labels[p.batch_id - 1])}</td><td class="num">${p.sample_count}</td><td class="num">${f(p.accuracy)}</td><td class="num">${f(p.precision)}</td><td class="num">${f(p.recall)}</td><td class="num">${f(p.f1_score)}</td><td class="num">${f(p.roc_auc)}</td><td class="num">${pct(p.positive_rate_true)}</td><td class="num">${pct(p.positive_rate_pred)}</td>
      <td>${Object.values(p.alerts).some(Boolean) ? '<span class="pill warn">alert</span>' : '<span class="pill ok">ok</span>'}</td></tr>`).join('') + '</tbody>';
}
function renderCM(bid) {
  const p = G.R.perf.find(x => x.batch_id === bid), cm = p.confusion_matrix || [];
  const cls = G.R.model.target_classes || cm.map((_, i) => String(i));
  if (cm.length === 2) {
    const [[tn, fp], [fn, tp]] = cm, tot = tn + fp + fn + tp || 1;
    const cell = (v, good, lab) => `<div class="cm-c" style="background:${good ? 'rgba(0,255,136,' : 'rgba(255,61,90,'}${.12 + .55 * v / tot})">${v}<small>${lab}</small></div>`;
    $('#cm').innerHTML = `<div class="cm-grid"><div></div><div class="cm-h">Predicted ${esc(cls[0])}</div><div class="cm-h">Predicted ${esc(cls[1])}</div>
      <div class="cm-h">Actual ${esc(cls[0])}</div>${cell(tn, 1, 'true negative')}${cell(fp, 0, 'false positive')}
      <div class="cm-h">Actual ${esc(cls[1])}</div>${cell(fn, 0, 'false negative')}${cell(tp, 1, 'true positive')}</div>`;
    $('#cm-note').textContent = `False positives = wrongly predicted "${cls[1]}". False negatives = missed "${cls[1]}" cases.`;
  } else {
    $('#cm').innerHTML = `<table class="tbl"><tr><th></th>${cm.map((_, i) => `<th>pred ${esc(cls[i])}</th>`).join('')}</tr>${cm.map((r, i) => `<tr><th>actual ${esc(cls[i])}</th>${r.map(v => `<td class="num">${v}</td>`).join('')}</tr>`).join('')}</table>`;
    $('#cm-note').textContent = '';
  }
}

// ── bias ──────────────────────────────────────────────────
function renderBias(d) {
  const has = d.bias.length > 0;
  $('#bias-empty').hidden = has; $('#bias-body').hidden = !has;
  if (!has) return;
  const t = d.thresholds.bias, last = d.bias[d.bias.length - 1], lastValid = [...d.bias].reverse().find(b => !b.insufficient_data) || last;
  $('#bias-sub').innerHTML = `Sensitive attribute: <b>${esc(d.meta.sensitive_feat)}</b>. Does the model give positive outcomes to some groups much more often than others?`;
  $('#bias-kpis').innerHTML = [
    kpi('Batches with bias', `${d.summary.n_bias_alerts}/${d.bias.length}`, 'statistically significant only', d.summary.n_bias_alerts ? 'bad' : 'good'),
    kpi('Approval-rate gap (DPD)', pct(lastValid.dpd, 1), `limit ${pct(t.demographic_parity_threshold)} · latest valid batch`, lastValid.dpd > t.demographic_parity_threshold ? (lastValid.bias ? 'bad' : 'warn') : 'good'),
    kpi('Disparate impact', f(lastValid.dir, 2), `80% rule: ≥ ${t.disparate_impact_threshold}`, lastValid.dir < t.disparate_impact_threshold ? (lastValid.bias ? 'bad' : 'warn') : 'good'),
    kpi('Equalized odds gap', lastValid.eod === null ? 'n/a' : pct(lastValid.eod, 1), lastValid.eod === null ? 'needs labels' : `limit ${pct(t.equalized_odds_threshold)}`, lastValid.eod === null ? '' : lastValid.eod > t.equalized_odds_threshold ? 'warn' : 'good'),
    kpi('Least favoured group', esc(lastValid.disfavored || '—'), `most favoured: ${esc(lastValid.favored || '—')}`, lastValid.bias ? 'bad' : 'info'),
  ].join('');

  const labels = d.bias.map(b => blabel(b.batch_id));
  const groups = [...new Set(d.bias.flatMap(b => b.groups.map(g => g.name)))];
  chart('bias-groups', { type: 'bar', data: { labels, datasets: groups.map((g, i) => ({ label: g,
      data: d.bias.map(b => b.groups.find(x => x.name === g)?.pos_rate ?? null), backgroundColor: PALETTE[i % PALETTE.length] + 'cc', borderRadius: 3 })) },
    options: { scales: { y: { min: 0, max: 1, ticks: { callback: v => Math.round(v * 100) + '%' } } } } });
  chart('bias-trend', { type: 'line', data: { labels, datasets: [
    line('DPD (gap)', d.bias.map(b => b.insufficient_data ? null : b.dpd), C.violet, { pointBackgroundColor: d.bias.map(b => b.bias ? C.red : C.green) }),
    line('Disparate impact ratio', d.bias.map(b => b.insufficient_data ? null : b.dir), C.blue),
    line('Equalized odds gap', d.bias.map(b => b.eod), C.orange, { borderDash: [3, 3] }),
    thrLine('DPD limit', t.demographic_parity_threshold, labels.length, C.red), thrLine('80% rule', t.disparate_impact_threshold, labels.length, C.blue)] },
    options: { scales: { y: { min: 0, max: 1.05 } } } });

  const bs = $('#bias-batch');
  bs.innerHTML = d.bias.map(b => `<option value="${b.batch_id}" ${b === last ? 'selected' : ''}>${esc(d.meta.batch_labels[b.batch_id - 1])}</option>`).join('');
  bs.onchange = () => renderBiasTable(+bs.value); renderBiasTable(last.batch_id);
}
function renderBiasTable(bid) {
  const b = G.R.bias.find(x => x.batch_id === bid);
  $('#bias-table').innerHTML = `<thead><tr><th>Group</th><th class="num">Rows</th><th class="num">Predicted positive</th><th class="num">Actually positive</th><th class="num">TPR</th><th class="num">FPR</th><th class="num">Accuracy</th><th>Used</th></tr></thead><tbody>` +
    b.groups.map(g => `<tr><td><b>${esc(g.name)}</b>${g.name === b.favored ? ' <span class="pill info">favoured</span>' : ''}${g.name === b.disfavored && b.bias ? ' <span class="pill bad">disadvantaged</span>' : ''}</td>
      <td class="num">${g.n}</td><td class="num">${pct(g.pos_rate, 1)}</td><td class="num">${pct(g.actual_pos_rate, 1)}</td><td class="num">${pct(g.tpr, 1)}</td><td class="num">${pct(g.fpr, 1)}</td><td class="num">${f(g.accuracy)}</td>
      <td>${g.included ? '<span class="pill ok">yes</span>' : `<span class="pill dim" title="fewer than ${G.R.thresholds.bias.min_group_size} rows">too small</span>`}</td></tr>`).join('') + '</tbody>';
  const r = b.reasons || [];
  $('#bias-reasons').innerHTML = `<div class="reasons">${r.length ? r.map(x => `<div class="notice ${b.bias ? 'warn' : ''}">${b.bias ? '⚠' : 'ℹ️'} ${esc(x)}</div>`).join('')
    : `<div class="notice">✓ No significant fairness gap in this batch (p = ${f(b.p_value, 3)}).</div>`}</div>`;
}

// ── quality ───────────────────────────────────────────────
function renderQuality(d) {
  const q = d.data_quality;
  const sc = Math.round(q.quality_score * 100);
  $('#dq-kpis').innerHTML = [
    kpi('Quality score', sc + '/100', `${q.issues.length} issue(s)`, sc >= 85 ? 'good' : sc >= 60 ? 'warn' : 'bad'),
    kpi('Missing cells', q.total_missing_pct.toFixed(2) + '%', 'across all columns', q.total_missing_pct > 2 ? 'warn' : 'good'),
    kpi('Duplicate rows', q.duplicate_rows, `of ${q.rows.toLocaleString()} rows`, q.duplicate_rows > .05 * q.rows ? 'warn' : 'good'),
    kpi('Schema', q.missing_columns.length ? `${q.missing_columns.length} missing` : 'OK', q.extra_columns.length ? `${q.extra_columns.length} extra column(s)` : 'columns match training', q.missing_columns.length ? 'bad' : 'good'),
  ].join('');
  $('#dq-issues').innerHTML = q.issues.length ? q.issues.map(i => `<li>⚠ ${esc(i)}</li>`).join('') : '<li class="none">✓ No data quality problems detected.</li>';
  $('#dq-table').innerHTML = `<thead><tr><th>Column</th><th>Type</th><th class="num">Missing</th><th class="num">Out of training range</th><th>Training range</th><th>New categories</th><th></th></tr></thead><tbody>` +
    q.column_results.map(c => `<tr><td><b>${esc(c.column)}</b></td><td class="muted">${c.dtype}</td><td class="num">${c.missing_pct.toFixed(1)}%</td>
      <td class="num">${c.dtype === 'numeric' ? c.out_of_range_pct.toFixed(1) + '%' : '—'}</td>
      <td class="muted">${c.dtype === 'numeric' ? `${c.train_min} … ${c.train_max}` : '—'}</td>
      <td>${c.unseen_categories.length ? c.unseen_categories.map(x => `<span class="pill warn">${esc(x)}</span>`).join(' ') : '—'}</td>
      <td>${c.issue ? '<span class="pill warn">issue</span>' : '<span class="pill ok">ok</span>'}</td></tr>`).join('') + '</tbody>';
}

// ── alerts ────────────────────────────────────────────────
function renderAlerts(d) {
  const types = [...new Set(d.alerts.map(a => a.type))];
  G.alertFilter.type = new Set(types);
  const counts = l => d.alerts.filter(a => a.level === l).length;
  $('#alert-filters').innerHTML = ['CRITICAL', 'WARNING', 'INFO'].map(l => `<span class="chip on" data-level="${l}">${{ CRITICAL: '🔴', WARNING: '🟡', INFO: '🔵' }[l]} ${l} (${counts(l)})</span>`).join('') +
    '<span style="width:12px"></span>' + types.map(t => `<span class="chip on" data-type="${esc(t)}">${esc(t)}</span>`).join('');
  $$('#alert-filters .chip').forEach(ch => ch.addEventListener('click', () => {
    ch.classList.toggle('on');
    const set = ch.dataset.level ? G.alertFilter.level : G.alertFilter.type, key = ch.dataset.level || ch.dataset.type;
    set.has(key) ? set.delete(key) : set.add(key);
    renderAlertList();
  }));
  renderAlertList();
}
function renderAlertList() {
  const list = G.R.alerts.filter(a => G.alertFilter.level.has(a.level) && G.alertFilter.type.has(a.type));
  const lv = { CRITICAL: 'bad', WARNING: 'warn', INFO: 'info' };
  $('#alert-list').innerHTML = list.length ? list.map(a => `<div class="alert ${a.level}"><div class="alert-top">
      <span class="pill ${lv[a.level]}">${a.level}</span><span class="pill dim">${esc(a.type)}</span><span class="alert-title">${esc(a.title)}</span>
      <span class="alert-meta">${a.batch ? esc(G.R.meta.batch_labels[a.batch - 1]) : 'whole dataset'}${a.value !== null ? ` · ${esc(a.metric)} = ${f(a.value)}` : ''}${a.threshold !== null ? ` (limit ${a.threshold})` : ''}</span></div>
      <div class="alert-msg">${esc(a.message)}</div>${a.recommendation ? `<div class="alert-rec">→ ${esc(a.recommendation)}</div>` : ''}</div>`).join('')
    : `<div class="card empty">✅ No alerts match the filter.</div>`;
}

// ── data explorer ─────────────────────────────────────────
function tableHTML(cols, rows, numFmt = true) {
  const cell = v => typeof v === 'number' ? `<td class="num">${Number.isInteger(v) ? v : v.toFixed(3)}</td>` : `<td>${esc(v)}</td>`;
  return `<thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(cell).join('')}</tr>`).join('')}</tbody>`;
}
function renderData(d) {
  const p = d.data_preview; if (!p) return;
  $('#dx-train-title').textContent = `Training data — ${p.train.shape[0].toLocaleString()} × ${p.train.shape[1]} · ${p.train.missing} missing (first 10 rows)`;
  $('#dx-prod-title').textContent = `Production data — ${p.prod.shape[0].toLocaleString()} × ${p.prod.shape[1]} · ${p.prod.missing} missing (first 10 rows)`;
  $('#dx-train').innerHTML = tableHTML(p.train.columns, p.train.rows);
  $('#dx-prod').innerHTML = tableHTML(p.prod.columns, p.prod.rows);
  $('#dx-desc').innerHTML = tableHTML(p.train.describe.columns, p.train.describe.rows);
  const c = p.correlation;
  $('#dx-corr').innerHTML = c.columns.length ? `<table class="heat"><tr><th></th>${c.columns.map(x => `<th>${esc(x)}</th>`).join('')}</tr>` +
    c.values.map((r, i) => `<tr><th>${esc(c.columns[i])}</th>${r.map(v => `<td style="background:${v >= 0 ? `rgba(77,166,255,${Math.abs(v) * .85})` : `rgba(255,61,90,${Math.abs(v) * .85})`}">${v.toFixed(2)}</td>`).join('')}</tr>`).join('') + '</table>' : '<span class="muted">Not enough numeric columns.</span>';
}

// ── history ───────────────────────────────────────────────
async function loadHistory() {
  try {
    const { runs } = await api('/api/history');
    const st = s => `<span class="pill ${s === 'Healthy' ? 'ok' : s === 'Critical' ? 'bad' : 'warn'}">${esc(s)}</span>`;
    $('#hist-table').innerHTML = `<thead><tr><th>When</th><th>Production data</th><th>Model</th><th class="num">Health</th><th>Status</th><th class="num">Alerts</th><th class="num">Drift</th><th class="num">Bias</th><th class="num">Accuracy</th><th></th></tr></thead><tbody>` +
      (runs.length ? runs.map(r => `<tr><td class="muted">${esc(r.created_at)}</td><td><b>${esc(r.prod_name)}</b><br><span class="muted small">vs ${esc(r.train_name)}</span></td><td>${esc(r.model_name)}</td>
        <td class="num"><b style="color:${healthColor(r.health_score)}">${r.health_score}</b></td><td>${st(r.health_status)}</td><td class="num">${r.total_alerts} <span class="muted">(${r.critical}🔴)</span></td>
        <td class="num">${r.drift_batches}/${r.n_batches}</td><td class="num">${r.bias_batches}/${r.n_batches}</td><td class="num">${f(r.last_accuracy)}</td>
        <td style="white-space:nowrap"><button class="btn sm" onclick="openRun('${r.run_id}')">Open</button> <a class="btn sm ghost" href="/api/report/${r.run_id}">Report</a> <button class="btn sm ghost danger" onclick="deleteRun('${r.run_id}')">✕</button></td></tr>`).join('')
        : '<tr><td colspan="10" class="muted" style="text-align:center;padding:30px">No runs yet — start one from “New Analysis”.</td></tr>') + '</tbody>';
    const rs = [...runs].reverse();
    chart('hist-chart', { type: 'line', data: { labels: rs.map(r => r.created_at.slice(5, 16)), datasets: [
      line('Health score', rs.map(r => r.health_score), C.green, { pointBackgroundColor: rs.map(r => healthColor(r.health_score)), pointRadius: 5 })] },
      options: { plugins: { tooltip: { callbacks: { afterLabel: c => rs[c.dataIndex].prod_name } } }, scales: { y: { min: 0, max: 100 } } } });
  } catch (e) { toast(e.message); }
}
async function openRun(id) {
  try { renderAll(await api('/api/history/' + id)); show('overview'); } catch (e) { toast(e.message); }
}
async function deleteRun(id) {
  try { await api('/api/history/' + id, { method: 'DELETE' }); loadHistory(); toast('Run deleted', true); } catch (e) { toast(e.message); }
}
window.openRun = openRun; window.deleteRun = deleteRun; window.loadHistory = loadHistory;

init();
