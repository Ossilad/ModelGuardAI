"""
ModelGuard AI - HTML Report Generator
======================================
Builds a single self-contained HTML file (no internet needed) from a
monitoring result. Open it in any browser and use Print → Save as PDF to
get a PDF report.
"""

import html

STATUS_COLORS = {"Healthy": "#1a7f37", "Needs Attention": "#b7791f", "Critical": "#c62828"}
LEVEL_COLORS = {"CRITICAL": "#c62828", "WARNING": "#b7791f", "INFO": "#2563eb"}


def _e(v) -> str:
    return html.escape("—" if v is None else str(v))


def _f(v, n=3) -> str:
    return "—" if v is None else f"{v:.{n}f}"


def _pct(v, n=0) -> str:
    return "—" if v is None else f"{v * 100:.{n}f}%"


def _line_chart(series: dict, labels: list, height=180, width=640, y_max=1.0,
                threshold=None, title="") -> str:
    """Tiny dependency-free SVG line chart."""
    if not labels:
        return ""
    pad_l, pad_b, pad_t, pad_r = 42, 26, 24, 12
    w, h = width - pad_l - pad_r, height - pad_b - pad_t
    n = len(labels)
    x = lambda i: pad_l + (w * i / max(n - 1, 1))
    y = lambda v: pad_t + h - (h * min(max(v, 0), y_max) / y_max)
    colors = ["#2563eb", "#16a34a", "#9333ea", "#ea580c"]
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
           f'aria-label="{_e(title)}" style="max-width:{width}px">']
    out.append(f'<text x="{pad_l}" y="14" font-size="12" font-weight="600" fill="#111">'
               f'{_e(title)}</text>')
    for t in range(0, 5):
        v = y_max * t / 4
        out.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                   f'stroke="#e5e7eb"/><text x="{pad_l - 6}" y="{y(v) + 4:.1f}" font-size="10" '
                   f'text-anchor="end" fill="#6b7280">{v:.2f}</text>')
    if threshold is not None:
        out.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{y(threshold):.1f}" '
                   f'y2="{y(threshold):.1f}" stroke="#dc2626" stroke-dasharray="5 4"/>')
    for i, lab in enumerate(labels):
        out.append(f'<text x="{x(i):.1f}" y="{height - 8}" font-size="10" text-anchor="middle" '
                   f'fill="#6b7280">{_e(lab)}</text>')
    for k, (name, vals) in enumerate(series.items()):
        pts = [(x(i), y(v)) for i, v in enumerate(vals) if v is not None]
        if not pts:
            continue
        c = colors[k % len(colors)]
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2.2" points="'
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.2" fill="{c}"/>' for a, b in pts]
        out.append(f'<text x="{pad_l + w - 4}" y="{pad_t + 12 + 13 * k}" font-size="10.5" '
                   f'text-anchor="end" fill="{c}">● {_e(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def generate_html_report(r: dict) -> str:
    s, m, h, model = r["summary"], r["meta"], r["health"], r["model"]
    labels = m.get("batch_labels") or [f"B{d['batch_id']}" for d in r["drift"]]
    short = [str(l).replace("Batch ", "B") for l in labels]
    status_c = STATUS_COLORS.get(h["status"], "#333")
    th = r.get("thresholds", {})

    def table(headers, rows, cls=""):
        head = "".join(f"<th>{_e(x)}</th>" for x in headers)
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'

    flag = lambda b: ('<span class="bad">YES</span>' if b else '<span class="ok">no</span>')

    # Sections ------------------------------------------------------------
    comps = "".join(
        f'<div class="comp"><div class="k">{_e(k.replace("_", " ").title())}</div>'
        f'<div class="v">{"n/a" if v is None else f"{v:.0f}"}</div></div>'
        for k, v in h["components"].items())

    recs = "".join(
        f'<li><b>{_e(x["title"])}</b> <span class="tag {x["priority"]}">{_e(x["priority"])}</span>'
        f'<br><span class="muted">{_e(x["detail"])}</span></li>' for x in r["recommendations"])

    dq = r["data_quality"]
    dq_issues = "".join(f"<li>{_e(i)}</li>" for i in dq["issues"]) or \
        "<li class='ok'>No data quality issues found.</li>"

    drift_rows = [[_e(short[i]), f"{d['overall_score']:.3f}", f"{d['pct_drifted']:.0f}%",
                   f"{d['max_psi']:.3f}", _e(d["severity"]), flag(d["drift_detected"]),
                   _e(", ".join(d["drifted_features"][:5]) or "—")]
                  for i, d in enumerate(r["drift"])]
    last = r["drift"][-1] if r["drift"] else {"features": []}
    feat_rows = [[_e(f["name"]), _e(f["type"]), _e(f["test"]), _f(f["score"]), _f(f["p"], 4),
                  _f(f["psi"]), _e(f["severity"]), flag(f["drift"]),
                  _e(f"{_f(f['ref_mean'], 2)} → {_f(f['cur_mean'], 2)}"
                     if f["ref_mean"] is not None else f.get("top_shift") or "—")]
                 for f in sorted(last["features"], key=lambda f: -(f["psi"] or 0))]

    perf_rows = [[_e(short[p["batch_id"] - 1]), _f(p["accuracy"]), _f(p["precision"]),
                  _f(p["recall"]), _f(p["f1_score"]), _f(p["roc_auc"]),
                  str(p["sample_count"]), flag(any(p["alerts"].values()))] for p in r["perf"]]

    bias_rows = [[_e(short[b["batch_id"] - 1]), _f(b["dpd"]), _f(b["dir"], 2), _f(b["eod"]),
                  _f(b.get("p_value"), 4), _e(b["favored"]), _e(b["disfavored"]),
                  "insufficient data" if b["insufficient_data"] else flag(b["bias"])]
                 for b in r["bias"]]
    last_b = r["bias"][-1] if r["bias"] else None
    group_rows = [[_e(g["name"]), str(g["n"]), _pct(g["pos_rate"], 1), _pct(g["tpr"], 1),
                   _pct(g["fpr"], 1), _f(g["accuracy"]),
                   "yes" if g["included"] else "no (too few rows)"]
                  for g in (last_b["groups"] if last_b else [])]

    alert_rows = [[f'<span style="color:{LEVEL_COLORS[a["level"]]};font-weight:700">{a["level"]}</span>',
                   _e(a["type"]), _e("—" if a["batch"] == 0 else short[a["batch"] - 1]),
                   f"<b>{_e(a['title'])}</b><br>{_e(a['message'])}"
                   + (f"<br><i class='muted'>→ {_e(a['recommendation'])}</i>"
                      if a.get("recommendation") else "")]
                  for a in r["alerts"]]

    drift_chart = _line_chart({"Share of features drifted": [d["pct_drifted"] / 100 for d in r["drift"]],
                               "Avg drift score": [d["overall_score"] for d in r["drift"]]},
                              short, threshold=th.get("drift", {}).get("drift_share_threshold"),
                              title="Data drift per batch")
    perf_chart = _line_chart({"Accuracy": [p["accuracy"] for p in r["perf"]],
                              "F1-score": [p["f1_score"] for p in r["perf"]]},
                             [short[p["batch_id"] - 1] for p in r["perf"]],
                             threshold=th.get("performance", {}).get("min_f1_score"),
                             title="Model performance per batch") if r["perf"] else ""
    bias_chart = _line_chart({"Positive-rate gap (DPD)": [b["dpd"] for b in r["bias"]]},
                             short, y_max=max(0.5, max([b["dpd"] or 0 for b in r["bias"]] or [0]) + 0.05),
                             threshold=th.get("bias", {}).get("demographic_parity_threshold"),
                             title="Fairness gap per batch") if r["bias"] else ""

    bm = model.get("baseline_metrics") or {}
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>ModelGuard AI Report — {_e(r['run_id'])}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#111;
      max-width:1000px;margin:24px auto;padding:0 20px;line-height:1.45;font-size:14px}}
 h1{{margin:0;font-size:26px}} h2{{font-size:18px;margin:30px 0 10px;border-bottom:2px solid #111;
      padding-bottom:4px}} h3{{font-size:15px;margin:18px 0 6px}}
 .muted{{color:#555}} .ok{{color:#1a7f37;font-weight:600}} .bad{{color:#c62828;font-weight:700}}
 .hero{{display:flex;gap:24px;align-items:center;border:1px solid #ddd;border-radius:10px;padding:18px}}
 .score{{font-size:56px;font-weight:800;color:{status_c};line-height:1}}
 .status{{font-size:18px;font-weight:700;color:{status_c}}}
 .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}}
 .comp,.kpi{{border:1px solid #e5e7eb;border-radius:8px;padding:10px}} .comp .k,.kpi .k{{font-size:11px;
      text-transform:uppercase;letter-spacing:.5px;color:#555}} .comp .v,.kpi .v{{font-size:22px;font-weight:700}}
 table{{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:12.5px}}
 th,td{{border:1px solid #e5e7eb;padding:6px 8px;text-align:left;vertical-align:top}}
 th{{background:#f3f4f6}} ul{{padding-left:20px}} li{{margin-bottom:6px}}
 .tag{{font-size:10.5px;padding:1px 7px;border-radius:10px;border:1px solid #ccc;text-transform:uppercase}}
 .tag.high{{color:#c62828;border-color:#c62828}} .tag.medium{{color:#b7791f;border-color:#b7791f}}
 .tag.low,.tag.ok{{color:#1a7f37;border-color:#1a7f37}}
 .meta td:first-child{{width:200px;color:#555}}
 @media print{{h2{{page-break-after:avoid}} table{{page-break-inside:auto}} tr{{page-break-inside:avoid}}}}
</style></head><body>
<h1>🛡️ ModelGuard AI — Monitoring Report</h1>
<p class="muted">Run <b>{_e(r['run_id'])}</b> · generated {_e(r['created_at'])} · ModelGuard v{_e(r.get('version'))}</p>

<div class="hero"><div><div class="score">{h['score']:.0f}</div><div class="muted">/ 100 health score</div></div>
<div><div class="status">{_e(h['status'])}</div>
<div class="muted">{s['total_alerts']} alerts — {s['critical_alerts']} critical, {s['warning_alerts']} warning, {s['info_alerts']} info</div>
<div class="muted">Drift in {s['n_drift_alerts']}/{s['n_batches']} batches · bias in {s['n_bias_alerts']}/{s['n_batches']} · latest accuracy {_f(s['last_accuracy'])}</div></div></div>
<div class="grid">{comps}</div>

<h2>1. Recommendations</h2><ul>{recs}</ul>

<h2>2. Setup</h2>
{table(["Item", "Value"], [
    ["Training (reference) data", f"{_e(m['train_name'])} — {m['train_rows']:,} rows"],
    ["Production data", f"{_e(m['prod_name'])} — {m['prod_rows']:,} rows in {m['n_batches']} batches"],
    ["Target column", _e(m['target_col'])],
    ["Sensitive attribute", _e(m['sensitive_feat'] or "not selected")],
    ["Model", f"{_e(model['algorithm'])} ({_e(model['source'])}, {model['n_features']} features)"],
    ["Baseline (validation)", f"accuracy {_f(bm.get('accuracy'))}, F1 {_f(bm.get('f1_score'))}, ROC-AUC {_f(bm.get('roc_auc'))}"],
], "meta")}
{"".join(f"<p class='muted'>ℹ️ {_e(n)}</p>" for n in m.get('notices', []))}

<h2>3. Data quality</h2>
<p>Quality score: <b>{dq['quality_score'] * 100:.0f}/100</b> · missing cells {dq['total_missing_pct']:.2f}% · duplicate rows {dq['duplicate_rows']}</p>
<ul>{dq_issues}</ul>

<h2>4. Data drift</h2>{drift_chart}
{table(["Batch", "Avg drift score", "Features drifted", "Max PSI", "Severity", "Dataset drift", "Drifted features"], drift_rows)}
<h3>Per-feature results (latest batch)</h3>
{table(["Feature", "Type", "Test", "Score", "p-value", "PSI", "Severity", "Drift", "Change"], feat_rows)}

<h2>5. Model performance</h2>
{perf_chart if r['perf'] else "<p class='muted'>Production data has no labels, so performance could not be measured. Prediction drift was used instead.</p>"}
{table(["Batch", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Rows", "Alert"], perf_rows) if perf_rows else ""}
<p class="muted">Trend: <b>{_e(r['degradation'].get('trend'))}</b> · baseline accuracy {_f(r['degradation'].get('baseline_accuracy'))} ({_e(r['degradation'].get('baseline_source'))})</p>

<h2>6. Fairness / bias</h2>
{bias_chart if r['bias'] else "<p class='muted'>No sensitive attribute was selected.</p>"}
{table(["Batch", "DPD", "Disparate impact", "Equalized odds", "p-value", "Favoured", "Disfavoured", "Bias"], bias_rows) if bias_rows else ""}
{("<h3>Groups (latest batch)</h3>" + table(["Group", "Rows", "Positive rate", "TPR", "FPR", "Accuracy", "Used in metrics"], group_rows)) if group_rows else ""}

<h2>7. Alerts</h2>
{table(["Level", "Type", "Batch", "Details"], alert_rows) if alert_rows else "<p class='ok'>No alerts — everything is within thresholds.</p>"}

<h2>8. Method &amp; thresholds</h2>
<ul>
 <li><b>Numeric drift</b> – Kolmogorov–Smirnov test (p &lt; {th.get('drift', {}).get('ks_test_pvalue_threshold')}); <b>categorical drift</b> – Chi-square test (p &lt; {th.get('drift', {}).get('chi2_pvalue_threshold')}).</li>
 <li><b>PSI</b> (Population Stability Index) measures size of shift: &lt; 0.10 small, 0.10–0.25 moderate, ≥ 0.25 large.</li>
 <li><b>Dataset drift</b> when ≥ {_pct(th.get('drift', {}).get('drift_share_threshold'))} of features drift.</li>
 <li><b>Performance</b> minimums: accuracy {th.get('performance', {}).get('min_accuracy')}, F1 {th.get('performance', {}).get('min_f1_score')}, precision {th.get('performance', {}).get('min_precision')}, recall {th.get('performance', {}).get('min_recall')}; max drop from baseline {th.get('performance', {}).get('max_drop_from_baseline')}.</li>
 <li><b>Fairness</b>: DPD &gt; {th.get('bias', {}).get('demographic_parity_threshold')}, disparate impact &lt; {th.get('bias', {}).get('disparate_impact_threshold')}, equalized-odds gap &gt; {th.get('bias', {}).get('equalized_odds_threshold')}; only when statistically significant (p &lt; {th.get('bias', {}).get('significance_level')}) and for groups with ≥ {th.get('bias', {}).get('min_group_size')} rows.</li>
</ul>
<p class="muted" style="margin-top:30px">Generated by ModelGuard AI — ML Model Monitoring &amp; Observability Platform.</p>
</body></html>"""
