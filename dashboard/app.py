"""
ModelGuard AI — Streamlit Dashboard (alternative UI)
=====================================================
    streamlit run dashboard/app.py        → http://localhost:8501

Uses exactly the same monitoring engine as the web app and the CLI
(monitoring/pipeline.py), so results are identical everywhere.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
import plotly.express as px                             # noqa: E402
import plotly.graph_objects as go                       # noqa: E402
import streamlit as st                                  # noqa: E402

from monitoring.pipeline import MonitoringPipeline, PipelineError  # noqa: E402
from utils.helpers import load_config, read_csv_safe    # noqa: E402
from utils.history import RunHistory                    # noqa: E402
from utils.model_io import load_model_bundle            # noqa: E402
from utils.report import generate_html_report           # noqa: E402

st.set_page_config(page_title="ModelGuard AI", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

SAMPLE_DIR = os.path.join(ROOT, "sample_data")


@st.cache_resource(show_spinner="Preparing sample data…")
def _ensure_samples():
    import generate_data_and_model
    generate_data_and_model.ensure_ready(verbose=False)
    return True


_ensure_samples()
config = load_config()
C = {"blue": "#58a6ff", "green": "#3fb950", "red": "#f85149", "amber": "#e3b341",
     "purple": "#bc8cff", "orange": "#fb8f44", "teal": "#39c5cf"}
PALETTE = [C["blue"], C["green"], C["purple"], C["amber"], C["orange"], C["teal"], C["red"]]
LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
              font=dict(family="JetBrains Mono, monospace", color="#8b949e", size=11),
              margin=dict(l=40, r=20, t=46, b=40),
              legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
              title_font_color="#e6edf3")
AXES = dict(gridcolor="#21262d", linecolor="#30363d")

SCENARIOS = {
    "📉 Data + concept drift": ("loan_training_data.csv", "loan_production_drifted.csv", "loan_model.pkl", "approved", "gender", None),
    "✅ Healthy model": ("loan_training_data.csv", "loan_production_stable.csv", "loan_model.pkl", "approved", "gender", None),
    "⚖️ Fairness problem": ("loan_training_data.csv", "loan_production_biased.csv", "loan_model.pkl", "approved", "gender", None),
    "🧹 Bad data quality": ("loan_training_data.csv", "loan_production_dirty.csv", "loan_model.pkl", "approved", "gender", None),
    "🏷️ No labels yet": ("loan_training_data.csv", "loan_production_unlabeled.csv", "loan_model.pkl", "approved", "gender", None),
    "🗓️ Monthly batches": ("loan_training_data.csv", "loan_production_monthly.csv", "loan_model.pkl", "approved", "gender", "month"),
    "📞 Churn (auto-trained model)": ("churn_training_data.csv", "churn_production.csv", None, "churn", "senior_citizen", None),
}

st.markdown("""
<style>
  #MainMenu, footer {visibility:hidden}
  .block-container{padding-top:1.4rem!important}
  [data-testid="stMetric"]{background:rgba(128,128,128,.08);border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:.8rem 1rem}
  .mg-card{background:rgba(128,128,128,.08);border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:1rem 1.2rem;margin-bottom:.8rem}
  .mg-alert{background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.25);border-radius:8px;padding:.7rem 1rem;margin-bottom:.5rem;font-size:.9rem}
  .mg-alert.CRITICAL{border-left:4px solid #f85149}.mg-alert.WARNING{border-left:4px solid #e3b341}.mg-alert.INFO{border-left:4px solid #58a6ff}
  .muted{color:#8b949e;font-size:.85rem}
</style>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _read_csv(data: bytes) -> pd.DataFrame:
    return read_csv_safe(data)


def style(fig, height=330, y_range=None):
    fig.update_layout(**LAYOUT, height=height, title_text="")
    fig.update_xaxes(**AXES)
    fig.update_yaxes(**AXES)
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def table(df):
    st.dataframe(df, width="stretch", hide_index=True)


def health_color(v):
    return C["green"] if v >= 80 else (C["amber"] if v >= 60 else C["red"])


# ─────────────────────────────────────────────────────────────
#  SIDEBAR — inputs
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🛡️ ModelGuard AI")
    st.caption(f"ML Monitoring Platform v{config['dashboard'].get('version', '2.0')}")
    mode = st.radio("Data source", ["Demo scenario", "Upload my own files"], horizontal=False)

    train_df = prod_df = bundle = None
    train_name = prod_name = ""
    default_target = default_sens = default_batch_col = None

    if mode == "Demo scenario":
        scen = st.selectbox("Scenario", list(SCENARIOS))
        tr, pr, mo, default_target, default_sens, default_batch_col = SCENARIOS[scen]
        train_df = _read_csv(open(os.path.join(SAMPLE_DIR, tr), "rb").read())
        prod_df = _read_csv(open(os.path.join(SAMPLE_DIR, pr), "rb").read())
        train_name, prod_name = tr, pr
        if mo:
            bundle = load_model_bundle(os.path.join(SAMPLE_DIR, mo), "sample")
        st.caption(f"`{tr}` → `{pr}`" + (f" · `{mo}`" if mo else " · auto-trained model"))
    else:
        f_train = st.file_uploader("1 · Training data (.csv)", type=["csv"])
        f_prod = st.file_uploader("2 · Production data (.csv)", type=["csv"])
        f_model = st.file_uploader("3 · Model (.pkl) — optional", type=["pkl", "pickle"])
        try:
            if f_train:
                train_df, train_name = _read_csv(f_train.getvalue()), f_train.name
            if f_prod:
                prod_df, prod_name = _read_csv(f_prod.getvalue()), f_prod.name
            if f_model:
                bundle = load_model_bundle(f_model.getvalue(), "uploaded")
                st.success(f"Model: {bundle.model_name}")
                for w in bundle.warnings:
                    st.warning(w)
        except Exception as e:
            st.error(str(e))
        if not f_model:
            st.caption("No model? ModelGuard will auto-train a baseline model.")

    if train_df is not None:
        st.markdown("### ⚙️ Settings")
        sug = MonitoringPipeline.suggest_columns(train_df)
        cols = list(train_df.columns)
        t_def = default_target or (bundle.target_col if bundle and bundle.target_col in cols else sug["target"])
        target = st.selectbox("Target column", cols, index=cols.index(t_def) if t_def in cols else len(cols) - 1)
        s_opts = ["— none —"] + [c for c in cols if c != target]
        s_def = default_sens or sug["sensitive"]
        sensitive = st.selectbox("Sensitive attribute (fairness)", s_opts,
                                 index=s_opts.index(s_def) if s_def in s_opts else 0)
        b_opts = ["Equal-size batches"]
        if prod_df is not None:
            b_opts += [c for c in prod_df.columns if not pd.api.types.is_numeric_dtype(prod_df[c])
                       and 2 <= prod_df[c].nunique() <= 24 and c not in (target, sensitive)]
        batch_col = st.selectbox("Split batches by", b_opts,
                                 index=b_opts.index(default_batch_col) if default_batch_col in b_opts else 0)
        n_batches = st.slider("Number of batches", 1, 12, 5, disabled=batch_col != "Equal-size batches")

        with st.expander("🔧 Active thresholds"):
            m = config["monitoring"]
            st.code(f"KS / Chi² p-value : {m['drift']['ks_test_pvalue_threshold']}\n"
                    f"Dataset drift     : ≥ {m['drift']['drift_share_threshold']:.0%} features\n"
                    f"Min accuracy / F1 : {m['performance']['min_accuracy']} / {m['performance']['min_f1_score']}\n"
                    f"DPD / 80% rule    : {m['bias']['demographic_parity_threshold']} / "
                    f"{m['bias']['disparate_impact_threshold']}", language="yaml")

        ready = prod_df is not None
        if st.button("🚀 Run Analysis", type="primary", disabled=not ready, width="stretch"):
            bar = st.progress(0, text="Starting…")
            try:
                res = MonitoringPipeline(config).run(
                    train_df, prod_df, bundle, target_col=target,
                    sensitive_feat=None if sensitive == "— none —" else sensitive,
                    n_batches=n_batches,
                    batch_col=None if batch_col == "Equal-size batches" else batch_col,
                    train_name=train_name, prod_name=prod_name,
                    progress=lambda p, msg: bar.progress(min(p, 100), text=msg))
                st.session_state["result"] = res
                st.session_state["result_dict"] = res.to_dict()
                RunHistory(config=config).save(st.session_state["result_dict"])
                bar.empty()
            except (PipelineError, ValueError) as e:
                bar.empty()
                st.error(str(e))
        if not ready:
            st.info("Upload the production CSV to continue.")
    else:
        st.info("Upload a training CSV (or choose a demo scenario) to begin.")


# ─────────────────────────────────────────────────────────────
#  MAIN AREA
# ─────────────────────────────────────────────────────────────

st.markdown("# 🛡️ ModelGuard AI")
st.caption("ML Model Monitoring & Observability Platform — drift · performance · fairness · data quality")

R = st.session_state.get("result")
if R is None:
    cols = st.columns(4)
    for c, (icon, title, desc) in zip(cols, [
            ("📡", "Drift detection", "KS & Chi-square tests with PSI magnitude"),
            ("📈", "Performance", "Accuracy, F1, ROC-AUC vs baseline and trend"),
            ("⚖️", "Fairness", "Demographic parity, 80% rule, equalized odds"),
            ("🧹", "Data quality", "Missing values, new categories, bad ranges")]):
        c.markdown(f"<div class='mg-card' style='text-align:center;min-height:130px'><div style='font-size:2rem'>"
                   f"{icon}</div><b>{title}</b><div class='muted'>{desc}</div></div>", unsafe_allow_html=True)
    st.info("👈 Pick a demo scenario (or upload files) in the sidebar, then press **Run Analysis**.")
    st.stop()

D = st.session_state["result_dict"]
S, M, H = D["summary"], D["meta"], D["health"]
labels = [str(x).replace("Batch ", "B") for x in M["batch_labels"]]
TH = D["thresholds"]

# ── KPI strip ────────────────────────────────────────────────
k = st.columns(6)
k[0].metric("Health score", f"{H['score']:.0f}/100", H["status"],
            delta_color="normal" if H["score"] >= 80 else "inverse")
k[1].metric("Batches", S["n_batches"])
k[2].metric("Drift", f"{S['n_drift_alerts']}/{S['n_batches']}", "batches drifted" if S["n_drift_alerts"] else "stable",
            delta_color="inverse" if S["n_drift_alerts"] else "off")
k[3].metric("Latest accuracy", f"{S['last_accuracy']:.3f}" if S["last_accuracy"] is not None else "n/a",
            f"F1 {S['last_f1']:.3f}" if S["last_f1"] is not None else "no labels", delta_color="off")
k[4].metric("Bias", f"{S['n_bias_alerts']}/{S['n_batches']}" if D["bias"] else "n/a",
            "batches biased" if S["n_bias_alerts"] else "fair", delta_color="inverse" if S["n_bias_alerts"] else "off")
k[5].metric("Alerts", S["total_alerts"], f"{S['critical_alerts']} critical",
            delta_color="inverse" if S["critical_alerts"] else "off")

for n in M["notices"]:
    st.info(n)

c1, c2, c3 = st.columns([1, 1, 1])
c1.download_button("⬇️ HTML report", generate_html_report(D), f"ModelGuard_Report_{D['run_id']}.html",
                   "text/html", width="stretch")
c2.download_button("⬇️ Alerts CSV", pd.DataFrame(D["alerts"]).to_csv(index=False),
                   f"alerts_{D['run_id']}.csv", "text/csv", width="stretch")
c3.download_button("⬇️ Predictions CSV", R.scored_df.to_csv(index=False),
                   f"scored_{D['run_id']}.csv", "text/csv", width="stretch")

tabs = st.tabs(["🏠 Overview", "📡 Drift", "📊 Performance", "⚖️ Fairness", "🧹 Data Quality",
                "🚨 Alerts", "🗃️ Data", "🕘 History"])

# ═══ Overview ═══
with tabs[0]:
    a, b = st.columns([1, 1.4])
    with a:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=H["score"],
                                     number={"suffix": "/100", "font": {"color": health_color(H["score"])}},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": health_color(H["score"])},
                                            "steps": [{"range": [0, 60], "color": "#2d1517"},
                                                      {"range": [60, 80], "color": "#2d2615"},
                                                      {"range": [80, 100], "color": "#132a1a"}]}))
        show(style(fig, 260).update_layout(title=f"Model health — {H['status']}"))
        comp = pd.DataFrame([{"Component": k.replace("_", " ").title(), "Score": v}
                             for k, v in H["components"].items() if v is not None])
        show(style(px.bar(comp, x="Score", y="Component", orientation="h", range_x=[0, 100],
                          color="Score", color_continuous_scale=["#f85149", "#e3b341", "#3fb950"],
                          range_color=[0, 100]), 220).update_layout(coloraxis_showscale=False))
    with b:
        st.markdown("#### What should I do?")
        icon = {"high": "🔴", "medium": "🟡", "low": "🔵", "ok": "🟢"}
        for r in D["recommendations"]:
            st.markdown(f"<div class='mg-card'>{icon.get(r['priority'], '•')} <b>{r['title']}</b>"
                        f"<div class='muted'>{r['detail']}</div></div>", unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    fig = go.Figure(go.Bar(x=labels, y=[d["pct_drifted"] for d in D["drift"]],
                           marker_color=[C["red"] if d["severity"] == "high" else C["amber"] if d["drift_detected"]
                                         else C["green"] for d in D["drift"]]))
    fig.add_hline(y=TH["drift"]["drift_share_threshold"] * 100, line_dash="dash", line_color=C["amber"])
    g1.plotly_chart(style(fig, 300, [0, 100]).update_layout(title="% features drifted per batch"), width="stretch")
    if D["perf"]:
        fig = go.Figure([go.Scatter(x=[labels[p["batch_id"] - 1] for p in D["perf"]], y=[p[m] for p in D["perf"]],
                                    name=n, mode="lines+markers", line=dict(color=c))
                         for m, n, c in [("accuracy", "Accuracy", C["blue"]), ("f1_score", "F1", C["green"])]])
        fig.add_hline(y=TH["performance"]["min_f1_score"], line_dash="dot", line_color=C["red"])
        g2.plotly_chart(style(fig, 300, [0, 1.02]).update_layout(title="Model quality per batch"), width="stretch")
    else:
        g2.info("No labels in production data — performance cannot be measured yet.")

# ═══ Drift ═══
with tabs[1]:
    st.markdown("Numeric columns → **KS test**, categorical → **Chi-square**. **PSI** = size of the shift "
                "(< 0.1 small · 0.1–0.25 moderate · > 0.25 large).")
    mat = pd.DataFrame({labels[i]: {f["name"]: f["psi"] for f in d["features"]} for i, d in enumerate(D["drift"])})
    show(style(px.imshow(mat, text_auto=".2f", color_continuous_scale="YlOrRd", zmin=0, zmax=0.4,
                         aspect="auto", labels=dict(color="PSI")), 360).update_layout(title="PSI heat-map (feature × batch)"))
    pd_rows = [d["prediction_drift"] for d in D["drift"] if d["prediction_drift"]]
    if pd_rows:
        fig = go.Figure(go.Scatter(x=labels, y=[p["current_positive_rate"] for p in pd_rows], mode="lines+markers",
                                   marker=dict(color=[C["red"] if p["drift"] else C["green"] for p in pd_rows], size=10),
                                   line=dict(color=C["purple"])))
        fig.add_hline(y=pd_rows[0]["reference_positive_rate"], line_dash="dash", annotation_text="training")
        show(style(fig, 280, [0, 1]).update_layout(title="Prediction drift — share of positive predictions"))
    feat = st.selectbox("Compare distribution", list(D["distributions"]))
    dist = D["distributions"][feat]
    if dist["type"] == "numerical":
        fig = go.Figure([go.Histogram(x=dist["train"], name="Training", histnorm="probability",
                                      marker_color=C["blue"], opacity=.6, nbinsx=30),
                         go.Histogram(x=dist["prod"], name="Production", histnorm="probability",
                                      marker_color=C["red"], opacity=.6, nbinsx=30)]).update_layout(barmode="overlay")
    else:
        fig = go.Figure([go.Bar(x=dist["categories"], y=dist["train"], name="Training", marker_color=C["blue"]),
                         go.Bar(x=dist["categories"], y=dist["prod"], name="Production", marker_color=C["red"])])
    show(style(fig, 320).update_layout(title=f"{feat}: training vs production"))
    bsel = st.selectbox("Per-feature results for", labels, index=len(labels) - 1, key="drift_b")
    d = D["drift"][labels.index(bsel)]
    table(pd.DataFrame([{"Feature": f["name"], "Type": f["type"], "Test": f["test"], "Score": f["score"],
                         "p-value": f["p"], "PSI": f["psi"], "Size": f["severity"],
                         "Drift": "⚠️ yes" if f["drift"] else "✅ no",
                         "Change": (f"{f['ref_mean']:.2f} → {f['cur_mean']:.2f}" if f["ref_mean"] is not None
                                    else f["top_shift"])} for f in d["features"]]).sort_values("PSI", ascending=False))

# ═══ Performance ═══
with tabs[2]:
    if not D["perf"]:
        st.info("🏷️ Production data has no target column — accuracy can't be measured. "
                "Use prediction drift (Drift tab) as the early warning.")
    else:
        last = D["perf"][-1]
        bm = D["model"].get("baseline_metrics") or {}
        m = st.columns(5)
        for c, (n, key) in zip(m, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                   ("F1", "f1_score"), ("ROC-AUC", "roc_auc")]):
            v, base = last[key], bm.get(key)
            c.metric(n, "—" if v is None else f"{v:.3f}",
                     None if (v is None or base is None) else f"{v - base:+.3f} vs baseline")
        x = [labels[p["batch_id"] - 1] for p in D["perf"]]
        fig = go.Figure([go.Scatter(x=x, y=[p[k] for p in D["perf"]], name=n, mode="lines+markers", line=dict(color=c))
                         for k, n, c in [("accuracy", "Accuracy", C["blue"]), ("precision", "Precision", C["purple"]),
                                         ("recall", "Recall", C["orange"]), ("f1_score", "F1", C["green"]),
                                         ("roc_auc", "ROC-AUC", C["teal"])]])
        fig.add_hline(y=TH["performance"]["min_f1_score"], line_dash="dot", line_color=C["red"])
        show(style(fig, 360, [0, 1.02]).update_layout(title="Metrics per batch"))
        a, b = st.columns(2)
        with a:
            bsel = st.selectbox("Confusion matrix for", x, index=len(x) - 1)
            cm = np.array(D["perf"][x.index(bsel)]["confusion_matrix"])
            cls = D["model"].get("target_classes") or [str(i) for i in range(len(cm))]
            show(style(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                 x=[f"pred {c}" for c in cls], y=[f"actual {c}" for c in cls]), 300)
                 .update_layout(coloraxis_showscale=False, title=f"Confusion matrix — {bsel}"))
        with b:
            g = D["degradation"]
            st.markdown(f"#### Trend: **{str(g.get('trend', '')).upper()}**")
            table(pd.DataFrame([{"Measure": k.replace("_", " "), "Value": v} for k, v in g.items()]).astype(str))
        table(pd.DataFrame(D["perf"])[["batch_id", "sample_count", "accuracy", "precision", "recall",
                                       "f1_score", "roc_auc", "accuracy_drop"]])

# ═══ Fairness ═══
with tabs[3]:
    if not D["bias"]:
        st.info("No sensitive attribute selected.")
    else:
        st.markdown(f"Sensitive attribute: **{M['sensitive_feat']}**")
        lb = next((b for b in reversed(D["bias"]) if not b["insufficient_data"]), D["bias"][-1])
        m = st.columns(4)
        m[0].metric("Batches with bias", f"{S['n_bias_alerts']}/{len(D['bias'])}")
        m[1].metric("Approval-rate gap (DPD)", f"{lb['dpd']:.1%}", f"limit {TH['bias']['demographic_parity_threshold']:.0%}",
                    delta_color="off")
        m[2].metric("Disparate impact", f"{lb['dir']:.2f}", "80% rule: ≥ 0.80", delta_color="off")
        m[3].metric("Equalized odds gap", "n/a" if lb["eod"] is None else f"{lb['eod']:.1%}")
        rows = [{"Batch": labels[b["batch_id"] - 1], "Group": g["name"], "Positive rate": g["pos_rate"]}
                for b in D["bias"] for g in b["groups"]]
        a, b = st.columns(2)
        a.plotly_chart(style(px.bar(pd.DataFrame(rows), x="Batch", y="Positive rate", color="Group", barmode="group",
                                    color_discrete_sequence=PALETTE), 340, [0, 1])
                       .update_layout(title="Positive-prediction rate by group"), width="stretch")
        fig = go.Figure([go.Scatter(x=labels, y=[None if x["insufficient_data"] else x[k] for x in D["bias"]],
                                    name=n, mode="lines+markers", line=dict(color=c))
                         for k, n, c in [("dpd", "DPD", C["purple"]), ("dir", "Disparate impact", C["blue"]),
                                         ("eod", "Equalized odds", C["orange"])]])
        fig.add_hline(y=TH["bias"]["demographic_parity_threshold"], line_dash="dash", line_color=C["red"])
        fig.add_hline(y=TH["bias"]["disparate_impact_threshold"], line_dash="dash", line_color=C["blue"])
        b.plotly_chart(style(fig, 340, [0, 1.05]).update_layout(title="Fairness metrics per batch"), width="stretch")
        bsel = st.selectbox("Group breakdown for", labels, index=len(labels) - 1, key="bias_b")
        br = D["bias"][labels.index(bsel)]
        table(pd.DataFrame([{"Group": g["name"], "Rows": g["n"], "Predicted positive": g["pos_rate"],
                             "Actually positive": g["actual_pos_rate"], "TPR": g["tpr"], "FPR": g["fpr"],
                             "Accuracy": g["accuracy"], "Used": "yes" if g["included"] else "too small"}
                            for g in br["groups"]]))
        for r in br["reasons"] or [f"No statistically significant gap (p = {br['p_value']})."]:
            (st.warning if br["bias"] else st.info)(r)

# ═══ Data quality ═══
with tabs[4]:
    q = D["data_quality"]
    m = st.columns(4)
    m[0].metric("Quality score", f"{q['quality_score'] * 100:.0f}/100")
    m[1].metric("Missing cells", f"{q['total_missing_pct']:.2f}%")
    m[2].metric("Duplicate rows", q["duplicate_rows"])
    m[3].metric("Missing columns", len(q["missing_columns"]))
    for i in q["issues"] or []:
        st.warning(i)
    if not q["issues"]:
        st.success("No data quality problems found.")
    table(pd.DataFrame(q["column_results"]).astype({"unseen_categories": str}))

# ═══ Alerts ═══
with tabs[5]:
    lv = st.multiselect("Level", ["CRITICAL", "WARNING", "INFO"], default=["CRITICAL", "WARNING", "INFO"])
    shown = [a for a in D["alerts"] if a["level"] in lv]
    st.caption(f"Showing {len(shown)} of {len(D['alerts'])} alerts")
    emoji = {"CRITICAL": "🔴", "WARNING": "🟡", "INFO": "🔵"}
    for a in shown:
        where = labels[a["batch"] - 1] if a["batch"] else "dataset"
        st.markdown(f"<div class='mg-alert {a['level']}'>{emoji[a['level']]} <b>{a['title']}</b> "
                    f"<span class='muted'>· {a['type']} · {where}</span><br>{a['message']}"
                    + (f"<br><span class='muted'>→ {a['recommendation']}</span>" if a["recommendation"] else "")
                    + "</div>", unsafe_allow_html=True)

# ═══ Data ═══
with tabs[6]:
    a, b = st.columns(2)
    a.markdown(f"**Training** — {R.train_df.shape[0]:,} × {R.train_df.shape[1]}")
    a.dataframe(R.train_df.head(15), width="stretch")
    b.markdown(f"**Production** — {R.prod_df.shape[0]:,} × {R.prod_df.shape[1]}")
    b.dataframe(R.prod_df.head(15), width="stretch")
    num = R.train_df.select_dtypes("number")
    if num.shape[1] > 1:
        show(style(px.imshow(num.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, aspect="auto"), 420).update_layout(title="Correlation (training)"))

# ═══ History ═══
with tabs[7]:
    runs = RunHistory(config=config).list(50)
    if runs:
        h = pd.DataFrame(runs)
        show(style(px.line(h.iloc[::-1], x="created_at", y="health_score", markers=True,
                           hover_data=["prod_name"]), 280, [0, 100]).update_layout(title="Health score over time"))
        table(h[["created_at", "prod_name", "model_name", "health_score", "health_status",
                 "total_alerts", "critical", "drift_batches", "bias_batches", "last_accuracy"]])
    else:
        st.info("No runs saved yet.")
