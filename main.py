"""
ModelGuard AI - Command-Line Interface
=======================================
Runs the full monitoring pipeline and prints a readable report.

Examples
  python main.py                                    # demo: drifted loan data
  python main.py --scenario stable                  # any built-in scenario
  python main.py --train data/training_data.csv --batch data/production_batch.csv \\
                 --model models/baseline_model.pkl --target approved --sensitive gender
  python main.py --train my_train.csv --batch my_prod.csv --target churn   # auto-trains a model
  python main.py --report report.html --json result.json
"""

import argparse
import json
import os
import sys
import textwrap
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from monitoring.pipeline import MonitoringPipeline, PipelineError  # noqa: E402
from utils.helpers import read_csv_safe                             # noqa: E402
from utils.history import RunHistory                                # noqa: E402
from utils.model_io import load_model_bundle                        # noqa: E402
from utils.report import generate_html_report                       # noqa: E402

SCENARIOS = {
    "drifted":   ("loan_training_data.csv", "loan_production_drifted.csv", "loan_model.pkl", "approved", "gender", None),
    "stable":    ("loan_training_data.csv", "loan_production_stable.csv", "loan_model.pkl", "approved", "gender", None),
    "biased":    ("loan_training_data.csv", "loan_production_biased.csv", "loan_model.pkl", "approved", "gender", None),
    "dirty":     ("loan_training_data.csv", "loan_production_dirty.csv", "loan_model.pkl", "approved", "gender", None),
    "unlabeled": ("loan_training_data.csv", "loan_production_unlabeled.csv", "loan_model.pkl", "approved", "gender", None),
    "monthly":   ("loan_training_data.csv", "loan_production_monthly.csv", "loan_model.pkl", "approved", "gender", "month"),
    "churn":     ("churn_training_data.csv", "churn_production.csv", None, "churn", "senior_citizen", None),
}

W = 70
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def col(txt, code):
    return f"\033[{code}m{txt}\033[0m" if USE_COLOR else txt


RED, YEL, GRN, BLU, DIM, BOLD = "31", "33", "32", "36", "2", "1"


def banner(text):
    print("\n" + "═" * W + f"\n  {col(text, BOLD)}\n" + "═" * W)


def section(title):
    print(f"\n{col('─' * W, DIM)}\n  {col(title, BOLD)}\n{col('─' * W, DIM)}")


def status(flag, bad="ALERT", good="OK"):
    return col(f"⚠ {bad}", RED) if flag else col(f"✓ {good}", GRN)


def wrap(text, indent=5):
    return textwrap.fill(text, width=W, initial_indent=" " * indent, subsequent_indent=" " * indent)


def print_result(r):
    s, m, h = r.summary, r.meta, r.health
    labels = m["batch_labels"]

    section("📂  SETUP")
    print(f"  Training data   : {m['train_name']}  ({m['train_rows']:,} rows)")
    print(f"  Production data : {m['prod_name']}  ({m['prod_rows']:,} rows → {m['n_batches']} batches)")
    print(f"  Model           : {r.model_info['algorithm']}  [{r.model_info['source']}]")
    print(f"  Target / group  : {m['target_col']} / {m['sensitive_feat'] or '—'}")
    for n in m["notices"]:
        print(col(wrap("ℹ " + n, 2), BLU))

    section("🧹  DATA QUALITY")
    dq = r.data_quality
    print(f"  Quality score   : {dq.quality_score * 100:.0f}/100")
    for issue in dq.issues or ["No data quality issues."]:
        print(wrap(("⚠ " if dq.issues else "✓ ") + issue, 2))

    section("📡  DATA DRIFT   (KS test · Chi-square · PSI)")
    print(f"  {'Batch':<10}{'Drift score':>12}{'Features drifted':>19}{'Max PSI':>10}   Status")
    for i, d in enumerate(r.drift_reports):
        sev = {"high": RED, "moderate": YEL, "low": DIM, "none": GRN}[d.severity]
        st = col(f"DRIFT ({d.severity})", sev) if d.drift_detected else col(f"stable ({d.severity})", sev)
        print(f"  {labels[i]:<10}{d.overall_drift_score:>12.4f}"
              f"{f'{len(d.drifted_features)}/{d.total_features_tested} ({d.pct_features_drifted:.0f}%)':>19}"
              f"{d.max_psi:>10.3f}   {st}")
    last = r.drift_reports[-1]
    print(f"\n  Latest batch – per feature:")
    for fr in sorted(last.feature_results, key=lambda x: -x.psi):
        change = (f"mean {fr.reference_mean:,.2f} → {fr.current_mean:,.2f}"
                  if fr.reference_mean is not None else fr.top_shift)
        print(f"    {'●' if fr.drift_detected else '○'} {fr.feature_name:<20}{fr.test_name:<11}"
              f"p={fr.p_value:<9.4f} PSI={fr.psi:<7.3f} {change}")

    section("📊  PERFORMANCE")
    if not r.perf_metrics:
        print("  No labels in production data – performance not measured.")
        print("  Prediction drift (share of positive predictions):")
        for i, d in enumerate(r.drift_reports):
            p = d.prediction_drift or {}
            if p:
                print(f"    {labels[i]:<10}{p['reference_positive_rate']:.0%} → {p['current_positive_rate']:.0%}  "
                      f"{status(p['drift'], 'SHIFTED', 'stable')}")
    else:
        print(f"  {'Batch':<10}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'AUC':>8}   Status")
        for pm in r.perf_metrics:
            auc = f"{pm.roc_auc:.3f}" if pm.roc_auc is not None else "—"
            print(f"  {labels[pm.batch_id - 1]:<10}{pm.accuracy:>8.3f}{pm.precision:>8.3f}"
                  f"{pm.recall:>8.3f}{pm.f1_score:>8.3f}{auc:>8}   {status(pm.any_alert)}")
        dg = r.degradation
        print(f"\n  Trend: {dg.get('trend')}  ·  baseline accuracy {dg.get('baseline_accuracy')} "
              f"({dg.get('baseline_source')})")

    section("⚖️   FAIRNESS")
    if not r.bias_reports:
        print("  No sensitive attribute selected.")
    else:
        print(f"  Attribute: '{m['sensitive_feat']}'")
        print(f"  {'Batch':<10}{'DPD':>8}{'DIR':>8}{'EOD':>8}{'p-value':>10}   Status")
        for b in r.bias_reports:
            eod = f"{b.equalized_odds_difference:.3f}" if b.equalized_odds_difference is not None else "—"
            pv = f"{b.p_value:.4f}" if b.p_value is not None else "—"
            st = col("too few rows", DIM) if b.insufficient_data else status(b.bias_detected, "BIAS", "fair")
            print(f"  {labels[b.batch_id - 1]:<10}{b.demographic_parity_difference:>8.3f}"
                  f"{b.demographic_parity_ratio:>8.2f}{eod:>8}{pv:>10}   {st}")
        lb = r.bias_reports[-1]
        print("\n  Latest batch groups:")
        for g in lb.group_metrics:
            print(f"    {g.group_value:<20} n={g.sample_count:<5} positive rate={g.positive_prediction_rate:6.1%}"
                  f"{'' if g.included else '   (too small – excluded)'}")

    section("🚨  ALERTS")
    c = r.alert_manager.get_alert_counts()
    print(f"  {len(r.alert_manager.alerts)} alerts  ·  {col(str(c['CRITICAL']) + ' critical', RED)}  ·  "
          f"{col(str(c['WARNING']) + ' warning', YEL)}  ·  {c['INFO']} info\n")
    for a in r.alert_manager.get_all_alerts():
        color = {"CRITICAL": RED, "WARNING": YEL, "INFO": BLU}[a.level.value]
        where = labels[a.batch_id - 1] if a.batch_id else "dataset"
        print(f"  {a.emoji} {col(a.level.value, color)}  [{a.alert_type.value}]  {where}: {col(a.title, BOLD)}")
        print(wrap(a.message))
        if a.recommendation:
            print(col(wrap("→ " + a.recommendation), DIM))
        print()

    banner("MODEL HEALTH")
    hc = GRN if h["score"] >= 80 else (YEL if h["score"] >= 60 else RED)
    score_txt = f"{h['score']:.0f} / 100  ({h['status']})"
    print(f"  Health score : {col(score_txt, hc)}")
    for k, v in h["components"].items():
        bar = "█" * int((v or 0) / 5) + "░" * (20 - int((v or 0) / 5))
        print(f"    {k.replace('_', ' '):<14}{bar} {'n/a' if v is None else f'{v:.0f}'}")
    print("\n  Recommendations:")
    for rec in r.recommendations:
        print(f"   • {col(rec['title'], BOLD)} – {rec['detail']}")
    print()


def parse_args():
    p = argparse.ArgumentParser(description="ModelGuard AI — CLI monitoring pipeline",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("Examples", 1)[1])
    p.add_argument("--scenario", choices=SCENARIOS, help="run a built-in demo scenario")
    p.add_argument("--train", help="training (reference) CSV")
    p.add_argument("--batch", "--prod", dest="batch", help="production CSV")
    p.add_argument("--model", help="model .pkl (omit or 'auto' to auto-train)")
    p.add_argument("--target", help="target / label column")
    p.add_argument("--sensitive", help="sensitive attribute for fairness ('none' to skip)")
    p.add_argument("--batches", type=int, default=5, help="number of production batches (default 5)")
    p.add_argument("--batch-col", help="column to split batches by (e.g. month)")
    p.add_argument("--report", help="save an HTML report to this path")
    p.add_argument("--json", help="save the full result as JSON to this path")
    p.add_argument("--no-history", action="store_true", help="do not save the run to history")
    return p.parse_args()


def main():
    a = parse_args()
    sd = lambda n: os.path.join(ROOT, "sample_data", n) if n else None
    if a.scenario or not (a.train or a.batch):
        tr, pr, mo, tg, se, bc = SCENARIOS[a.scenario or "drifted"]
        a.train, a.batch = a.train or sd(tr), a.batch or sd(pr)
        a.model = a.model or sd(mo)
        a.target, a.sensitive = a.target or tg, a.sensitive or se
        a.batch_col = a.batch_col or bc
        import generate_data_and_model
        generate_data_and_model.ensure_ready()
    if not (a.train and a.batch):
        sys.exit("Please give both --train and --batch (or use --scenario).")

    banner("🛡️  ModelGuard AI — Monitoring Pipeline")
    try:
        train_df, prod_df = read_csv_safe(a.train), read_csv_safe(a.batch)
        bundle = None
        if a.model and a.model.lower() != "auto":
            is_sample = os.path.dirname(os.path.abspath(a.model)) == os.path.join(ROOT, "sample_data")
            bundle = load_model_bundle(a.model, "sample" if is_sample else "uploaded")
        result = MonitoringPipeline().run(
            train_df, prod_df, bundle, target_col=a.target,
            sensitive_feat=None if (a.sensitive or "").lower() == "none" else a.sensitive,
            n_batches=a.batches, batch_col=a.batch_col,
            train_name=os.path.basename(a.train), prod_name=os.path.basename(a.batch))
    except (PipelineError, ValueError, FileNotFoundError) as e:
        sys.exit(col(f"\n✗ {e}\n", RED))

    print_result(result)
    data = result.to_dict()
    if not a.no_history:
        RunHistory().save(data)
        print(col(f"  Saved to run history as {result.run_id} (open it in the web app → Run History)", DIM))
    if a.report:
        with open(a.report, "w", encoding="utf-8") as fh:
            fh.write(generate_html_report(data))
        print(f"  📄 HTML report written to {a.report}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        print(f"  🧾 JSON result written to {a.json}")
    print()
    return result


if __name__ == "__main__":
    main()
