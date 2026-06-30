"""Assemble the self-contained foundation-model screening HTML report.

Combines the June 2026 literature screening (requirements table + sources)
with the empirical zero-shot comparison produced by
foundation_model_screening.py / build_screening_figures.py.

  py chronos2/build_screening_report.py --run-id foundation_model_screening_20260609
"""

from __future__ import annotations

import argparse
import base64
import json
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_LABELS = {
    "chronos2": "Chronos-2",
    "bolt": "Chronos-Bolt base",
    "moirai": "Moirai-1.1-R base",
    "climatology": "Seasonal climatology",
}


def embed_png(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


# --------------------------------------------------------------------------
# Literature screening content (June 2026). Sources listed in SOURCES below.
# --------------------------------------------------------------------------

SCREENING_ROWS = [
    # model, quantiles, covariates, open weights, verdict_class, verdict, note
    ("Chronos-2 (Amazon, 2025)", "Yes — native 21-quantile head (0.01–0.99)",
     "Yes — past-only, known-future and categorical covariates via group attention, zero-shot",
     "Yes (Apache-2.0)", "pass", "PASS",
     "~120M params, 8,192 context; #1 pretrained model on fev-bench. <b>Selected.</b>"),
    ("Chronos-Bolt (Amazon, 2024)", "Yes — direct multi-step quantile head",
     "No — univariate; AutoGluon offers only an external covariate-regressor wrapper",
     "Yes (Apache-2.0)", "partial", "FAIL covariates",
     "9M–205M, very fast on CPU. Kept as the <b>no-covariate ablation</b> in the empirical screen."),
    ("Moirai 1.1 (Salesforce, 2024)", "Yes — mixture-distribution head (samples)",
     "Yes — any-variate attention, dynamic incl. known-future covariates",
     "Yes, but CC-BY-NC-4.0 (non-commercial)", "partial", "PASS (license caveat)",
     "14M–311M. The only open covariate-capable rival; kept as <b>comparator</b> in the empirical screen."),
    ("Moirai-2 (Salesforce, 2025)", "Yes — 9-quantile head",
     "<b>No — covariate &amp; multivariate support explicitly dropped</b> in the 2.0 redesign",
     "Yes (CC-BY-NC-4.0)", "fail", "FAIL covariates",
     "11.4M decoder-only. Field moved <i>away</i> from covariates here."),
    ("TimesFM 2.5 (Google, 2025)", "Yes — optional 30M continuous-quantile head",
     "Marginal — 'XReg' is library-level in-context linear regression, not in-model conditioning",
     "Yes (Apache-2.0)", "partial", "MARGINAL",
     "200M, 16,384 context; #2 on fev-bench. Earlier TimesFM 1.0/2.0: point-forecast-first."),
    ("TimeGPT-1 (Nixtla, 2023)", "Yes — conformal intervals/quantiles",
     "Yes — exogenous variables via API",
     "<b>No — closed API only</b>", "fail", "FAIL open weights",
     "Architecture undisclosed; irreproducible for a thesis; data egress to external API."),
    ("Toto 1.0 / 2.0 (Datadog, 2025–26)", "Yes — Student-T mixture (1.0) / 9 quantiles (2.0)",
     "No — exogenous support 'planned, not yet available' (2.0); fine-tuning only (1.0)",
     "Yes (Apache-2.0)", "fail", "FAIL covariates",
     "Toto 2.0 leads GIFT-Eval CRPS among foundation models — but univariate only."),
    ("TiRex (NXAI, 2025)", "Yes — quantile estimates",
     "No — univariate", "Yes", "fail", "FAIL covariates",
     "35M xLSTM; strongest pre-Chronos-2 model on fev-bench."),
    ("TabPFN-TS (Prior Labs, 2025)", "Yes — native quantile prediction",
     "Partial — known-future dynamic covariates only; no past-only or static covariates",
     "Repo Apache-2.0; weights under Prior Labs license", "partial", "PARTIAL",
     "~11M; forecasting as tabular regression; covariate leader before Chronos-2."),
    ("Sundial (Tsinghua, 2025)", "Yes — flow-matching sample trajectories",
     "No — univariate", "Yes (Apache-2.0)", "fail", "FAIL covariates",
     "128M; strong on CAMELS streamflow in independent evaluation."),
    ("Lag-Llama (2023)", "Yes — Student-t head (samples)",
     "No — only internal lag/date features", "Yes", "fail", "FAIL covariates",
     "~2.4M; weak on modern benchmarks."),
    ("TTM (IBM, 2024)", "<b>No — point forecasts only</b>",
     "Only via fine-tuning (violates zero-shot)", "Yes (Apache-2.0)", "fail", "FAIL quantiles",
     "1M–5M TSMixer; CPU-trivial but cannot express bounds."),
    ("YingLong (Alibaba, 2025)", "<b>No — point forecasts</b>", "No", "Yes", "fail", "FAIL quantiles",
     "6M–300M encoder-only."),
]

SOURCES = [
    ("Chronos-2 paper", "Ansari et al. (2025), 'Chronos-2: From Univariate to Universal Forecasting'",
     "https://arxiv.org/abs/2510.15821"),
    ("Chronos-2 weights", "amazon/chronos-2 (Apache-2.0), Hugging Face",
     "https://huggingface.co/amazon/chronos-2"),
    ("Chronos-2 announcement", "Amazon Science blog (incl. >90% head-to-head win rate vs Chronos-Bolt)",
     "https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting"),
    ("Chronos paper", "Ansari et al. (2024), 'Chronos: Learning the Language of Time Series', TMLR",
     "https://arxiv.org/abs/2403.07815"),
    ("Chronos-Bolt model card", "amazon/chronos-bolt-base, Hugging Face",
     "https://huggingface.co/amazon/chronos-bolt-base"),
    ("AutoGluon Chronos docs", "Covariate-regressor wrapper = external, not in-model conditioning",
     "https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-chronos.html"),
    ("Moirai paper", "Woo et al. (2024), 'Unified Training of Universal Time Series Forecasting Transformers', ICML",
     "https://arxiv.org/abs/2402.02592"),
    ("Moirai 1.1 weights", "Salesforce/moirai-1.1-R-base (CC-BY-NC-4.0), Hugging Face",
     "https://huggingface.co/Salesforce/moirai-1.1-R-base"),
    ("Moirai 2.0 paper", "Liu et al. (2025), 'Moirai 2.0: When Less Is More for Time Series Forecasting' — covariate support dropped",
     "https://arxiv.org/abs/2511.11698"),
    ("TimesFM paper", "Das et al. (2024), 'A decoder-only foundation model for time-series forecasting', ICML",
     "https://arxiv.org/abs/2310.10688"),
    ("TimesFM 2.5 weights", "google/timesfm-2.5-200m-pytorch, Hugging Face",
     "https://huggingface.co/google/timesfm-2.5-200m-pytorch"),
    ("TimeGPT-1 paper", "Garza et al. (2023), 'TimeGPT-1'",
     "https://arxiv.org/abs/2310.03589"),
    ("Toto papers", "Cohen et al. (2024/2025), arXiv:2407.07874 and arXiv:2505.14766",
     "https://arxiv.org/abs/2505.14766"),
    ("Toto 2.0 announcement", "Datadog blog — GIFT-Eval CRPS results; exogenous support 'planned'",
     "https://www.datadoghq.com/blog/ai/toto-2/"),
    ("TiRex paper", "Auer et al. (2025), 'TiRex: Zero-Shot Forecasting Across Long and Short Horizons'",
     "https://arxiv.org/abs/2505.23719"),
    ("TabPFN-TS paper", "Hoo et al. (2025), 'From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting'",
     "https://arxiv.org/abs/2501.02945"),
    ("Sundial paper", "Liu et al. (2025), 'Sundial: A Family of Highly Capable Time Series Foundation Models', ICML",
     "https://arxiv.org/abs/2502.00816"),
    ("TTM paper", "Ekambaram et al. (2024), 'Tiny Time Mixers', NeurIPS",
     "https://arxiv.org/abs/2401.03955"),
    ("Lag-Llama paper", "Rasul et al. (2023), 'Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting'",
     "https://arxiv.org/abs/2310.08278"),
    ("YingLong paper", "Wang et al. (2025), arXiv:2506.11029",
     "https://arxiv.org/abs/2506.11029"),
    ("fev-bench paper", "Shchur et al. (2025), 'fev-bench: A Realistic Benchmark for Time Series Forecasting' — 100 tasks, 46 with covariates",
     "https://arxiv.org/abs/2509.26468"),
    ("fev-bench leaderboard", "Live leaderboard (snapshot June 2026): Chronos-2 #1",
     "https://tsfm.ai/benchmarks/fev-bench"),
    ("GIFT-Eval paper", "Aksu et al. (2024), 'GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation'",
     "https://arxiv.org/abs/2410.10393"),
    ("GIFT-Eval leaderboard", "Live leaderboard (snapshot June 2026)",
     "https://tsfm.ai/benchmarks/gift-eval"),
    ("Everglades study", "Rangaraj et al. (2025), 'How Effective are Large Time Series Models in Hydrology?' — Chronos best of 17 models on water levels",
     "https://arxiv.org/abs/2505.01415"),
    ("CAMELS streamflow study", "Sun & Sun (2026), 'Zero-shot forecasting of streamflow using time series foundation models', Machine Learning: Earth",
     "https://iopscience.iop.org/article/10.1088/3049-4753/ae4982"),
]

CSS = """
:root { --ink:#1a1a2e; --muted:#5c6470; --line:#e3e6ea; --accent:#1f77b4;
        --pass:#1e7e34; --partial:#b8860b; --fail:#b02a37; --bg:#fafbfc; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, sans-serif; color: var(--ink); background: var(--bg);
       margin: 0; line-height: 1.55; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 28px 36px 80px; }
h1 { font-size: 1.7em; margin: 0.2em 0 0; }
h2 { font-size: 1.25em; border-bottom: 2px solid var(--accent); padding-bottom: 6px; margin-top: 2.2em; }
h3 { font-size: 1.05em; margin-top: 1.6em; }
.subtitle { color: var(--muted); margin: 4px 0 18px; }
.tldr { background: #eef5fb; border-left: 4px solid var(--accent); padding: 14px 18px;
        border-radius: 0 8px 8px 0; margin: 18px 0; }
.tldr b { color: var(--accent); }
table { border-collapse: collapse; width: 100%; font-size: 0.86em; margin: 14px 0; background: #fff; }
th { background: #f0f3f6; text-align: left; padding: 8px 10px; border: 1px solid var(--line); }
td { padding: 7px 10px; border: 1px solid var(--line); vertical-align: top; }
tr:nth-child(even) td { background: #f8fafb; }
.chip { display: inline-block; padding: 1px 9px; border-radius: 10px; font-weight: 600;
        font-size: 0.92em; white-space: nowrap; }
.chip.pass { background: #d9f0e1; color: var(--pass); }
.chip.partial { background: #faf0d2; color: var(--partial); }
.chip.fail { background: #fbdfe2; color: var(--fail); }
figure { margin: 22px 0; text-align: center; }
figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
figcaption { color: var(--muted); font-size: 0.86em; margin-top: 8px; text-align: left; }
.note { background: #fdf6e3; border-left: 4px solid var(--partial); padding: 10px 16px;
        border-radius: 0 8px 8px 0; font-size: 0.92em; margin: 14px 0; }
.narrative { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 18px 24px; }
.narrative p:first-child { margin-top: 0; }
code, pre { font-family: Consolas, monospace; font-size: 0.88em; background: #f0f3f6;
            border-radius: 4px; padding: 1px 5px; }
pre { padding: 10px 14px; overflow-x: auto; }
.src li { margin: 5px 0; font-size: 0.92em; }
.best { font-weight: 700; color: var(--pass); }
a { color: var(--accent); }
.meta { color: var(--muted); font-size: 0.85em; }
"""


def screening_table_html() -> str:
    rows = []
    for model, q, c, ow, cls, verdict, note in SCREENING_ROWS:
        rows.append(
            f"<tr><td><b>{model}</b></td><td>{q}</td><td>{c}</td><td>{ow}</td>"
            f"<td><span class='chip {cls}'>{verdict}</span></td><td>{note}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Model</th><th>Native quantile output</th>"
        "<th>Covariate conditioning (zero-shot)</th><th>Open weights</th>"
        "<th>Verdict</th><th>Notes</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def summary_table_html(summary: pd.DataFrame) -> str:
    order = ["chronos2", "bolt", "moirai", "climatology"]
    summary = summary.set_index("model").reindex([m for m in order if m in summary["model"].values])
    best = summary["wql"].idxmin()
    rows = []
    for model, row in summary.iterrows():
        cls = " class='best'" if model == best else ""
        rows.append(
            f"<tr><td{cls}>{MODEL_LABELS.get(model, model)}</td>"
            f"<td{cls}>{fmt(row['wql'])}</td>"
            f"<td>{fmt(row['mae_pct'], 2)}</td>"
            f"<td>{fmt(row['rmae_vs_seasonal_naive'], 3)}</td>"
            f"<td>{fmt(row['coverage_80'] * 100, 1)}%</td>"
            f"<td>{fmt(row['width_80_pct'], 1)}</td>"
            f"<td>{int(row['windows'])}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Model</th><th>WQL &darr;</th><th>MAE (% cap.) &darr;</th>"
        "<th>rMAE vs seasonal naive &darr;</th><th>Coverage q10&ndash;q90 (nominal 80%)</th>"
        "<th>Width q10&ndash;q90 (% cap.) &darr;</th><th>Windows</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def sources_html() -> str:
    items = [
        f"<li><b>{name}.</b> {desc}. <a href='{url}'>{url}</a></li>"
        for name, desc, url in SOURCES
    ]
    return f"<ol class='src'>{''.join(items)}</ol>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="foundation_model_screening_20260609")
    args = parser.parse_args()
    run_dir = PROJECT_DIR / "validation_outputs" / args.run_id
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(run_dir / "model_summary.csv")
    per_dam = pd.read_csv(run_dir / "per_dam_metrics.csv")
    dams = pd.read_csv(run_dir / "screening_dams.csv")

    s = summary.set_index("model")
    wql_c2 = s.loc["chronos2", "wql"]
    wql_clim = s.loc["climatology", "wql"]
    wql_bolt = s.loc["bolt", "wql"] if "bolt" in s.index else float("nan")
    wql_moirai = s.loc["moirai", "wql"] if "moirai" in s.index else float("nan")
    cov_c2 = s.loc["chronos2", "coverage_80"] * 100
    n_dams = dams.shape[0]
    n_windows = manifest["n_windows"]

    pivot = per_dam.pivot_table(index="dam_id", columns="model", values="wql")
    wins_vs_clim = int((pivot["chronos2"] < pivot["climatology"]).sum()) if "climatology" in pivot else 0
    wins_vs_bolt = int((pivot["chronos2"] < pivot["bolt"]).sum()) if "bolt" in pivot else 0
    wins_vs_moirai = int((pivot["chronos2"] < pivot["moirai"]).sum()) if "moirai" in pivot else 0

    figures = {
        name: embed_png(run_dir / f"{name}.png")
        for name in ["fig_wql_by_model", "fig_skill_vs_climatology", "fig_horizon_curves",
                     "fig_coverage_width"]
    }
    fan_imgs = sorted(run_dir.glob("fig_fan_*.png"))

    dam_list = ", ".join(
        f"{row.DAM_NAME} ({row.STATE}, {row.use_category.replace('_', ' ')})"
        for row in dams.itertuples(index=False)
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Foundation-model screening — Chronos-2 selection</title>
<style>{CSS}</style></head><body><div class="wrap">

<h1>Why Chronos-2? Foundation-model screening for dynamic operating bounds</h1>
<p class="subtitle">Sub-question 1 evidence: requirements-based literature screening (June 2026)
plus a zero-shot forecast comparison on ResOpsUS weekly storage.
Generated {date.today().isoformat()} &middot; run <code>{args.run_id}</code></p>

<div class="tldr">
<b>TL;DR.</b> The bound-derivation method imposes two hard requirements: native
<b>quantile output</b> (the quantiles <i>are</i> the bounds) and <b>covariate conditioning</b>
(calendar position; optionally static metadata). Screening 13 current foundation models against
these requirements eliminates all but a handful: most open models are univariate, TimeGPT-1 is a
closed API, and the field has partly moved <i>away</i> from covariates (Moirai-2 dropped them).
<b>Chronos-2 is the only model that passes every screen without qualification</b>, and benchmark +
hydrology literature corroborate the choice. The empirical check on {n_dams} cohort reservoirs
({n_windows} rolling-origin windows) confirms it: Chronos-2 achieves the best weighted quantile
loss ({fmt(wql_c2)} vs {fmt(wql_bolt)} Chronos-Bolt, {fmt(wql_moirai)} Moirai-1.1,
{fmt(wql_clim)} seasonal climatology) with the sharpest intervals at comparable coverage
({fmt(cov_c2, 0)}% vs nominal 80%), winning on {wins_vs_clim}/{n_dams} dams against climatology,
{wins_vs_bolt}/{n_dams} against Chronos-Bolt and {wins_vs_moirai}/{n_dams} against Moirai-1.1.
</div>

<h2>1&nbsp;&middot;&nbsp;The selection problem</h2>
<p>The model-selection question in this thesis is not &ldquo;which forecaster is most
accurate&rdquo; but <b>&ldquo;which forecaster can express the method at all.&rdquo;</b>
Deriving operating bounds from storage history requires (i) calibrated lower and upper
forecast quantiles, since a low and a high quantile are read directly as the conservation and
flood bound, and (ii) covariate conditioning, since reservoir operation is strongly governed by
calendar position, and the research design calls for testing static-metadata covariates.
Two soft requirements follow from the thesis setting: <b>open weights</b> (reproducibility;
no data egress to commercial APIs) and <b>zero-shot operation</b> (the global deployment target
has no per-reservoir training data).</p>

<h2>2&nbsp;&middot;&nbsp;Requirements screening of the 2024&ndash;2026 landscape</h2>
{screening_table_html()}
<div class="note"><b>Two screening observations worth stating in the thesis.</b>
(1)&nbsp;The covariate requirement is highly discriminating: of 13 models, only Chronos-2 and
Moirai&nbsp;1.1 pass it fully as open zero-shot models. (2)&nbsp;The field has partly moved
<i>away</i> from covariates &mdash; Moirai-2 explicitly dropped the covariate support of
Moirai&nbsp;1.x, citing scarce high-quality covariate training data &mdash; so the capability the
method needs is genuinely rare, not a checkbox.</div>

<h3>Benchmark corroboration</h3>
<p>Accuracy evidence <i>corroborates</i> rather than drives the selection. On
<b>fev-bench</b> &mdash; the only major benchmark whose 100 tasks include 46 with covariates
&mdash; the Chronos-2 paper reports a 90.7% win rate and 47.3% skill score, first on every subset
(univariate, multivariate, covariate); the live leaderboard still ranks it first among pretrained
models in June 2026, ahead of TimesFM-2.5 and TiRex. On <b>GIFT-Eval</b> (June 2026 snapshot),
Toto&nbsp;2.0's larger variants lead foundation models on CRPS &mdash; but Toto remains univariate,
so the honest claim is <b>&ldquo;best covariate-capable open model&rdquo;, not &ldquo;best
forecaster outright&rdquo;</b>. In hydrology specifically, Chronos was the best zero-shot model of
17 evaluated for Everglades water-level forecasting, and among the best (with Sundial) on CAMELS
streamflow.</p>

<h2>3&nbsp;&middot;&nbsp;Empirical check on cohort reservoirs</h2>
<p>To confirm the literature-based choice on the thesis data, the screening runs each surviving
candidate zero-shot on weekly storage-fraction series from <b>{n_dams} reservoirs of the
58-reservoir overlap cohort</b> (stratified by use category, top selection scores):
{dam_list}.</p>
<p><b>Setup</b> (mirrors the main Chronos pipeline): weekly W-SUN mean storage as % of capacity;
rolling forecast origins every {manifest['origin_step_weeks']} weeks in the post-2010 test period;
{manifest['horizon_weeks']}-week horizon; up to {manifest['context_weeks']}-week context;
quantiles 0.1&ndash;0.9; {n_windows} windows in total. The <b>seasonal-climatology baseline</b>
(per-epiweek empirical quantiles of the context window) is included deliberately &mdash; the main
validation found historical quantile bounds to be a strong baseline, so any credible screening
must beat it. <b>Chronos-Bolt serves as the no-covariate ablation</b> from the same model family;
<b>Moirai-1.1</b> is the only other open covariate-capable model. Forecast quality here is
<i>storage-forecast</i> skill (Sub-question&nbsp;1); end-to-end bound validation through the point
model is Sub-questions&nbsp;2&ndash;3.</p>

{summary_table_html(summary)}
<p class="meta">Medians of per-dam means. WQL = weighted quantile loss over q0.1&ndash;q0.9
(scale-free, lower better). rMAE = median-forecast MAE relative to a 52-week seasonal-naive
forecast (&lt;1 beats naive). Coverage/width describe the q10&ndash;q90 interval, which maps to
the operating envelope.</p>

<figure><img src="{figures['fig_wql_by_model']}" alt="WQL by model">
<figcaption><b>Headline result.</b> Probabilistic skill (weighted quantile loss) per model;
bars are medians across dams, dots individual dams.</figcaption></figure>

<figure><img src="{figures['fig_skill_vs_climatology']}" alt="Skill vs climatology per dam">
<figcaption><b>Per-reservoir skill against the seasonal-climatology baseline.</b> Positive bars
mean the model beats per-epiweek historical quantiles on that reservoir.</figcaption></figure>

<figure><img src="{figures['fig_horizon_curves']}" alt="Error vs lead time">
<figcaption><b>Error growth with lead time.</b> Mean quantile loss by forecast horizon
(weeks ahead).</figcaption></figure>

<figure><img src="{figures['fig_coverage_width']}" alt="Coverage and width">
<figcaption><b>Interval calibration and sharpness.</b> Left: empirical coverage of the
q10&ndash;q90 interval against the nominal 80% (dashed). Right: mean interval width &mdash;
narrower is sharper, but only meaningful at comparable coverage. Calibration matters directly
here because the interval is reinterpreted as the operating envelope.</figcaption></figure>

{''.join(f'<figure><img src="{embed_png(p)}" alt="{p.stem}"><figcaption><b>Example 52-week zero-shot forecast.</b> Observed weekly storage (black dashed) against each model&rsquo;s median and quantile fan.</figcaption></figure>' for p in fan_imgs)}

<h2>4&nbsp;&middot;&nbsp;Thesis-ready narrative (adapt freely)</h2>
<div class="narrative">
<p>Several foundation time series models now exist, but the bound-derivation method used here
imposes two structural requirements: the model must natively emit probabilistic forecast
quantiles, since a low and a high quantile are read directly as the conservation and flood bound,
and it must condition on covariates, since the experiments test calendar and static-metadata
conditioning. Screening the 2024&ndash;2026 landscape against these requirements is remarkably
discriminating. Most open zero-shot models are probabilistic but strictly univariate (Chronos,
Chronos-Bolt, Moirai-2, TiRex, Toto, Sundial, Lag-Llama); TTM and YingLong produce only point
forecasts; TimeGPT-1 supports both requirements but is a closed commercial API, which fails the
reproducibility requirement. Notably, the field has partly moved away from covariate support
&mdash; Moirai-2 dropped the capability its 1.x predecessor pioneered &mdash; making natively
covariate-capable, probabilistic, open models genuinely rare.</p>
<p>Chronos-2 [Ansari et al. 2025] is the only model that passes every screen without
qualification: an open (Apache-2.0), ~120M-parameter zero-shot model with a native 21-level
quantile head, an 8,192-step context window, and in-context conditioning on past-only,
known-future and categorical covariates. Benchmark evidence corroborates the selection: Chronos-2
leads fev-bench &mdash; the only major benchmark with covariate tasks &mdash; and independent
hydrological studies report Chronos-family models as the strongest zero-shot forecasters for
water-level and streamflow prediction.</p>
<p>A zero-shot storage-forecast comparison on {n_dams} cohort reservoirs confirmed the choice on
the thesis data. Against Chronos-Bolt (same family, no covariate support) and Moirai-1.1 (the
only other open covariate-capable model), Chronos-2 achieved the lowest weighted quantile loss
({fmt(wql_c2)}, vs {fmt(wql_bolt)} for Chronos-Bolt, {fmt(wql_moirai)} for Moirai-1.1 and
{fmt(wql_clim)} for a per-epiweek climatology baseline) with the sharpest prediction intervals
at comparable empirical coverage ({fmt(cov_c2, 0)}% against the nominal 80%), winning on
{wins_vs_clim} of {n_dams} reservoirs against the climatology baseline. All foundation models
slightly under-covered the nominal 80% interval, which motivates selecting the bound quantiles
empirically rather than assuming calibration (Sub-question&nbsp;2). Chronos-2 was therefore carried forward into the detailed bound-derivation and
end-to-end validation experiments.</p>
<p>Three caveats bound this selection. First, covariate capability does not guarantee covariate
benefit for reservoir storage specifically; the static-feature experiment (Sub-question&nbsp;4)
tests exactly this. Second, Chronos-2 is the best <i>covariate-capable open</i> model, not
necessarily the best univariate forecaster outright on every leaderboard snapshot. Third,
zero-shot quantiles are not automatically calibrated for any individual basin; the coverage
diagnostics above, and ultimately the end-to-end validation, are the appropriate tests.</p>
</div>

<h2>5&nbsp;&middot;&nbsp;Sources</h2>
{sources_html()}

<h2>6&nbsp;&middot;&nbsp;Reproduction</h2>
<pre>py chronos2/foundation_model_screening.py --models climatology,chronos2,bolt,moirai --run-id {args.run_id}
py chronos2/build_screening_figures.py --run-id {args.run_id}
py chronos2/build_screening_report.py --run-id {args.run_id}</pre>
<p class="meta">Outputs: <code>validation_outputs/{args.run_id}/</code> &mdash;
window_metrics.csv, per_dam_metrics.csv, model_summary.csv, example_forecasts.csv,
run_manifest.json. Models: amazon/chronos-2, amazon/chronos-bolt-base,
Salesforce/moirai-1.1-R-base (uni2ts), all CPU. Literature screening snapshot: June 2026.</p>

</div></body></html>"""

    out_path = run_dir / "model_screening_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
