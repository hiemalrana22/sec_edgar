"""
Earnings Call NLP Alpha Signal — interactive results dashboard.

Read-only Streamlit app over the artifacts produced by `run_pipeline.py`. It does
NOT re-run the pipeline; it loads the parquet/JSON outputs and recomputes the
event-study significance and backtest live as you change the sector/ticker
filters, so you can slice the results interactively.

Launch:
    conda activate earnings_alpha
    streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.backtest import strategy as bt
from src.market import event_study as es

st.set_page_config(page_title="Earnings Call NLP Alpha Signal", layout="wide",
                   page_icon="📈")

NAVY, TEAL, RUST, GREY = "#1f3a5f", "#2a9d8f", "#c1440e", "#9aa0a6"


# --------------------------------------------------------------------------- #
# Cached loaders (return None if the artifact isn't there yet)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _parquet(path_str: str):
    from pathlib import Path
    p = Path(path_str)
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _json(path_str: str):
    from pathlib import Path
    p = Path(path_str)
    return json.loads(p.read_text()) if p.exists() else None


def load_all():
    return {
        "dataset": _parquet(str(config.DATASET_PARQUET)),
        "features": _parquet(str(config.NLP_FEATURES_PARQUET)),
        "coverage": _parquet(str(config.PROCESSED_DIR / "coverage.parquet")),
        "importance": _parquet(str(config.PROCESSED_DIR / "feature_importance.parquet")),
        "predictions": _parquet(str(config.MODEL_PREDICTIONS_PARQUET)),
        "metrics": _json(str(config.PROCESSED_DIR / "model_metrics.json")),
        "bt_detail": _json(str(config.PROCESSED_DIR / "backtest_detail.json")),
    }


def _fmt(x, pct=False, dp=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x*100:.{dp}f}%" if pct else f"{x:.{dp}f}"


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("📈 Earnings Call NLP Alpha Signal")
st.caption("FinBERT tone + engineered uncertainty/evasiveness features over SEC EDGAR "
           "earnings exhibits → market-model event study → XGBoost signal → cost-aware backtest.")

art = load_all()
ds = art["dataset"]

if ds is None or ds.empty:
    st.warning("No results found yet. Run the pipeline first:\n\n"
               "```bash\nconda activate earnings_alpha\npython run_pipeline.py --smoke\n```")
    st.stop()

ds = ds.copy()
ds["call_date"] = pd.to_datetime(ds["call_date"])
ds["quarter"] = ds["call_date"].dt.to_period("Q").astype(str)

# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Filters")
    sectors = sorted(ds["sector"].dropna().unique().tolist())
    sel_sectors = st.multiselect("Sector", sectors, default=sectors)
    tickers_avail = sorted(ds.loc[ds["sector"].isin(sel_sectors), "ticker"].unique().tolist())
    sel_tickers = st.multiselect("Ticker", tickers_avail, default=tickers_avail)
    horizon = st.selectbox("CAR horizon (trading days)", list(config.CAR_HORIZONS),
                           index=list(config.CAR_HORIZONS).index(config.TARGET_HORIZON))
    car_col = f"car_{horizon}"
    st.divider()
    st.caption(f"Universe loaded: **{ds['ticker'].nunique()}** tickers, "
               f"**{len(ds)}** calls\n\nFY{config.FY_START}–{config.FY_END} · "
               f"benchmark {config.BENCHMARK} · EDGAR-only")
    st.caption("This dashboard is read-only over pipeline artifacts. "
               "Re-run `python run_pipeline.py` to refresh data.")

fds = ds[ds["ticker"].isin(sel_tickers)].copy()
if fds.empty:
    st.info("No calls match the current filter. Widen the sector/ticker selection.")
    st.stop()

# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
pooled = es.car_significance(fds, car_col)
ls_res = bt.run_long_short(fds, signal_col="finbert_sentiment", horizon=horizon,
                           name="L/S FinBERT tone")
m = art["metrics"]
qa_rate = float(fds["qa_n_pairs"].gt(0).mean()) if "qa_n_pairs" in fds else float("nan")

k = st.columns(6)
k[0].metric("Calls", len(fds))
k[1].metric("Tickers", fds["ticker"].nunique())
k[2].metric(f"Mean CAR(+1,+{horizon})", _fmt(pooled["mean_car"], pct=True),
            help=f"t={pooled['t_stat']:.2f}, p={pooled['p_value']:.3f}")
k[3].metric("L/S tone Sharpe", _fmt(ls_res["sharpe"]),
            help="Annualized, net of 15bps one-way costs")
k[4].metric("OOS IC (model)", _fmt(m["reg_metrics"]["ic"]) if m else "—",
            help="Out-of-sample Spearman IC (full universe, time-aware test split)")
k[5].metric("Q&A coverage", _fmt(qa_rate, pct=True, dp=0),
            help="Share of exhibits with a parsed analyst Q&A section")

st.divider()

tabs = st.tabs(["Overview", "Data & Coverage", "NLP Features", "Event Study",
                "Signal Model", "Backtest", "Report"])

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tabs[0]:
    st.subheader("What this is")
    st.markdown(
        "- **Question:** do tone / uncertainty / evasiveness signals in earnings "
        "communications predict short-horizon abnormal returns?\n"
        "- **Pipeline:** collect (EDGAR 8-K Item 2.02 exhibits) → FinBERT + engineered "
        "features → market-model event study (CAR) → XGBoost signal (time-aware split, "
        "Information Coefficient) → cost-aware long/short backtest vs baselines.\n"
        "- **Honesty:** numbers below are computed live from the artifacts; nothing is "
        "hard-coded. Results are reported honestly for the loaded universe — "
        "magnitudes scale with sample size and are presented without inflation.")
    c1, c2 = st.columns(2)
    with c1:
        by_sector = fds["sector"].value_counts().reset_index()
        by_sector.columns = ["sector", "calls"]
        fig = px.bar(by_sector, x="sector", y="calls", title="Calls by sector",
                     color_discrete_sequence=[NAVY])
        st.plotly_chart(fig, width="stretch")
    with c2:
        by_q = fds.groupby("quarter").size().reset_index(name="calls")
        fig = px.bar(by_q, x="quarter", y="calls", title="Calls per quarter",
                     color_discrete_sequence=[TEAL])
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Data & Coverage
# --------------------------------------------------------------------------- #
with tabs[1]:
    st.subheader("Universe coverage")
    cov = art["coverage"]
    c1, c2 = st.columns(2)
    if cov is not None and not cov.empty:
        cov = cov.copy()
        cov["ok"] = cov["status"].isin(["ok", "cached"])
        rate = cov[cov["ticker"].isin(sel_tickers)].groupby("ticker")["ok"].mean().reset_index()
        fig = px.bar(rate.sort_values("ok"), x="ok", y="ticker", orientation="h",
                     title="Transcript availability by ticker", range_x=[0, 1],
                     color_discrete_sequence=[NAVY])
        c1.plotly_chart(fig, width="stretch")
    fig = px.histogram(fds, x="n_words", nbins=30, title="Words per call",
                       color_discrete_sequence=[TEAL])
    c2.plotly_chart(fig, width="stretch")
    st.caption("EDGAR-only exhibits are mostly press releases; analyst Q&A is "
               "frequently absent, so Q&A-dependent features are NaN where missing.")

# --------------------------------------------------------------------------- #
# NLP Features
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.subheader("FinBERT sentiment & engineered features")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(fds, x="kw_net_sentiment", y="finbert_sentiment", color="sector",
                         hover_data=["ticker", "fiscal_label"],
                         title="FinBERT vs naive keyword sentiment")
        corr = fds["finbert_sentiment"].corr(fds["kw_net_sentiment"])
        fig.add_annotation(text=f"r = {corr:.2f}", xref="paper", yref="paper",
                           x=0.02, y=0.98, showarrow=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        feat_opts = ["finbert_sentiment", "uncertainty_score", "hedge_density",
                     "modal_density", "mattr", "ttr", "avg_sentence_len", "flesch_kincaid"]
        feat_opts = [f for f in feat_opts if f in fds.columns]
        feat = st.selectbox("Feature distribution", feat_opts)
        fig = px.histogram(fds, x=feat, nbins=30, color_discrete_sequence=[RUST])
        st.plotly_chart(fig, width="stretch")
    st.markdown("**Per-call features** (filtered)")
    show_cols = ["ticker", "fiscal_label", "call_date", "finbert_sentiment",
                 "uncertainty_score", "hedge_density", "mattr", "flesch_kincaid", car_col]
    show_cols = [c for c in show_cols if c in fds.columns]
    st.dataframe(fds[show_cols].sort_values("call_date", ascending=False),
                 width="stretch", height=320)

# --------------------------------------------------------------------------- #
# Event Study
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.subheader(f"Market-model abnormal returns — CAR(+1, +{horizon})")
    cc = st.columns(3)
    for i, h in enumerate(config.CAR_HORIZONS):
        s = es.car_significance(fds, f"car_{h}")
        cc[i].metric(f"Mean CAR +{h}d", _fmt(s["mean_car"], pct=True),
                     help=f"t={s['t_stat']:.2f}, p={s['p_value']:.3f}, n={s['n']}")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(fds, x=fds[car_col] * 100, nbins=30,
                           title=f"CAR(+1,+{horizon}) distribution (%)",
                           color_discrete_sequence=[NAVY])
        fig.add_vline(x=fds[car_col].mean() * 100, line_dash="dash", line_color=RUST)
        st.plotly_chart(fig, width="stretch")
    with c2:
        w = es.add_terciles(fds.dropna(subset=[car_col, "finbert_sentiment"]),
                            "finbert_sentiment", "tone")
        grp = es.significance_by_group(w, car_col, "tone")
        order = [g for g in ["Low", "Mid", "High"] if g in grp.index]
        means = [grp.loc[g, "mean_car"] * 100 for g in order]
        errs = [1.96 * grp.loc[g, "std_car"] / np.sqrt(grp.loc[g, "n"]) * 100 for g in order]
        fig = go.Figure(go.Bar(x=order, y=means, error_y=dict(type="data", array=errs),
                               marker_color=[RUST, GREY, TEAL][:len(order)]))
        fig.update_layout(title="Mean CAR by FinBERT tone tercile (95% CI)",
                          yaxis_title="mean CAR (%)")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(grp[["n", "mean_car", "t_stat", "p_value"]].round(4),
                     width="stretch")
    st.caption("CAR is cumulated from t+1 so the signal is tradeable (no look-ahead). "
               "Estimation window [-250,-30] on a market model vs " + config.BENCHMARK + ".")

# --------------------------------------------------------------------------- #
# Signal Model
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.subheader("XGBoost signal — out-of-sample")
    if m:
        rm, cm = m["reg_metrics"], m["cls_metrics"]
        cc = st.columns(5)
        cc[0].metric("IC (Spearman)", _fmt(rm["ic"]))
        cc[1].metric("RMSE", _fmt(rm["rmse"], dp=4))
        cc[2].metric("Direction acc.", _fmt(cm["accuracy"]))
        cc[3].metric("ROC-AUC", _fmt(cm.get("roc_auc")))
        cc[4].metric("Train→Test", f"{m['n_train']}→{m['n_test']}")
        st.caption(f"Time-aware split: train ≤ {m['train_end']}, test ≥ {m['test_start']}. "
                   "Metrics reflect the full modeling universe (not the sidebar filter).")
    imp = art["importance"]
    if imp is not None and not imp.empty:
        top = imp["importance"].sort_values(ascending=True).tail(15).reset_index()
        top.columns = ["feature", "importance"]
        fig = px.bar(top, x="importance", y="feature", orientation="h",
                     title="Top-15 feature importance (gain)", color_discrete_sequence=[NAVY])
        st.plotly_chart(fig, width="stretch")
    preds = art["predictions"]
    if preds is not None and not preds.empty:
        st.markdown("**Out-of-sample predictions**")
        st.dataframe(preds.sort_values("call_date", ascending=False),
                     width="stretch", height=300)

# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
with tabs[5]:
    st.subheader("Cost-aware long/short backtest")
    results = [
        bt.run_long_short(fds, "finbert_sentiment", horizon=horizon, name="L/S FinBERT tone"),
        bt.run_naive_sentiment(fds, horizon=horizon),
        bt.run_buy_and_hold(fds, horizon=horizon),
    ]
    table = bt.compare(results)
    st.dataframe(table.round(3), width="stretch")
    fig = go.Figure()
    colors = [TEAL, RUST, NAVY, GREY]
    for i, r in enumerate(results):
        if r["_equity"]:
            fig.add_trace(go.Scatter(y=r["_equity"], x=list(range(len(r["_equity"]))),
                                     mode="lines+markers", name=r["strategy"],
                                     line=dict(color=colors[i % len(colors)])))
    fig.add_hline(y=1.0, line_dash="dot", line_color="black")
    fig.update_layout(title="Cumulative growth of $1 (net of costs)",
                      xaxis_title="rebalance period (quarter)", yaxis_title="equity")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Quarterly long/short quintiles on the filtered universe, hold {horizon}d, "
               f"{config.TXN_COST_BPS:.0f}bps commission + {config.SLIPPAGE_BPS:.0f}bps "
               "slippage per leg. Filters change the universe → results recompute live.")

# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
with tabs[6]:
    st.subheader("Research note")
    pdf_path = config.REPORTS_DIR / "earnings_call_alpha_signal_report.pdf"
    md_path = config.REPORTS_DIR / "earnings_call_alpha_signal_report.md"
    if pdf_path.exists():
        st.download_button("⬇️ Download PDF report", pdf_path.read_bytes(),
                           file_name=pdf_path.name, mime="application/pdf")
    cols = st.columns(2)
    figs = sorted(config.FIGURES_DIR.glob("*.png"))
    for i, f in enumerate(figs):
        cols[i % 2].image(str(f), caption=f.stem, width="stretch")
    if md_path.exists():
        with st.expander("Full markdown report"):
            st.markdown(md_path.read_text())
