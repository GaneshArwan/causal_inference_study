"""Interactive Streamlit dashboard for the Causal Inference Study."""

from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from src.causal_engine import run_full_study
from src.data_generator import DEFAULT_DATA_PATH, load_or_generate_dataset
from src.i18n import fmt_num, fmt_pct, fmt_usd, t
from src.schemas import EstimatorResult, SimulationSummary, StudyConfig, StudyResults
from src.simulation import SIMULATION_PATH
from src.train import (
    build_covariate_balance_figure,
    build_dag_figure,
    build_effect_comparison_figure,
    build_propensity_overlap_figure,
    render_markdown_report,
)

st.set_page_config(page_title="Causal Inference Study", layout="wide")


@st.cache_data(show_spinner="Running causal estimators...")
def _run_study(caliper: float, n_bootstrap: int):
    cfg = StudyConfig(caliper_sd_multiplier=caliper, n_bootstrap=n_bootstrap)
    df = load_or_generate_dataset(DEFAULT_DATA_PATH, n_samples=cfg.n_samples, seed=cfg.seed)
    results, ps, _ = run_full_study(df, config=cfg)
    return df, results, ps


def _show(fig: Figure) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _estimates_frame(results: StudyResults, locale: str) -> pd.DataFrame:
    ests = results.estimators
    return pd.DataFrame(
        {
            t("col_method", locale): [t(f"metric_{e.method}", locale) for e in ests],
            t("col_estimate", locale): [e.estimate for e in ests],
            t("col_se", locale): [e.se for e in ests],
            t("col_ci_low", locale): [e.ci_low for e in ests],
            t("col_ci_high", locale): [e.ci_high for e in ests],
        }
    )


def _render_summary(results: StudyResults, by_method: Dict[str, EstimatorResult], locale: str) -> None:
    naive = by_method["Naive Difference-in-Means"]
    causal = by_method["Doubly Robust AIPW (ATT)"]
    bal = results.covariate_balance

    c1, c2, c3 = st.columns(3)
    c1.metric(t("headline_naive", locale), fmt_usd(naive.estimate, locale), help=t("headline_naive_help", locale))
    c2.metric(
        t("headline_causal", locale),
        fmt_usd(causal.estimate, locale),
        delta=f"{fmt_usd(causal.estimate - results.true_att_benchmark, locale)} {t('vs_benchmark', locale)}",
        delta_color="off",
        help=t("headline_causal_help", locale),
    )
    c3.metric(
        t("headline_balance", locale),
        fmt_num(bal.max_abs_smd_after, locale),
        delta=fmt_num(bal.max_abs_smd_after - bal.max_abs_smd_before, locale),
        delta_color="inverse",
        help=t("headline_balance_help", locale),
    )

    message = t("balance_ok" if bal.balanced else "balance_fail", locale)
    (st.success if bal.balanced else st.warning)(message)
    st.markdown(f"**{t('naive_bias_note', locale)}**")
    st.markdown(t("causal_finding_note", locale))
    _show(build_effect_comparison_figure(results))


def _render_estimates(results: StudyResults, locale: str) -> None:
    frame = _estimates_frame(results, locale)
    money = {col: st.column_config.NumberColumn(format="$%.0f") for col in frame.columns[1:]}
    st.dataframe(frame, hide_index=True, column_config=money)
    st.download_button(t("download_estimates", locale), frame.to_csv(index=False), "estimates.csv", "text/csv")
    st.download_button(t("download_report", locale), results.model_dump_json(indent=2), "results.json", "application/json")


def _render_balance(df: pd.DataFrame, ps, results: StudyResults, locale: str) -> None:
    pm = results.propensity_metrics
    m1, m2, m3 = st.columns(3)
    m1.metric(t("cv_auc_label", locale), fmt_num(pm.cv_auc_roc, locale))
    m2.metric(t("overlap_label", locale), fmt_pct(pm.common_support_fraction, locale))
    m3.metric(t("balance_before_after", locale), f"{fmt_num(results.covariate_balance.max_abs_smd_before, locale)} → {fmt_num(results.covariate_balance.max_abs_smd_after, locale)}")
    left, right = st.columns(2)
    with left:
        _show(build_covariate_balance_figure(results))
        st.caption(t("fig_balance_caption", locale))
    with right:
        _show(build_propensity_overlap_figure(df, ps))
        st.caption(t("overlap_caption", locale))


def _render_robustness(results: StudyResults, locale: str) -> None:
    sens = results.sensitivity
    c1, c2, c3 = st.columns(3)
    c1.metric(t("e_value_label", locale), f"{fmt_num(sens.e_value_point, locale)} / {fmt_num(sens.e_value_ci, locale)}", help=t("evalue_caption", locale))
    c2.metric(
        t("placebo_label", locale),
        fmt_usd(sens.placebo_effect, locale),
        delta=f"p = {fmt_num(sens.placebo_p_value, locale, 4)}",
        delta_color="off",
        help=t("placebo_caption", locale),
    )
    c3.metric(t("gamma_label", locale), fmt_num(sens.gamma_critical, locale, 2), help=t("gamma_caption", locale))

    st.subheader(t("simulation_heading", locale))
    if not SIMULATION_PATH.exists():
        return
    try:
        sim = SimulationSummary.model_validate_json(SIMULATION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    st.caption(t("simulation_note", locale).format(reps=sim.n_reps_completed, true_att=fmt_usd(sim.true_att, locale)))
    sim_frame = pd.DataFrame(
        {
            t("col_method", locale): [t(f"metric_{m.method}", locale) for m in sim.methods],
            t("sim_col_bias", locale): [m.bias for m in sim.methods],
            t("sim_col_rmse", locale): [m.rmse for m in sim.methods],
            t("sim_col_coverage", locale): [m.coverage for m in sim.methods],
            t("sim_col_runs", locale): [m.n_runs for m in sim.methods],
        }
    )
    st.dataframe(
        sim_frame,
        hide_index=True,
        column_config={
            t("sim_col_bias", locale): st.column_config.NumberColumn(format="$%.0f"),
            t("sim_col_rmse", locale): st.column_config.NumberColumn(format="$%.0f"),
            t("sim_col_coverage", locale): st.column_config.NumberColumn(format="percent"),
        },
    )


def _render_data_method(df: pd.DataFrame, results: StudyResults, locale: str) -> None:
    st.subheader(t("group_means", locale))
    st.dataframe(df.groupby("treat").mean().round(2).reset_index())
    st.subheader(t("data_preview", locale))
    st.dataframe(df.head(50), hide_index=True)
    st.download_button(t("download_data", locale), df.to_csv(index=False), "lalonde_study.csv", "text/csv")
    st.subheader(t("method_heading", locale))
    _show(build_dag_figure())
    st.caption(t("dag_caption", locale))
    st.markdown(render_markdown_report(results, locale=locale))


def main() -> None:
    with st.sidebar:
        locale = st.selectbox(t("locale_label", "en"), options=["en", "id"], index=0)
        st.header(t("sidebar_heading", locale))
        caliper = st.slider(t("caliper_label", locale), 0.05, 1.0, 0.2, 0.05, help=t("caliper_help", locale))
        n_boot = st.slider(t("bootstrap_label", locale), 50, 500, 150, 50, help=t("bootstrap_help", locale))

    df, results, ps = _run_study(caliper, n_boot)
    by_method = {e.method: e for e in results.estimators}

    st.title(t("app_title", locale))
    st.caption(t("app_subtitle", locale))

    tabs = st.tabs([t(k, locale) for k in ("tab_summary", "tab_estimates", "tab_balance", "tab_robustness", "tab_data")])
    with tabs[0]:
        _render_summary(results, by_method, locale)
    with tabs[1]:
        _render_estimates(results, locale)
    with tabs[2]:
        _render_balance(df, ps, results, locale)
    with tabs[3]:
        _render_robustness(results, locale)
    with tabs[4]:
        _render_data_method(df, results, locale)


main()
