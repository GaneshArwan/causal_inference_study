"""Internationalization helpers backed by Babel for English and Indonesian."""

from typing import Dict

from babel.numbers import format_currency, format_decimal, format_percent

SUPPORTED_LOCALES = ("en", "id")

_BABEL_LOCALE_MAP: Dict[str, str] = {
    "en": "en_US",
    "id": "id_ID",
}

MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "app_title": "Causal Inference Study: Job Training Earnings Impact",
        "app_subtitle": "Separating true causal treatment effects from selection bias in observational data.",
        "report_title": "Causal Inference Report: Job Training Program Impact on Earnings",
        "exec_summary": "Executive Summary",
        "naive_bias_note": (
            "A naive comparison of average earnings makes the training program appear harmful "
            "because participants started with significantly lower prior earnings and less schooling."
        ),
        "causal_finding_note": (
            "After controlling for baseline covariates via Propensity Score Matching, IPW, "
            "Doubly Robust (AIPW), and Difference-in-Differences, the estimated treatment effect "
            "is consistently positive."
        ),
        "methodology_heading": "Methodology & Assumptions",
        "sensitivity_heading": "Sensitivity & Robustness Analysis",
        "limitations_heading": "Limitations",
        "limitations_body": (
            "Causal estimates rely on conditional ignorability (no unmeasured confounders affecting "
            "both training enrollment and earnings growth), positivity (non-zero treatment probability "
            "across covariate strata), and SUTVA (no spillover across individuals). "
            "Difference-in-Differences additionally assumes parallel counterfactual earnings trajectories "
            "between 1975 and 1978."
        ),
        "sample_size_label": "Sample size",
        "units_treated_control": "{total} units ({treated} treated, {control} controls)",
        "ci_range": "95% CI: {low} to {high}",
        "cv_auc_label": "Propensity Model 5-Fold CV AUC-ROC",
        "precision_label": "Precision",
        "recall_label": "Recall",
        "overlap_label": "Common Support Overlap",
        "balance_before_after": "Max |SMD| Before -> After Matching",
        "balance_status_label": "Balance Status",
        "e_value_label": "E-Value (Point / Lower CI)",
        "placebo_label": "Placebo Test (Controls Only)",
        "gamma_label": "Critical Rosenbaum Gamma (p > 0.05)",
        "metric_Naive Difference-in-Means": "Naive Difference-in-Means",
        "metric_Propensity Score Matching (ATT)": "Propensity Score Matching (ATT)",
        "metric_Inverse Probability Weighting (ATT)": "Inverse Probability Weighting (ATT)",
        "metric_Doubly Robust AIPW (ATT)": "Doubly Robust AIPW (ATT)",
        "metric_Difference-in-Differences (DiD)": "Difference-in-Differences (DiD)",
        "caliper_label": "Matching Caliper (SD of logit PS)",
        "bootstrap_label": "Bootstrap Replicates",
        "locale_label": "Language / Bahasa",
        "fig_balance_caption": "Covariate Balance (Love Plot)",
        "fig_effect_caption": "Naive vs. Causal Estimators",
        "balance_ok": "Post-matching covariate balance achieved (max |SMD| <= 0.10).",
        "balance_fail": "Covariate imbalance remains above 0.10 threshold.",
        "tab_summary": "Summary",
        "tab_estimates": "Estimates",
        "tab_balance": "Balance & Overlap",
        "tab_robustness": "Robustness",
        "tab_data": "Data & Method",
        "sidebar_heading": "Settings",
        "headline_naive": "Naive comparison",
        "headline_naive_help": "Raw difference in mean 1978 earnings. Biased because low earners enroll more often.",
        "headline_causal": "Causal estimate (AIPW)",
        "headline_causal_help": "Doubly robust effect on the treated after adjusting for observed covariates.",
        "vs_benchmark": "vs. true effect",
        "headline_balance": "Max |SMD| after matching",
        "headline_balance_help": "Below 0.10 means treated and matched controls look alike on every covariate.",
        "caliper_help": "A smaller caliper gives tighter matches but drops more treated units.",
        "bootstrap_help": "More replicates give smoother confidence intervals but run slower.",
        "col_method": "Method",
        "col_estimate": "Estimate (USD)",
        "col_se": "Std. error (USD)",
        "col_ci_low": "CI low (USD)",
        "col_ci_high": "CI high (USD)",
        "download_report": "Download results (JSON)",
        "download_estimates": "Download estimates (CSV)",
        "download_data": "Download dataset (CSV)",
        "evalue_caption": "An unmeasured confounder must be associated with both enrollment and earnings by at least this risk ratio to explain away the result.",
        "placebo_caption": "Fake treatment assigned among controls only. An effect near zero with a high p-value means the pipeline does not invent signal.",
        "gamma_caption": "Hidden bias must multiply the odds of enrollment by this factor before the matched-pair sign test loses significance.",
        "simulation_heading": "Monte Carlo validation",
        "simulation_note": "Every estimator was re-run on {reps} fresh datasets with a known true effect of {true_att}. Coverage close to 95% means the confidence intervals are honest.",
        "sim_col_bias": "Mean bias (USD)",
        "sim_col_rmse": "RMSE (USD)",
        "sim_col_coverage": "95% CI coverage",
        "sim_col_runs": "Runs",
        "data_preview": "Dataset preview (first 50 rows)",
        "group_means": "Group means",
        "dag_caption": "Assumed causal structure",
        "overlap_caption": "Propensity score overlap",
        "method_heading": "Method & report",
    },
    "id": {
        "app_title": "Studi Inferensi Kausal: Dampak Pelatihan Kerja terhadap Pendapatan",
        "app_subtitle": "Memisahkan efek kausal sebenarnya dari bias seleksi pada data observasional.",
        "report_title": "Laporan Inferensi Kausal: Dampak Program Pelatihan Kerja pada Pendapatan",
        "exec_summary": "Ringkasan Eksekutif",
        "naive_bias_note": (
            "Perbandingan rata-rata secara naif membuat program pelatihan tampak merugikan "
            "karena peserta memiliki pendapatan awal dan tingkat pendidikan yang jauh lebih rendah."
        ),
        "causal_finding_note": (
            "Setelah mengontrol kovariat dasar melalui Propensity Score Matching, IPW, "
            "Doubly Robust (AIPW), dan Difference-in-Differences, estimasi efek perlakuan "
            "konsisten bernilai positif."
        ),
        "methodology_heading": "Metodologi & Asumsi",
        "sensitivity_heading": "Analisis Sensitivitas & Ketahanan",
        "limitations_heading": "Keterbatasan",
        "limitations_body": (
            "Estimasi kausal bergantung pada asumsi conditional ignorability (tidak ada pembaur "
            "tak terukur yang memengaruhi partisipasi pelatihan dan pertumbuhan pendapatan), "
            "positivity (peluang perlakuan bukan nol di setiap strata kovariat), serta SUTVA "
            "(tidak ada efek limpahan antar individu). Difference-in-Differences juga mengasumsikan "
            "tren pendapatan kontrafaktual yang sejajar antara 1975 dan 1978."
        ),
        "sample_size_label": "Ukuran sampel",
        "units_treated_control": "{total} unit ({treated} perlakuan, {control} kontrol)",
        "ci_range": "IK 95%: {low} hingga {high}",
        "cv_auc_label": "AUC-ROC CV 5-Fold Model Propensity",
        "precision_label": "Presisi",
        "recall_label": "Recall",
        "overlap_label": "Irisan Common Support",
        "balance_before_after": "Maks |SMD| Sebelum -> Sesudah Pencocokan",
        "balance_status_label": "Status Keseimbangan",
        "e_value_label": "E-Value (Titik / Batas Bawah IK)",
        "placebo_label": "Uji Plasebo (Khusus Kontrol)",
        "gamma_label": "Gamma Rosenbaum Kritis (p > 0.05)",
        "metric_Naive Difference-in-Means": "Selisih Rata-Rata Naif",
        "metric_Propensity Score Matching (ATT)": "Propensity Score Matching (ATT)",
        "metric_Inverse Probability Weighting (ATT)": "Inverse Probability Weighting (ATT)",
        "metric_Doubly Robust AIPW (ATT)": "Doubly Robust AIPW (ATT)",
        "metric_Difference-in-Differences (DiD)": "Difference-in-Differences (DiD)",
        "caliper_label": "Caliper Pencocokan (SD logit PS)",
        "bootstrap_label": "Ulangan Bootstrap",
        "locale_label": "Bahasa / Language",
        "fig_balance_caption": "Keseimbangan Kovariat (Love Plot)",
        "fig_effect_caption": "Estimator Naif vs. Kausal",
        "balance_ok": "Keseimbangan kovariat pasca-pencocokan tercapai (maks |SMD| <= 0.10).",
        "balance_fail": "Ketidakseimbangan kovariat masih melebihi ambang 0.10.",
        "tab_summary": "Ringkasan",
        "tab_estimates": "Estimasi",
        "tab_balance": "Keseimbangan & Irisan",
        "tab_robustness": "Ketahanan",
        "tab_data": "Data & Metode",
        "sidebar_heading": "Pengaturan",
        "headline_naive": "Perbandingan naif",
        "headline_naive_help": "Selisih rata-rata pendapatan 1978 tanpa penyesuaian. Bias karena peserta berpendapatan rendah lebih sering mendaftar.",
        "headline_causal": "Estimasi kausal (AIPW)",
        "headline_causal_help": "Efek doubly robust pada kelompok perlakuan setelah menyesuaikan kovariat teramati.",
        "vs_benchmark": "dari efek sebenarnya",
        "headline_balance": "Maks |SMD| setelah pencocokan",
        "headline_balance_help": "Di bawah 0.10 berarti kelompok perlakuan dan kontrol hasil pencocokan serupa pada semua kovariat.",
        "caliper_help": "Caliper lebih kecil memberi pencocokan lebih ketat tetapi membuang lebih banyak unit perlakuan.",
        "bootstrap_help": "Replikasi lebih banyak memberi interval kepercayaan lebih halus tetapi lebih lambat.",
        "col_method": "Metode",
        "col_estimate": "Estimasi (USD)",
        "col_se": "Galat baku (USD)",
        "col_ci_low": "IK bawah (USD)",
        "col_ci_high": "IK atas (USD)",
        "download_report": "Unduh hasil (JSON)",
        "download_estimates": "Unduh estimasi (CSV)",
        "download_data": "Unduh dataset (CSV)",
        "evalue_caption": "Pembaur tak terukur harus berasosiasi dengan pendaftaran dan pendapatan minimal sebesar rasio risiko ini agar hasil bisa terbantahkan.",
        "placebo_caption": "Perlakuan palsu hanya diberikan di antara kelompok kontrol. Efek mendekati nol dengan p-value tinggi berarti pipeline tidak menciptakan sinyal.",
        "gamma_caption": "Bias tersembunyi harus mengalikan odds pendaftaran sebesar faktor ini sebelum uji tanda pasangan kehilangan signifikansi.",
        "simulation_heading": "Validasi Monte Carlo",
        "simulation_note": "Setiap estimator dijalankan ulang pada {reps} dataset baru dengan efek sebenarnya {true_att}. Cakupan mendekati 95% berarti interval kepercayaan jujur.",
        "sim_col_bias": "Rata-rata bias (USD)",
        "sim_col_rmse": "RMSE (USD)",
        "sim_col_coverage": "Cakupan IK 95%",
        "sim_col_runs": "Jumlah run",
        "data_preview": "Pratinjau dataset (50 baris pertama)",
        "group_means": "Rata-rata per kelompok",
        "dag_caption": "Struktur kausal yang diasumsikan",
        "overlap_caption": "Irisan skor propensity",
        "method_heading": "Metode & laporan",
    },
}


def t(key: str, locale: str = "en") -> str:
    """Translate a message key with safe fallback to English."""
    lang = locale if locale in SUPPORTED_LOCALES else "en"
    return MESSAGES[lang].get(key, MESSAGES["en"].get(key, key))


def fmt_usd(amount: float, locale: str = "en") -> str:
    """Format a dollar value using Babel locale conventions."""
    babel_loc = _BABEL_LOCALE_MAP.get(locale, "en_US")
    return format_currency(amount, "USD", locale=babel_loc, format="#,##0")


def fmt_num(value: float, locale: str = "en", decimals: int = 3) -> str:
    """Format a decimal number using Babel locale rules."""
    babel_loc = _BABEL_LOCALE_MAP.get(locale, "en_US")
    pattern = "#,##0." + ("0" * decimals) if decimals > 0 else "#,##0"
    return format_decimal(round(value, decimals), format=pattern, locale=babel_loc)


def fmt_pct(value: float, locale: str = "en") -> str:
    """Format a proportion [0, 1] as a percentage string via Babel."""
    babel_loc = _BABEL_LOCALE_MAP.get(locale, "en_US")
    return format_percent(value, format="0.0%", locale=babel_loc)
