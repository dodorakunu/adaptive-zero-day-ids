"""Warm-cream 3-panel operator dashboard with left sidebar navbar for Adaptive Zero-Day IDS (M09).

Panels in left navbar:
  1. Anomali Özeti         — Latest model detected anomaly counts, plain description & circular charts
  2. FP & Metrik Tabloları — False Positive (FP/FPR), Confusion Matrix, F1/Recall/AUC & breakdown tables
  3. XAI Açıklamaları      — Integrated Gradients (M07) feature attributions & anomaly table

Run with:
    streamlit run src/ui/streamlit_app.py
"""

from html import escape
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when launched via `streamlit run`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from src.ui.charts import (
    PALETTE,
    build_adaptive_threshold_evolution_chart,
    build_alarm_tier_donut_chart,
    build_attack_detection_donut_chart,
    build_xai_diverging_bar_chart,
    render_circular_gauge_svg,
    short_bundle_label,
)
from src.ui.dashboard_service import DashboardService

_NAV_PANELS = [
    "1. Anomali Özeti",
    "2. FP & Metrik Tabloları",
    "3. XAI Açıklamaları",
    "4. Adaptif Eşik & Alarm",
]


def _inject_cream_css() -> None:
    st.markdown(
        """
        <style>
        /* Warm cream left sidebar navbar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #F3EBDD 0%, #ECE2D0 100%) !important;
            border-right: 1px solid #DFD3BF !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.1rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        section[data-testid="stSidebar"] .stButton > button,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
        section[data-testid="stSidebar"] button[data-testid="stPopoverButton"] {
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            padding: 0.58rem 0.9rem !important;
            border-radius: 11px !important;
            font-size: 0.88rem !important;
            font-weight: 650 !important;
            margin-bottom: 2px !important;
        }
        section[data-testid="stSidebar"] .stButton > button > div,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] > div,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] > div,
        section[data-testid="stSidebar"] button[data-testid="stPopoverButton"] > div,
        section[data-testid="stSidebar"] .stButton > button p,
        section[data-testid="stSidebar"] button[data-testid="stPopoverButton"] p {
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            text-align: left !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: transparent !important;
            border-color: transparent !important;
            color: #4A3F35 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #E6DAC6 !important;
            border-color: #D9C9AE !important;
            color: #2B241D !important;
        }

        /* Subtle transparent top bar & hide Streamlit's Deploy button */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        .stAppDeployButton,
        [data-testid="stAppDeployButton"] {
            display: none !important;
        }

        /* Warm cream / ivory editorial canvas */
        .stApp {
            background:
                radial-gradient(circle at 8% 0%, rgba(217, 178, 130, 0.16), transparent 38%),
                radial-gradient(circle at 92% 4%, rgba(184, 93, 59, 0.08), transparent 34%),
                linear-gradient(180deg, #FAF6EE 0%, #F4EDE0 100%);
            color: #2B241D;
        }
        .block-container {
            padding-top: 2.4rem !important;
            padding-bottom: 2.2rem !important;
            max-width: 1340px;
        }

        /* Sidebar brand & nav divider */
        .ids-side-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px 12px;
            margin-bottom: 14px;
            border-radius: 13px;
            background: #FFFDF8;
            border: 1px solid #E2D7C4;
            box-shadow: 0 2px 10px rgba(68, 52, 34, 0.045);
        }
        .ids-nav-section {
            font-size: 0.69rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #857666;
            padding: 4px 6px 6px 6px;
        }
        .ids-hover-card-sidebar {
            width: 215px !important;
            max-width: 215px !important;
        }

        /* Status pulse dot */
        .ids-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
            background: #2E7D6B;
            box-shadow: 0 0 0 4px rgba(46, 125, 107, 0.16);
            animation: ids-cream-pulse 2s infinite;
        }
        @keyframes ids-cream-pulse {
            0% { box-shadow: 0 0 0 0 rgba(46, 125, 107, 0.42); }
            70% { box-shadow: 0 0 0 8px rgba(46, 125, 107, 0); }
            100% { box-shadow: 0 0 0 0 rgba(46, 125, 107, 0); }
        }

        /* Clean 4-card KPI strip */
        .ids-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin: 10px 0 16px 0;
        }
        @media (max-width: 960px) {
            .ids-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .ids-kpi-card {
            background: #FFFDF8;
            border: 1px solid #E5DCCB;
            border-top-width: 3px;
            border-radius: 15px;
            padding: 14px 16px 13px 16px;
            box-shadow: 0 3px 14px rgba(68, 52, 34, 0.045);
        }
        .ids-kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7A6D5E;
            margin-bottom: 5px;
        }
        .ids-kpi-value {
            font-size: 1.52rem;
            font-weight: 750;
            color: #2B241D;
            line-height: 1.15;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-variant-numeric: tabular-nums;
        }
        .ids-kpi-sub {
            margin-top: 5px;
            font-size: 0.76rem;
            color: #6E6254;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Warm porcelain chart & table panels */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFDF8 !important;
            border: 1px solid #E5DCCB !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 16px rgba(68, 52, 34, 0.048) !important;
        }
        .ids-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding-bottom: 8px;
            margin-bottom: 8px;
            border-bottom: 1px solid #EFE7D9;
        }
        .ids-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #2B241D;
        }
        .ids-card-tag {
            font-size: 0.72rem;
            font-weight: 600;
            color: #8C4A2F;
            background: #F6ECE4;
            border: 1px solid #E9D2C2;
            padding: 2px 9px;
            border-radius: 999px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        /* Warm cream buttons */
        .stButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #B85D3B !important;
            border-color: #B85D3B !important;
            color: #FFFDF8 !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #9F4C2E !important;
            border-color: #9F4C2E !important;
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFDF8 !important;
            border-color: #DFD4C0 !important;
            color: #2B241D !important;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: #F4EDE0 !important;
            border-color: #CBBBA0 !important;
        }

        /* Allow hover tooltips to escape card/column boundaries */
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stHorizontalBlock"],
        div[data-testid="stColumn"] {
            overflow: visible !important;
        }

        /* Interactive model abbreviation pill with hover detail card */
        .ids-hover-wrap {
            position: relative;
            display: inline-flex;
            align-items: center;
            z-index: 60;
        }
        .ids-hover-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #8C4A2F;
            background: #F6ECE4;
            border: 1px solid #E5CBB7;
            cursor: help;
            white-space: nowrap;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            transition: background 0.15s ease, border-color 0.15s ease;
        }
        .ids-hover-chip:hover {
            background: #EFE0D3;
            border-color: #B85D3B;
        }
        .ids-hover-card {
            visibility: hidden;
            opacity: 0;
            pointer-events: none;
            position: absolute;
            top: calc(100% + 8px);
            left: 0;
            width: 340px;
            max-width: 82vw;
            padding: 13px 15px;
            border-radius: 13px;
            background: #2B241D;
            color: #FAF6EE;
            border: 1px solid #594A3D;
            box-shadow: 0 12px 28px rgba(43, 36, 29, 0.28);
            z-index: 9999;
            text-align: left;
            transition: opacity 0.18s ease, transform 0.18s ease;
            transform: translateY(-4px);
            font-family: Inter, system-ui, sans-serif;
            line-height: 1.48;
        }
        .ids-hover-card-right {
            left: auto;
            right: 0;
        }
        .ids-hover-wrap:hover .ids-hover-card {
            visibility: visible;
            opacity: 1;
            transform: translateY(0);
        }
        .ids-hover-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #FFFDF8;
            margin-bottom: 4px;
        }
        .ids-hover-meta {
            font-size: 0.74rem;
            color: #E7B79C;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            margin-bottom: 6px;
        }
        .ids-hover-desc {
            font-size: 0.77rem;
            color: #E6DDD0;
        }

        .ids-info-box {
            background: #F8F3E8;
            border: 1px solid #E5DCCB;
            border-radius: 11px;
            padding: 11px 13px;
            font-size: 0.81rem;
            line-height: 1.55;
            color: #3A3026;
            margin-bottom: 10px;
        }
        .ids-info-box code {
            background: #EFE6D5;
            color: #8C4A2F;
            padding: 1px 5px;
            border-radius: 4px;
        }
        .ids-model-note {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            background: #FFFDF8;
            border: 1px solid #E5DCCB;
            border-left: 4px solid #B85D3B;
            border-radius: 12px;
            padding: 10px 15px;
            margin: 6px 0 10px 0;
            box-shadow: 0 2px 10px rgba(68, 52, 34, 0.04);
        }
        .ids-model-note-code {
            font-size: 0.75rem;
            font-weight: 700;
            color: #8C4A2F;
            background: #F6ECE4;
            border: 1px solid #E9D2C2;
            padding: 3px 9px;
            border-radius: 999px;
            white-space: nowrap;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        .ids-model-note-body {
            font-size: 0.82rem;
            color: #3A3026;
            line-height: 1.45;
        }
        .ids-model-note-title {
            font-weight: 700;
            color: #2B241D;
        }
        .ids-model-note-desc {
            color: #5E5245;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_model_summary_strip(short_code: str, full_title: str, description: str) -> None:
    """Render a compact warm-cream description strip directly above a model's results."""
    st.html(
        f'<div class="ids-model-note">'
        f'<span class="ids-model-note-code">{escape(short_code)}</span>'
        f'<div class="ids-model-note-body">'
        f'<span class="ids-model-note-title">{escape(full_title)}</span> — '
        f'<span class="ids-model-note-desc">{escape(description)}</span>'
        f'</div></div>'
    )


def _card_head(title: str, tag: str) -> None:
    st.html(
        f'<div class="ids-card-head">'
        f'<span class="ids-card-title">{escape(title)}</span>'
        f'<span class="ids-card-tag">{escape(tag)}</span>'
        f'</div>'
    )


def _render_model_hover_badge(
    short_label: str,
    *,
    full_title: str,
    meta_line: str,
    description: str,
    align_right: bool = False,
) -> None:
    """Render an abbreviated model pill that opens a rich detail card on hover."""
    right_cls = " ids-hover-card-right" if align_right else ""
    plain_title = f"{full_title} | {meta_line} | {description}"
    st.html(
        f'<div class="ids-hover-wrap" title="{escape(plain_title)}">'
        f'<span class="ids-hover-chip">{escape(short_label)} ⓘ</span>'
        f'<div class="ids-hover-card{right_cls}">'
        f'<div class="ids-hover-title">{escape(full_title)}</div>'
        f'<div class="ids-hover-meta">{escape(meta_line)}</div>'
        f'<div class="ids-hover-desc">{escape(description)}</div>'
        f'</div></div>'
    )


def _render_kpi_grid(cards: list[tuple[str, str, str, str]]) -> None:
    parts = [
        f'<div class="ids-kpi-card" style="border-top-color:{color};">'
        f'<div class="ids-kpi-label">{escape(label)}</div>'
        f'<div class="ids-kpi-value">{escape(val)}</div>'
        f'<div class="ids-kpi-sub">{escape(sub)}</div>'
        f'</div>'
        for label, val, sub, color in cards
    ]
    st.html(f'<div class="ids-kpi-grid">{"".join(parts)}</div>')


def _get_service(db_path: str, artifacts_root: str, experiments_root: str) -> DashboardService:
    cache_key = (db_path, artifacts_root, experiments_root)
    if st.session_state.get("_svc_key") != cache_key or "_svc_obj" not in st.session_state:
        st.session_state["_svc_key"] = cache_key
        st.session_state["_svc_obj"] = DashboardService(
            db_path=Path(db_path),
            artifacts_root=Path(artifacts_root),
            experiments_root=Path(experiments_root),
        )
    return st.session_state["_svc_obj"]


def _init_paths_state() -> tuple[str, str, str]:
    st.session_state.setdefault("cfg_db_path", "artifacts/telemetry/ids.sqlite3")
    st.session_state.setdefault("cfg_artifacts", "artifacts")
    st.session_state.setdefault("cfg_experiments", "experiments")
    return (
        str(st.session_state["cfg_db_path"]),
        str(st.session_state["cfg_artifacts"]),
        str(st.session_state["cfg_experiments"]),
    )


def _render_system_popover(
    service: DashboardService,
    reg: dict[str, Any],
    registered_bundles: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    db_path_str: str,
    artifacts_str: str,
    experiments_str: str,
) -> None:
    """Compact system/M10/M08 popover tucked on the right edge of the top navbar."""
    with st.popover("⚙ Sistem", width="stretch"):
        st.caption("Aktif Model Paketi (M10)")
        if reg.get("has_active_bundle"):
            st.html(
                f'<div class="ids-info-box">'
                f'<b>Bundle:</b> <code>{escape(str(reg["active_bundle_id"]))}</code><br/>'
                f'<b>Kısaltma:</b> <code>{escape(short_bundle_label(str(reg["active_bundle_id"])))}</code> · '
                f'<b>τ:</b> <code>{float(reg.get("threshold") or 0.0):.5f}</code>'
                f'</div>'
            )
            others = [b["bundle_id"] for b in registered_bundles if b["bundle_id"] != reg["active_bundle_id"]]
            if others:
                tgt = st.selectbox(
                    "Paket Değiştir",
                    others,
                    format_func=lambda b: f"{short_bundle_label(b)} ({b})",
                    key="sys_switch_b",
                )
                if st.button("Aktifleştir", type="primary", width="stretch", key="sys_act_btn"):
                    try:
                        act = service.activate_bundle(tgt)
                        st.success(f"Aktif: `{act['active_bundle_id']}`")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
            if reg.get("can_rollback") and st.button("↩ Önceki Pakete Geri Al", width="stretch", key="sys_rb_btn"):
                try:
                    rb = service.rollback_active_bundle(run_id=st.session_state.get("selected_run_id"))
                    st.success(f"Geri alındı: `{rb['active_bundle_id']}`")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        res = service.get_system_resources()
        g1, g2 = st.columns(2)
        with g1:
            st.html(
                render_circular_gauge_svg(
                    label="CPU",
                    value_pct=res["cpu_percent"],
                    value_text=f"%{res['cpu_percent']:.0f}",
                    subtext="YÜK",
                    color=PALETTE["accent"],
                    size=86,
                )
            )
        with g2:
            st.html(
                render_circular_gauge_svg(
                    label="RAM",
                    value_pct=res["ram_percent"],
                    value_text=f"%{res['ram_percent']:.0f}",
                    subtext=f"{res['ram_used_gb']:.1f}GB",
                    color=PALETTE["safe"],
                    size=86,
                )
            )

        if runs:
            st.divider()
            exp_run = st.selectbox("Dışa Aktar (M08)", [r["run_id"] for r in runs], key="sys_exp_run")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("CSV", width="stretch", key="sys_csv_btn"):
                    out_csv = Path("results/exports") / f"{exp_run}_anomalies.csv"
                    n = service.export_csv(out_csv, run_id=exp_run, decision="anomaly")
                    st.success(f"{n:,} kayıt kaydedildi")
            with c2:
                if st.button("JSON", width="stretch", key="sys_json_btn"):
                    out_json = Path("results/exports") / f"{exp_run}_report.json"
                    service.export_json(out_json, run_id=exp_run, anomalies_only=True)
                    st.success("JSON kaydedildi")

        st.divider()
        new_db = st.text_input("SQLite WAL", value=db_path_str, key="sys_db_in")
        new_art = st.text_input("Artifacts", value=artifacts_str, key="sys_art_in")
        new_exp = st.text_input("Experiments", value=experiments_str, key="sys_exp_in")
        if st.button("Yolları Uygula", width="stretch", key="sys_paths_btn"):
            st.session_state["cfg_db_path"] = new_db
            st.session_state["cfg_artifacts"] = new_art
            st.session_state["cfg_experiments"] = new_exp
            st.rerun()


def _render_panel_1_anomalies(benchmarks: dict[str, Any]) -> None:
    """PANEL 1: Veri setinde en son modelimizde yakalanan anomali sayısı ve sade dairesel grafikler."""
    model_entries: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
    for study in benchmarks.get("studies") or []:
        for m in study["models"]:
            if m["is_latest"] or study["study_id"] == "cicids2017_fpr":
                short_lbl = m["short_name"]
                if short_lbl in model_entries:
                    short_lbl = f"{short_lbl} ({m['dataset']})"
                hover_info = {
                    "short": short_lbl,
                    "title": m["name"],
                    "meta": (
                        f"{m['dataset']} · {m['total_records']:,} bağlantı incelendi · "
                        f"Saldırı yakalama %{m['recall_pct']:.1f} · Yanlış alarm %{m['fpr_pct']:.2f}"
                    ),
                    "desc": m.get("description") or m["name"],
                }
                model_entries[short_lbl] = (m, hover_info)

    if not model_entries:
        st.info("Görüntülenecek model sonucu bulunamadı.")
        return

    # Clean 1-row toolbar: Model selector + Hover detail badge (all live streaming lives in Panel 4)
    sel_col, badge_col, _ = st.columns([3.8, 3.2, 3.0], vertical_alignment="center")
    with sel_col:
        chosen_model_lbl = st.selectbox(
            "Model Seçimi",
            list(model_entries.keys()),
            index=0,
            key="p1_model_selector",
            label_visibility="collapsed",
        )
    m, hover_info = model_entries[chosen_model_lbl]
    with badge_col:
        _render_model_hover_badge(
            hover_info["short"],
            full_title=hover_info["title"],
            meta_line=hover_info["meta"],
            description=hover_info["desc"],
        )

    # Plain-Turkish description right above the model's results
    _render_model_summary_strip(
        hover_info["short"],
        hover_info["title"],
        hover_info["desc"],
    )

    _render_kpi_grid(
        [
            (
                "Yakalanan Anomali (Toplam Alarm)",
                f"{m['total_anomalies_flagged']:,}",
                f"{m['dataset']} · {m['total_records']:,} bağlantı içinde",
                PALETTE["red"],
            ),
            (
                "Doğru Yakalanan Saldırı",
                f"{m['tp']:,} / {m['attack_records']:,}",
                f"Yakalama oranı: %{m['recall_pct']:.2f} · Kaçan: {m['fn']:,}",
                PALETTE["safe"],
            ),
            (
                "Yanlış Alarm (False Positive)",
                f"{m['fp']:,}",
                f"Oran: %{m['fpr_pct']:.2f} · Sakin gün: {m['pzt_fp']:,} (%{m['pzt_fpr_pct']:.2f})",
                PALETTE["orange"],
            ),
            (
                "Genel Başarı Puanı (F1)",
                f"{m['f1_score']:.4f}",
                f"Kesinlik: %{m['precision_pct']:.2f} · Ayrım gücü: {m['roc_auc']:.4f}",
                PALETTE["accent"],
            ),
        ]
    )

    # 2 Spacious Circular Charts side-by-side
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            _card_head("Yakalanan Anomali Katmanları", f"{m['total_anomalies_flagged']:,} Alarm")
            st.altair_chart(
                build_alarm_tier_donut_chart(
                    m["tier_breakdown"],
                    total_flagged=m["total_anomalies_flagged"],
                    height=310,
                ),
                width="stretch",
                theme=None,
            )
    with d2:
        with st.container(border=True):
            hdr_c, tog_c = st.columns([6, 4], vertical_alignment="center")
            with hdr_c:
                st.html(
                    '<div style="font-size:0.96rem;font-weight:700;color:#2B241D;">Saldırı Yakalama Dağılımı</div>'
                )
            with tog_c:
                atk_mode = (
                    st.segmented_control(
                        "Dağılım",
                        options=["Saldırı Türü", "TP / FP"],
                        default="Saldırı Türü",
                        key="p1_atk_donut_mode",
                        label_visibility="collapsed",
                    )
                    or "Saldırı Türü"
                )
            st.altair_chart(
                build_attack_detection_donut_chart(
                    m["attack_types"],
                    tp_total=m["tp"],
                    fn_total=m["fn"],
                    fp_total=m["fp"],
                    mode="tp_fp" if atk_mode == "TP / FP" else "attack_types",
                    height=310,
                ),
                width="stretch",
                theme=None,
            )


def _render_panel_2_metrics_tables(benchmarks: dict[str, Any]) -> None:
    """PANEL 2: False Positive (FP/FPR) ve tüm diğer performans değerlerinin olduğu tablolar."""
    studies = benchmarks.get("studies") or []
    if not studies:
        st.info("`experiments/reports/` altında değerlendirme metrik JSON dosyası bulunamadı.")
        return

    s_col, m_col, h_col = st.columns([4.6, 2.8, 2.6], vertical_alignment="center")
    with s_col:
        study_map = {s["label"]: s for s in studies}
        chosen_study_lbl = st.selectbox(
            "Değerlendirme Çalışması / Veri Seti",
            list(study_map.keys()),
            index=0,
            key="p2_study_sel",
            label_visibility="collapsed",
        )
        study = study_map[chosen_study_lbl]

    models = study["models"]
    with m_col:
        model_map = {m["short_name"]: m for m in models}
        chosen_detail_lbl = st.selectbox(
            "Detay Tablosu İçin Model",
            list(model_map.keys()),
            index=0,
            key="p2_model_detail_sel",
            label_visibility="collapsed",
        )
        detail_m = model_map[chosen_detail_lbl]
    with h_col:
        _render_model_hover_badge(
            detail_m["short_name"],
            full_title=detail_m["name"],
            meta_line=(
                f"{detail_m['dataset']} · Saldırı yakalama %{detail_m['recall_pct']:.1f} · "
                f"Yanlış alarm %{detail_m['fpr_pct']:.2f}"
            ),
            description=detail_m.get("description") or detail_m["name"],
            align_right=True,
        )

    # Plain-Turkish explanation of table metrics for non-technical readers
    st.html(
        '<div class="ids-model-note" style="border-left-color:#2E7D6B;">'
        '<span class="ids-model-note-code" style="color:#236153;background:#E8F3F0;border-color:#C7E0D9;">Okuma Rehberi</span>'
        '<div class="ids-model-note-body">'
        '<span class="ids-model-note-desc">'
        '<b>Doğru Tespit (TP):</b> Gerçek saldırıyı yakalama · '
        '<b>Yanlış Alarm (FP):</b> Normal trafiği hatalı olarak saldırı sanma · '
        '<b>Kaçırılan (FN):</b> Gözden kaçan saldırı · '
        '<b>Yakalama % (Recall):</b> Tüm saldırıların yüzde kaçının yakalandığı · '
        '<b>Denge Skoru (F1):</b> Saldırı yakalama ile yanlış alarmı az tutma arasındaki genel başarı puanı (1’e yakın olması daha iyidir).'
        '</span></div></div>'
    )

    # ------------------------------------------------------------------
    # Main Table: False Positive & All Evaluation Metrics across models
    # ------------------------------------------------------------------
    with st.container(border=True):
        _card_head("Yanlış Alarm (False Positive) ve Tüm Başarı Değerleri Tablosu", study["dataset"])
        rows = []
        for m in models:
            rows.append(
                {
                    "Model Adı": m["short_name"],
                    "Yakalanan Anomali": m["total_anomalies_flagged"],
                    "Sakin Gün Yanlış Alarm (Pzt FP)": m["pzt_fp"],
                    "Pzt Yanlış Alarm (%)": m["pzt_fpr_pct"],
                    "Saldırı Günü Yanlış Alarm (FP)": m["fp"],
                    "Yanlış Alarm Oranı (FPR %)": m["fpr_pct"],
                    "Doğru Tespit (TP)": m["tp"],
                    "Kaçırılan (FN)": m["fn"],
                    "Doğru Normal (TN)": m["tn"],
                    "Yakalama (Recall %)": m["recall_pct"],
                    "Kesinlik (Precision %)": m["precision_pct"],
                    "Genel Denge (F1)": m["f1_score"],
                    "Ayrım Gücü (ROC-AUC)": m["roc_auc"],
                    "Genel Doğruluk (%)": m["accuracy_pct"],
                }
            )
        df_main = pd.DataFrame(rows)
        st.dataframe(
            df_main,
            width="stretch",
            hide_index=True,
            height=min(430, 44 * len(rows) + 46),
            column_config={
                "Model Adı": st.column_config.TextColumn(width="medium"),
                "Yakalanan Anomali": st.column_config.NumberColumn(format="%d"),
                "Sakin Gün Yanlış Alarm (Pzt FP)": st.column_config.NumberColumn(format="%d"),
                "Pzt Yanlış Alarm (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Saldırı Günü Yanlış Alarm (FP)": st.column_config.NumberColumn(format="%d"),
                "Yanlış Alarm Oranı (FPR %)": st.column_config.NumberColumn(format="%.2f%%"),
                "Doğru Tespit (TP)": st.column_config.NumberColumn(format="%d"),
                "Kaçırılan (FN)": st.column_config.NumberColumn(format="%d"),
                "Doğru Normal (TN)": st.column_config.NumberColumn(format="%d"),
                "Yakalama (Recall %)": st.column_config.ProgressColumn(min_value=0.0, max_value=100.0, format="%.2f%%"),
                "Kesinlik (Precision %)": st.column_config.NumberColumn(format="%.2f%%"),
                "Genel Denge (F1)": st.column_config.NumberColumn(format="%.4f"),
                "Ayrım Gücü (ROC-AUC)": st.column_config.NumberColumn(format="%.4f"),
                "Genel Doğruluk (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    st.html('<div style="height:8px;"></div>')
    _render_model_summary_strip(
        detail_m["short_name"],
        detail_m["name"],
        (
            f"{detail_m.get('description') or detail_m['name']} "
            f"Bu testte {detail_m['attack_records']:,} gerçek saldırıdan {detail_m['tp']:,} tanesini yakaladı "
            f"(%{detail_m['recall_pct']:.1f}) ve {detail_m['fp']:,} yanlış alarm verdi (%{detail_m['fpr_pct']:.2f})."
        ),
    )

    # ------------------------------------------------------------------
    # Secondary Detail Tables (2 clean side-by-side cards for selected model)
    # ------------------------------------------------------------------
    t_left, t_right = st.columns(2, gap="medium")
    with t_left:
        with st.container(border=True):
            _card_head("Alarm Katmanı Bazında TP & FP Kırılımı", detail_m["short_name"])
            if detail_m["tier_breakdown"]:
                df_tiers = pd.DataFrame(
                    [
                        {
                            "Katman": t["tier"],
                            "Toplam Akış": t["total"],
                            "Doğru Saldırı (TP)": t["tp"],
                            "Yanlış Alarm (FP)": t["fp"],
                            "FP Oranı (%)": t["fp_share_pct"],
                        }
                        for t in detail_m["tier_breakdown"]
                    ]
                )
                st.dataframe(
                    df_tiers,
                    width="stretch",
                    hide_index=True,
                    height=225,
                    column_config={
                        "Toplam Akış": st.column_config.NumberColumn(format="%d"),
                        "Doğru Saldırı (TP)": st.column_config.NumberColumn(format="%d"),
                        "Yanlış Alarm (FP)": st.column_config.NumberColumn(format="%d"),
                        "FP Oranı (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )
            else:
                st.info("Bu model için katman kırılımı kaydedilmemiş.")

    with t_right:
        with st.container(border=True):
            _card_head("Saldırı Türü Yakalama & Eşik Tablosu", f"TP {detail_m['tp']:,} · FP {detail_m['fp']:,}")
            if detail_m["attack_types"]:
                df_atk = pd.DataFrame(
                    [
                        {
                            "Saldırı Türü": a["attack_type"],
                            "Toplam": a["total"],
                            "Yakalanan": a["detected"],
                            "Kaçırılan": a["missed"],
                            "Yakalama (%)": a["detection_rate_pct"],
                        }
                        for a in detail_m["attack_types"]
                    ]
                )
                st.dataframe(
                    df_atk,
                    width="stretch",
                    hide_index=True,
                    height=min(225, 42 * len(df_atk) + 46),
                    column_config={
                        "Toplam": st.column_config.NumberColumn(format="%d"),
                        "Yakalanan": st.column_config.NumberColumn(format="%d"),
                        "Kaçırılan": st.column_config.NumberColumn(format="%d"),
                        "Yakalama (%)": st.column_config.ProgressColumn(
                            min_value=0.0, max_value=100.0, format="%.2f%%"
                        ),
                    },
                )
            if detail_m.get("thresholds"):
                thr_obj = detail_m["thresholds"]
                if isinstance(thr_obj, dict) and "TCP" in thr_obj:
                    df_thr = pd.DataFrame(
                        [
                            {
                                "Bağlantı Türü": proto,
                                "Sarı Sınır": round(float(vals.get("tau_low", 0.0)), 5),
                                "Turuncu Sınır": round(float(vals.get("tau_mid", 0.0)), 5),
                                "Kırmızı Sınır": round(float(vals.get("tau_high", 0.0)), 5),
                            }
                            for proto, vals in thr_obj.items()
                            if isinstance(vals, dict)
                        ]
                    )
                    st.dataframe(df_thr, width="stretch", hide_index=True, height=145)
                elif isinstance(thr_obj, dict):
                    df_thr = pd.DataFrame(
                        [
                            {
                                "Sarı Sınır": round(float(thr_obj.get("tau_low", 0.0)), 5),
                                "Turuncu Sınır": round(float(thr_obj.get("tau_mid", 0.0)), 5),
                                "Kırmızı Sınır": round(float(thr_obj.get("tau_high", 0.0)), 5),
                            }
                        ]
                    )
                    st.dataframe(df_thr, width="stretch", hide_index=True, height=78)


def _render_panel_3_xai(service: DashboardService, runs: list[dict[str, Any]]) -> None:
    """PANEL 3: Integrated Gradients (M07) XAI açıklamaları."""
    if not runs:
        st.info("XAI açıklamaları için SQLite veritabanında kayıtlı bir koşu bulunamadı.")
        return

    c_run, c_mod, c_badge, c_view = st.columns([2.3, 2.2, 1.9, 3.6], vertical_alignment="center")
    with c_run:
        run_map = {f"{r['run_id']} ({r['explanation_count']} XAI)": r["run_id"] for r in runs}
        chosen_run_lbl = st.selectbox(
            "Koşu", list(run_map.keys()), key="p3_xai_run", label_visibility="collapsed"
        )
        selected_run_id = run_map[chosen_run_lbl]
        st.session_state["selected_run_id"] = selected_run_id

    with c_mod:
        run_models = service.get_run_models(selected_run_id)
        mod_opts: dict[str, tuple[str | None, dict[str, Any] | None]] = {"Tüm Modeller": (None, None)}
        for rm in run_models:
            word_lbl = short_bundle_label(rm["bundle_id"])
            mod_opts[f"{word_lbl} ({rm['anomaly_count']} alarm)"] = (rm["bundle_id"], rm)
        chosen_mod_lbl = st.selectbox(
            "Model", list(mod_opts.keys()), key="p3_xai_mod", label_visibility="collapsed"
        )
        bundle_filter, rm_info = mod_opts[chosen_mod_lbl]

    with c_badge:
        if rm_info is not None:
            word_lbl = short_bundle_label(rm_info["bundle_id"])
            _render_model_hover_badge(
                word_lbl,
                full_title=word_lbl,
                meta_line=f"{rm_info['total_count']:,} bağlantı incelendi · {rm_info['anomaly_count']:,} alarm",
                description="Bu aşamada aktif olan yapay zeka sürümünün verdiği alarmların nedenlerini gösterir. Kırmızı çubuklar şüpheyi artıran, yeşil çubuklar normal gösteren özelliklerdir.",
            )
        else:
            _render_model_hover_badge(
                "Tüm Modeller",
                full_title="Tüm Aktif Sürümler Birlikte",
                meta_line=f"{len(run_models)} farklı model aşaması · Alarm Neden Analizi",
                description="Sistemin bir bağlantıya neden alarm verdiğini sade grafikle gösterir. Kırmızı çubuklar alarmı tetikleyen davranışları, yeşil çubuklar normal davranışları anlatır.",
            )

    with c_view:
        xai_mode = (
            st.segmented_control(
                "XAI Modu",
                options=["Tekil Anomali Açıklaması", "Model Geneli Özellik Etkisi"],
                default="Tekil Anomali Açıklaması",
                key="p3_xai_mode",
                label_visibility="collapsed",
            )
            or "Tekil Anomali Açıklaması"
        )

    if rm_info is not None:
        word_lbl = short_bundle_label(rm_info["bundle_id"])
        _render_model_summary_strip(
            word_lbl,
            f"{word_lbl} · Alarm Nedenleri (XAI)",
            (
                f"Bu model {rm_info['total_count']:,} ağ bağlantısını inceledi ve {rm_info['anomaly_count']:,} tanesine "
                f"(%{rm_info['anomaly_rate_pct']:.2f}) şüpheli alarmı verdi. Alttaki grafikte kırmızı çubuklar alarmı tetikleyen "
                f"şüpheli davranışları, yeşil çubuklar ise normal trafik göstergelerini anlatır."
            ),
        )
    else:
        _render_model_summary_strip(
            "Tüm Modeller",
            "Yapay Zeka Neden Alarm Verdi? (XAI Açıklamaları)",
            (
                f"Bu ekranda {len(run_models)} model aşamasının hangi ağ özelliklerine bakarak alarm ürettiği gösterilir. "
                f"Kırmızı çubuklar bağlantıyı şüpheli yapan nedenleri, yeşil çubuklar normal görünmesini sağlayan etkenleri gösterir."
            ),
        )

    anomalies = service.get_detections(
        selected_run_id,
        decision="anomaly",
        bundle_id=bundle_filter,
        with_explanation_only=(xai_mode == "Tekil Anomali Açıklaması"),
        limit=250,
    )

    left_p, right_p = st.columns([6.4, 5.6], gap="medium")
    with left_p:
        with st.container(border=True):
            if xai_mode == "Model Geneli Özellik Etkisi":
                agg = service.get_model_xai_summary(selected_run_id, bundle_id=bundle_filter, top_k=10)
                _card_head("Model Geneli Integrated Gradients Katkısı", f"{agg['explanation_count']} Açıklama")
                if agg["features"]:
                    st.altair_chart(
                        build_xai_diverging_bar_chart(
                            [(f["feature"], float(f["mean_contribution"])) for f in agg["features"]],
                            height=380,
                        ),
                        width="stretch",
                        theme=None,
                    )
                else:
                    st.info("Bu filtrede tamamlanmış XAI açıklaması bulunamadı.")
            else:
                if not anomalies:
                    st.success("Seçili filtrede XAI açıklamalı anomali kaydı yok.")
                else:
                    df_a = pd.DataFrame(anomalies).sort_values("score", ascending=False).reset_index(drop=True)
                    chosen_id = st.selectbox(
                        "Açıklaması Görüntülenecek Anomali (en yüksek skordan sıralı)",
                        df_a["result_id"].tolist(),
                        format_func=lambda rid: (
                            f"{rid} · skor={df_a.loc[df_a['result_id']==rid, 'score'].iloc[0]:.5f} "
                            f"({short_bundle_label(str(df_a.loc[df_a['result_id']==rid, 'bundle_id'].iloc[0]), 18)})"
                        ),
                        key="p3_chosen_anom",
                    )
                    detail = service.get_anomaly_explanation(chosen_id)
                    if detail and detail["explanation"] is not None:
                        exp_info = detail["explanation"]
                        det_info = detail["detection"]
                        _card_head(
                            f"Integrated Gradients · {det_info['record_id']}",
                            f"{exp_info['duration_ms']:.2f} ms",
                        )
                        st.caption(
                            f"Model: `{exp_info['model_id']}` · Bundle: `{det_info['bundle_id']}` · "
                            f"Skor: `{det_info['score']:.6f}` / Eşik: `{det_info['threshold']:.6f}`"
                        )
                        st.altair_chart(
                            build_xai_diverging_bar_chart(exp_info["top_features"], height=330),
                            width="stretch",
                            theme=None,
                        )
                        with st.expander("Ham Özellik Katkıları (JSON)"):
                            st.json(exp_info["raw_contributions"])
                    else:
                        st.warning("Bu anomali için M07 açıklaması kaydedilmemiş.")

    with right_p:
        with st.container(border=True):
            _card_head("Anomali Kayıtları", f"{len(anomalies)} Kayıt")
            if anomalies:
                df_tbl = pd.DataFrame(anomalies).sort_values("score", ascending=False).reset_index(drop=True)
                st.dataframe(
                    df_tbl[["record_id", "bundle_id", "score", "threshold", "latency_ms"]],
                    width="stretch",
                    hide_index=True,
                    height=430,
                    column_config={
                        "record_id": st.column_config.TextColumn("Kayıt ID"),
                        "bundle_id": st.column_config.TextColumn("Model / Bundle"),
                        "score": st.column_config.NumberColumn("Skor (MSE)", format="%.5f"),
                        "threshold": st.column_config.NumberColumn("Eşik (τ)", format="%.5f"),
                        "latency_ms": st.column_config.NumberColumn("Gecikme (ms)", format="%.4f"),
                    },
                )
            else:
                st.info("Görüntülenecek anomali kaydı yok.")


def _render_panel_4_adaptive_thresholds(service: DashboardService) -> None:
    """PANEL 4: Adaptif eşik ve Yeşil/Sarı/Turuncu/Kırmızı alarm bölgelerinin uyumu."""
    data = service.get_adaptive_threshold_profiles()
    profiles = data.get("profiles") or []
    if not profiles:
        st.info("`experiments/reports/adaptive_tiered_thresholds/metrics.json` dosyası bulunamadı.")
        return

    p_col, b_col, d_col = st.columns([3.4, 2.8, 3.8], vertical_alignment="center")
    prof_map = {p["short_name"]: p for p in profiles}
    with p_col:
        chosen_p_lbl = st.selectbox(
            "Adaptif Profil",
            list(prof_map.keys()),
            index=0,
            key="p4_adapt_profile",
            label_visibility="collapsed",
        )
        prof = prof_map[chosen_p_lbl]

    splits = prof["splits"]
    day_opts = {
        "Salı · Saldırılı Gün": "reference_validation",
        "Pazartesi · Sakin Gün": "previous_distribution_test",
    }
    available_days = {k: v for k, v in day_opts.items() if v in splits}
    with d_col:
        chosen_day_lbl = (
            st.segmented_control(
                "Gün",
                options=list(available_days.keys()),
                default=list(available_days.keys())[0],
                key="p4_adapt_day",
                label_visibility="collapsed",
            )
            or list(available_days.keys())[0]
        )
        sp = splits[available_days[chosen_day_lbl]]

    with b_col:
        mode_tag = "Kendini Güncelleyen Eşik" if prof["is_adaptive"] else "Sabit Karşılaştırma Eşiği"
        _render_model_hover_badge(
            prof["short_name"],
            full_title=prof["name"],
            meta_line=f"{mode_tag} · {sp['tiered_updates']} sınır güncellemesi · {sp['burst_freezes']} saldırı kilidi",
            description=prof["description"],
        )

    _render_model_summary_strip(
        prof["short_name"],
        prof["name"],
        (
            f"{prof['description']} "
            f"Seçili günde ({sp['label']}) sınırlar {sp['tiered_updates']} kez otomatik uyarlandı; "
            f"saldırı patlaması algılandığında {sp['burst_freezes']} kez kilitlenerek yanlış uyum önlendi."
        ),
    )

    # 4 Colored Alarm Zone Cards: Yeşil / Sarı / Turuncu / Kırmızı
    it = sp["initial_thresholds"]
    ft = sp["final_thresholds"]
    zc = sp["zone_counts"]

    def _pct_str(old_v: float, new_v: float) -> str:
        if old_v <= 0:
            return "%0.0"
        diff = ((new_v - old_v) / old_v) * 100.0
        return f"{diff:+.1f}%"

    _render_kpi_grid(
        [
            (
                "Yeşil · Güvenli Alan",
                f"< {ft['tau_low']:.5f}",
                f"Başlangıç < {it['tau_low']:.5f} ({_pct_str(it['tau_low'], ft['tau_low'])}) · {zc['green']:,} normal bağlantı",
                PALETTE["safe"],
            ),
            (
                "Sarı · Dikkat Bölgesi",
                f"{ft['tau_low']:.5f} – {ft['tau_mid']:.5f}",
                f"Yoğun dalgada onay · {zc['yellow']:,} alarm · Adım ±%8 · Bant 0.7×–1.3×",
                PALETTE["yellow"],
            ),
            (
                "Turuncu · Yüksek Risk",
                f"{ft['tau_mid']:.5f} – {ft['tau_high']:.5f}",
                f"Kaynak/DDoS serisi · {zc['orange']:,} alarm · Adım ±%10 · Bant 0.6×–1.6×",
                PALETTE["orange"],
            ),
            (
                "Kırmızı · Kritik Alarm",
                f"≥ {ft['tau_high']:.5f}",
                f"Başlangıç {it['tau_high']:.5f} ({_pct_str(it['tau_high'], ft['tau_high'])}) · {zc['red']:,} anında alarm · 0.6×–1.8×",
                PALETTE["red"],
            ),
        ]
    )

    # Main Visual: Interactive Evolution of Adaptive Alarm Zones
    with st.container(border=True):
        hc1, hc2 = st.columns([5.5, 4.5], vertical_alignment="center")
        with hc1:
            st.html(
                '<div style="font-size:0.96rem;font-weight:700;color:#2B241D;">'
                'Alarm Sınırlarının Zaman İçinde Kendini Güncellemesi</div>'
            )
        with hc2:
            chart_mode_lbl = (
                st.segmented_control(
                    "Görünüm",
                    options=["Göreceli Değişim (%)", "Renkli Alarm Bölgeleri"],
                    default="Göreceli Değişim (%)",
                    key="p4_chart_mode",
                    label_visibility="collapsed",
                )
                or "Göreceli Değişim (%)"
            )

        st.altair_chart(
            build_adaptive_threshold_evolution_chart(
                sp["history"],
                total_records=sp["total_records"],
                view_mode="color_zones" if chart_mode_lbl == "Renkli Alarm Bölgeleri" else "relative_pct",
                height=340,
            ),
            width="stretch",
            theme=None,
        )

    st.html('<div style="height:10px;"></div>')

    # Bottom 2 Clean Cards: Plain-Turkish Safety Locks + Step-by-Step History Table
    c_left, c_right = st.columns([5, 7], gap="medium")
    with c_left:
        with st.container(border=True):
            _card_head("Sınırlar Nasıl Güvenli Şekilde Esner?", "3 Koruma Kuralı")
            st.html(
                f'<div class="ids-info-box">'
                f'<b>1. Saldırı Anında Otomatik Dondurma ({sp["burst_freezes"]} kez devreye girdi):</b><br/>'
                f'Yoğun saldırı patlaması tespit edildiğinde sınır güncellemesi anında kilitlenir. '
                f'Böylece saldırganlar yapay olarak yüksek trafik gönderip alarm sınırlarını yukarı çekemez.'
                f'</div>'
                f'<div class="ids-info-box">'
                f'<b>2. Renk Bazlı Güvenlik Bandı ({sp["tiered_updates"]} güncelleme):</b><br/>'
                f'Temiz trafik değiştiğinde her renk kendi güvenli aralığında yumuşakça kayar '
                f'(Sarı en fazla ±%8, Turuncu ve Kırmızı ±%10) ve <code>Yeşil &lt; Sarı &lt; Turuncu &lt; Kırmızı</code> '
                f'sırası hiçbir zaman bozulmaz.'
                f'</div>'
                f'<div class="ids-info-box" style="margin-bottom:0;">'
                f'<b>3. Eski Normal Trafiği Unutmama ({sp["activations"]} model yenileme):</b><br/>'
                f'Yeni bir trafik alışkanlığı öğrenilirken önceki normal davranış hafızası korunur; '
                f'böylece sakin trafik geri döndüğünde yanlış alarmlar patlamaz.'
                f'</div>'
            )

    with c_right:
        with st.container(border=True):
            _card_head("Adım Adım Sınır Güncelleme Geçmişi", f"{len(sp['history'])} Kayıt")
            df_hist = pd.DataFrame(
                [
                    {
                        "Adım": h["step"],
                        "Bağlantı Sırası": h["seq"],
                        "Güncelleme Nedeni": h["reason_tr"],
                        "Sarı Sınır": h["tau_low"],
                        "Turuncu Sınır": h["tau_mid"],
                        "Kırmızı Sınır": h["tau_high"],
                        "Kırmızı Değişim": f"{h['delta_high_pct']:+.1f}%",
                    }
                    for h in sp["history"]
                ]
            )
            st.dataframe(
                df_hist,
                width="stretch",
                hide_index=True,
                height=310,
                column_config={
                    "Bağlantı Sırası": st.column_config.NumberColumn(format="%d"),
                    "Sarı Sınır": st.column_config.NumberColumn(format="%.5f"),
                    "Turuncu Sınır": st.column_config.NumberColumn(format="%.5f"),
                    "Kırmızı Sınır": st.column_config.NumberColumn(format="%.5f"),
                },
            )


def main() -> None:
    st.set_page_config(
        page_title="Adaptive Zero-Day IDS",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_cream_css()

    db_path_str, artifacts_str, experiments_str = _init_paths_state()
    service = _get_service(db_path_str, artifacts_str, experiments_str)
    runs = service.list_runs()
    registered_bundles = service.list_registered_bundles()
    reg = service.get_bundle_registry_state()
    benchmarks = service.get_model_benchmarks()

    if st.session_state.get("left_nav_panel") not in _NAV_PANELS:
        st.session_state["left_nav_panel"] = _NAV_PANELS[0]

    # ------------------------------------------------------------------
    # LEFT SIDEBAR NAVBAR (Brand + 3 Panels + Compact System Popover)
    # ------------------------------------------------------------------
    with st.sidebar:
        latest_bm = benchmarks.get("latest_model")
        if latest_bm:
            nav_abbr = latest_bm["short_name"]
            nav_title = latest_bm["name"]
            nav_meta = f"{latest_bm['dataset']} · F1 {latest_bm['f1_score']:.4f} · FPR %{latest_bm['fpr_pct']:.2f}"
            nav_desc = latest_bm.get("description") or latest_bm["name"]
        else:
            ab_id = str(reg.get("active_bundle_id", "-"))
            nav_abbr = short_bundle_label(ab_id)
            nav_title = ab_id
            nav_meta = f"Model: {reg.get('model_id', '-')} · τ={float(reg.get('threshold') or 0.0):.5f}"
            nav_desc = f"Profil: {reg.get('feature_profile', '-')}"

        st.html(
            f'<div class="ids-side-brand">'
            f'<span class="ids-dot"></span>'
            f'<div>'
            f'<div style="font-size:0.98rem;font-weight:750;color:#2B241D;line-height:1.15;">Adaptive IDS</div>'
            f'<div class="ids-hover-wrap" style="margin-top:3px;" title="{escape(nav_title)} — {escape(nav_desc)}">'
            f'<span style="font-size:0.72rem;font-weight:700;color:#8C4A2F;cursor:help;'
            f'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">{escape(nav_abbr)} ⓘ</span>'
            f'<div class="ids-hover-card ids-hover-card-sidebar">'
            f'<div class="ids-hover-title">{escape(nav_title)}</div>'
            f'<div class="ids-hover-meta">{escape(nav_meta)}</div>'
            f'<div class="ids-hover-desc">{escape(nav_desc)}</div>'
            f'</div></div></div></div>'
        )

        st.html('<div class="ids-nav-section">Veri Modülleri</div>')
        nav_icons = {
            "1. Anomali Özeti": "◉  1. Anomali Özeti",
            "2. FP & Metrik Tabloları": "▦  2. FP & Metrik Tabloları",
            "3. XAI Açıklamaları": "✦  3. XAI Açıklamaları",
            "4. Adaptif Eşik & Alarm": "◈  4. Adaptif Eşik & Alarm",
        }
        current_panel = str(st.session_state["left_nav_panel"])
        for panel_name in _NAV_PANELS:
            is_active = current_panel == panel_name
            if st.button(
                nav_icons[panel_name],
                type="primary" if is_active else "secondary",
                width="stretch",
                key=f"nav_btn_{panel_name}",
            ):
                st.session_state["left_nav_panel"] = panel_name
                st.rerun()

        st.divider()
        _render_system_popover(
            service, reg, registered_bundles, runs, db_path_str, artifacts_str, experiments_str
        )

    active_panel = str(st.session_state["left_nav_panel"])

    # ------------------------------------------------------------------
    # Route to the 4 Clean Panels
    # ------------------------------------------------------------------
    if active_panel == "1. Anomali Özeti":
        _render_panel_1_anomalies(benchmarks)
    elif active_panel == "2. FP & Metrik Tabloları":
        _render_panel_2_metrics_tables(benchmarks)
    elif active_panel == "3. XAI Açıklamaları":
        _render_panel_3_xai(service, runs)
    else:
        _render_panel_4_adaptive_thresholds(service)


if __name__ == "__main__":
    main()
