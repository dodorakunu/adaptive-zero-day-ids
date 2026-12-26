"""Streamlit operator dashboard for Adaptive Zero-Day IDS (M09).

Run with:
    streamlit run src/ui/streamlit_app.py
"""

from pathlib import Path
import sys

# Ensure repository root is importable when launched via `streamlit run`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.ui.dashboard_service import DashboardService


def _render_xai_bar_chart(top_features: list[tuple[str, float]], title: str):
    names = [item[0] for item in reversed(top_features)]
    values = [item[1] for item in reversed(top_features)]
    colors = ["#e53e3e" if v >= 0 else "#3182ce" for v in values]

    fig, ax = plt.subplots(figsize=(7.5, max(2.8, 0.45 * len(names) + 1.0)), dpi=140)
    ax.barh(names, values, color=colors)
    ax.axvline(0.0, color="#4a5568", linewidth=0.9)
    ax.set_xlabel("Integrated Gradients Contribution (Δ MSE)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Adaptive Zero-Day IDS Dashboard (M09)",
        layout="wide",
    )
    st.title("Adaptive Zero-Day IDS — İzleme, XAI ve Adaptasyon Paneli")

    # ------------------------------------------------------------------
    # Sidebar: paths, active bundle, rollback, system resources
    # ------------------------------------------------------------------
    st.sidebar.header("Yapılandırma")
    db_path_str = st.sidebar.text_input("SQLite WAL Veritabanı", value="artifacts/telemetry/ids.sqlite3")
    artifacts_str = st.sidebar.text_input("Artifacts Klasörü", value="artifacts")
    experiments_str = st.sidebar.text_input("Experiments Klasörü", value="experiments")

    service = DashboardService(
        db_path=Path(db_path_str),
        artifacts_root=Path(artifacts_str),
        experiments_root=Path(experiments_str),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Aktif Paket (M10)")
    reg = service.get_bundle_registry_state()
    if reg.get("has_active_bundle"):
        st.sidebar.markdown(f"**Bundle:** `{reg['active_bundle_id']}`")
        if "model_id" in reg:
            st.sidebar.caption(
                f"Model: `{reg['model_id']}` · Profil: `{reg['feature_profile']}` "
                f"(`{reg['numeric_transform']}`) · d={reg['input_dim']}→{reg['latent_dim']}"
            )
            st.sidebar.caption(f"Eşik (τ): `{reg['threshold']:.6f}` · Geçmiş: `{len(reg['history'])}`")
            if reg.get("tiered_thresholds"):
                tt = reg["tiered_thresholds"]
                st.sidebar.caption(
                    f"3-Basamak (Kır/Tur/Sar): `{tt['tau_high']:.5f}` / `{tt['tau_mid']:.5f}` / `{tt['tau_low']:.5f}`"
                )
        if reg.get("can_rollback"):
            if st.sidebar.button("Önceki Pakete Geri Al (Rollback)", type="secondary"):
                try:
                    rb = service.rollback_active_bundle()
                    st.sidebar.success(f"Geri alındı: `{rb['active_bundle_id']}`")
                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"Rollback hatası: {exc}")
    else:
        st.sidebar.info("Kayıtlı aktif bundle bulunamadı.")

    st.sidebar.divider()
    st.sidebar.subheader("Sistem Kaynakları")
    res = service.get_system_resources()
    c1, c2 = st.sidebar.columns(2)
    c1.metric("CPU", f"%{res['cpu_percent']:.1f}")
    c2.metric("RAM", f"%{res['ram_percent']:.1f}")
    st.sidebar.caption(f"Süreç RSS: `{res['process_rss_mb']} MB` ({res['ram_used_gb']}/{res['ram_total_gb']} GB)")

    # ------------------------------------------------------------------
    # Run Selection
    # ------------------------------------------------------------------
    runs = service.list_runs()
    selected_run_id: str | None = None
    if runs:
        run_ids = [r["run_id"] for r in runs]
        selected_run_id = st.sidebar.selectbox("İzlenecek Koşu (Run ID)", run_ids)

    tab_overview, tab_xai, tab_adapt, tab_experiments = st.tabs(
        ["Genel Bakış", "Anomaliler & XAI (M07)", "Drift & Adaptasyon (M04/M05)", "Deney Raporları"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Overview & KPIs
    # ------------------------------------------------------------------
    with tab_overview:
        if not selected_run_id:
            st.info(
                "Henüz SQLite veritabanında koşu kaydı yok. "
                "`python -m scripts.run_adaptive_ids` ile bir akış çalıştırabilirsiniz."
            )
        else:
            overview = service.get_run_overview(selected_run_id)
            s = overview["summary"]
            r1c1, r1c2, r1c3 = st.columns(3)
            r1c1.metric("Toplam Kayıt", f"{s['total_detections']:,}")
            r1c2.metric("Anomali", f"{s['anomaly_count']:,}", f"%{s['anomaly_rate']*100:.2f}")
            r1c3.metric("Ort. Gecikme", f"{(s['mean_latency_ns'] or 0.0)/1e6:.4f} ms")

            r2c1, r2c2, r2c3 = st.columns(3)
            r2c1.metric("Concept Drift", f"{s['drift_count']}")
            r2c2.metric("Model Aktivasyonu", f"{s['updates_by_status'].get('activated', 0)}")
            r2c3.metric("XAI Açıklaması", f"{s['explanation_count']:,}")

            det_rows = service.get_detections(selected_run_id, limit=2000)
            if det_rows:
                df = pd.DataFrame(det_rows)
                st.subheader("Anomali Skoru ve Aktif Eşik Zaman Çizelgesi (İlk 2.000 Kayıt)")
                st.line_chart(df[["score", "threshold"]])

            st.subheader("Güvenli Dışa Aktarım (M08)")
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                if st.button("Anomalileri CSV Olarak Dışa Aktar"):
                    out_csv = Path("results/exports") / f"{selected_run_id}_anomalies.csv"
                    n = service.export_csv(out_csv, run_id=selected_run_id, decision="anomaly")
                    st.success(f"{n} kayıt güvenli CSV olarak kaydedildi: `{out_csv}`")
            with exp_col2:
                if st.button("Koşu Raporunu JSON Olarak Dışa Aktar"):
                    out_json = Path("results/exports") / f"{selected_run_id}_report.json"
                    service.export_json(out_json, run_id=selected_run_id, anomalies_only=True)
                    st.success(f"JSON raporu kaydedildi: `{out_json}`")

    # ------------------------------------------------------------------
    # Tab 2: Anomalies & Integrated Gradients XAI
    # ------------------------------------------------------------------
    with tab_xai:
        if not selected_run_id:
            st.info("Koşu seçilmedi.")
        else:
            only_with_xai = st.checkbox("Yalnızca XAI açıklaması olan anomalileri göster", value=True)
            anomalies = service.get_detections(
                selected_run_id,
                decision="anomaly",
                with_explanation_only=only_with_xai,
                limit=300,
            )
            if not anomalies:
                st.success("Seçili filtrede anomali kaydı bulunmuyor.")
            else:
                df_anom = pd.DataFrame(anomalies).sort_values("score", ascending=False).reset_index(drop=True)
                st.dataframe(df_anom, use_container_width=True, height=260)

                chosen_id = st.selectbox(
                    "XAI Açıklaması Görüntülenecek Anomali (en yüksek skordan sıralı)",
                    df_anom["result_id"].tolist(),
                )
                detail = service.get_anomaly_explanation(chosen_id)
                if detail and detail["explanation"] is not None:
                    exp_info = detail["explanation"]
                    st.caption(
                        f"Yöntem: `{exp_info['method']}` · Model: `{exp_info['model_id']}` · "
                        f"Durum: `{exp_info['status']}` · Süre: `{exp_info['duration_ms']:.2f} ms`"
                    )
                    if exp_info["top_features"]:
                        fig = _render_xai_bar_chart(
                            exp_info["top_features"],
                            f"En Etkili Özellikler — {detail['detection']['record_id']}",
                        )
                        st.pyplot(fig)
                        plt.close(fig)
                    with st.expander("Ham Özellik Katkıları (JSON)"):
                        st.json(exp_info["raw_contributions"])
                else:
                    st.warning("Bu anomali kaydı için M07 açıklaması kaydedilmemiş.")

    # ------------------------------------------------------------------
    # Tab 3: Drift & Adaptation History
    # ------------------------------------------------------------------
    with tab_adapt:
        if not selected_run_id:
            st.info("Koşu seçilmedi.")
        else:
            events = service.get_drift_and_updates(selected_run_id)
            st.subheader(f"Concept Drift Olayları ({len(events['drift_events'])})")
            if events["drift_events"]:
                st.dataframe(pd.DataFrame(events["drift_events"]), use_container_width=True)
            else:
                st.info("Drift olayı kaydedilmedi.")

            st.subheader(f"Model Adaptasyon Olayları ({len(events['update_events'])})")
            if events["update_events"]:
                df_upd = pd.DataFrame(
                    [
                        {
                            "update_id": e["update_id"],
                            "drift_id": e["drift_id"],
                            "old_bundle_id": e["old_bundle_id"],
                            "candidate_id": e["candidate_id"],
                            "status": e["status"],
                            "reason": e["reason"],
                            "updated_at": e["updated_at"],
                        }
                        for e in events["update_events"]
                    ]
                )
                st.dataframe(df_upd, use_container_width=True)
            else:
                st.info("Model adaptasyon olayı kaydedilmedi.")

    # ------------------------------------------------------------------
    # Tab 4: Saved Experiments Reports
    # ------------------------------------------------------------------
    with tab_experiments:
        reports = service.list_experiment_reports()
        if not reports:
            st.info("`experiments/reports/` altında kayıtlı deney raporu bulunamadı.")
        else:
            chosen_name = st.selectbox("Deney Raporu", [r["name"] for r in reports])
            chosen = next(r for r in reports if r["name"] == chosen_name)
            if chosen["report_markdown"]:
                st.markdown(chosen["report_markdown"])
            if chosen["figures"]:
                st.subheader("Kayıtlı Grafikler")
                for fig_path in chosen["figures"]:
                    st.image(fig_path, caption=Path(fig_path).name, use_container_width=True)


if __name__ == "__main__":
    main()
