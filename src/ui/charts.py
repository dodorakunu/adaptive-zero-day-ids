"""Warm cream editorial Altair charts and SVG radial gauges for the M09 IDS dashboard."""

from html import escape
from typing import Any

import altair as alt
import pandas as pd

# Warm cream / sand / terracotta / sage editorial light-mode palette
PALETTE = {
    "bg_card": "#FFFDF8",
    "grid": "rgba(120, 102, 78, 0.14)",
    "axis": "#6E6254",
    "axis_title": "#4A3F35",
    "text": "#2B241D",
    "muted": "#8C7E6E",
    "safe": "#2E7D6B",       # Deep sage green
    "accent": "#B85D3B",     # Warm terracotta
    "cyan": "#3B7A8C",       # Muted slate-teal (kept key name for compat)
    "yellow": "#D49B2A",     # Warm ochre / mustard
    "orange": "#D97236",     # Burnt orange
    "red": "#C23B3B",        # Warm crimson
    "purple": "#7A5C8F",     # Muted plum
}

MODEL_COLOR_CYCLE: tuple[str, ...] = (
    "#B85D3B",  # Terracotta
    "#2E7D6B",  # Deep sage
    "#3B7A8C",  # Slate teal
    "#C9963B",  # Warm ochre
    "#7A5C8F",  # Muted plum
    "#8F6B4A",  # Warm walnut
)

RISK_TIER_DOMAIN: list[str] = [
    "Güvenli",
    "Sarı · İzleme",
    "Turuncu · Yüksek",
    "Kırmızı · Anomali",
]
RISK_TIER_COLORS: list[str] = [
    PALETTE["safe"],
    PALETTE["yellow"],
    PALETTE["orange"],
    PALETTE["red"],
]

ADAPTATION_STATUS_COLORS: dict[str, str] = {
    "activated": PALETTE["safe"],
    "rejected": PALETTE["red"],
    "rolled_back": PALETTE["orange"],
    "skipped": PALETTE["muted"],
}


_KNOWN_BUNDLE_ABBR: dict[str, str] = {
    "bundle-tam-adaptif-median": "Tam Uyumlu Model",
    "bundle-e6-connection-history-log1p": "Başlangıç Modeli",
    "bundle-5d0de44ef8f6": "Güncellenmiş Model 1",
    "bundle-1ea15238e24f": "Güncellenmiş Model 2",
    "bundle-0560a7453ca2": "İlk Temel Model",
}


def short_bundle_label(bundle_id: str, max_len: int = 22) -> str:
    """Produce a plain, word-by-word Turkish label for a bundle ID."""
    if bundle_id in _KNOWN_BUNDLE_ABBR:
        return _KNOWN_BUNDLE_ABBR[bundle_id]
    if len(bundle_id) <= max_len:
        return bundle_id
    if bundle_id.startswith("bundle-"):
        trimmed = bundle_id[len("bundle-") :]
        if len(trimmed) <= max_len:
            return trimmed
        return f"Model {trimmed[:6]}"
    return f"{bundle_id[: max_len - 1]}…"


def model_color_map(bundle_ids: list[str]) -> tuple[list[str], list[str]]:
    """Build deterministic domain & color range for a list of model/bundle IDs."""
    seen: list[str] = []
    for bid in bundle_ids:
        if bid not in seen:
            seen.append(bid)
    colors = [MODEL_COLOR_CYCLE[i % len(MODEL_COLOR_CYCLE)] for i in range(len(seen))]
    return seen, colors


def _apply_cream_theme(
    chart: alt.Chart | alt.LayerChart, *, height: int = 280
) -> alt.Chart | alt.LayerChart:
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor=PALETTE["axis"],
            titleColor=PALETTE["axis_title"],
            gridColor=PALETTE["grid"],
            domainColor="rgba(120, 102, 78, 0.28)",
            tickColor="rgba(120, 102, 78, 0.28)",
            labelFontSize=11,
            titleFontSize=11.5,
            titlePadding=8,
        )
        .configure_legend(
            labelColor=PALETTE["axis_title"],
            titleColor=PALETTE["axis"],
            labelFontSize=11.5,
            titleFontSize=11,
            symbolSize=95,
            orient="bottom",
            direction="horizontal",
            padding=8,
            columns=3,
        )
        .configure_title(
            color=PALETTE["text"],
            fontSize=13,
            fontWeight=600,
            anchor="start",
        )
    )


def _empty_donut_chart(message: str = "Veri Bekleniyor", height: int = 270) -> alt.LayerChart:
    df = pd.DataFrame([{"label": message, "value": 1}])
    ring = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=102, color="#E7DFD1")
        .encode(theta=alt.Theta("value:Q"))
    )
    center = (
        alt.Chart(pd.DataFrame([{"txt": message}]))
        .mark_text(color=PALETTE["muted"], fontSize=13, fontWeight=600)
        .encode(text="txt:N")
    )
    return _apply_cream_theme(alt.layer(ring, center), height=height)


# ----------------------------------------------------------------------
# Circular / Donut Charts (Dairesel Grafikler)
# ----------------------------------------------------------------------
def build_decision_donut_chart(
    normal_count: int,
    anomaly_count: int,
    *,
    scope_label: str = "Aktif Pencere",
    height: int = 275,
) -> alt.LayerChart:
    """Build a warm cream-themed donut chart comparing Normal vs Anomaly traffic."""
    total = int(normal_count) + int(anomaly_count)
    if total <= 0:
        return _empty_donut_chart("Kayıt Yok", height=height)

    anom_pct = (anomaly_count / total) * 100.0
    norm_pct = (normal_count / total) * 100.0
    df = pd.DataFrame(
        [
            {"Durum": "Normal", "Kayıt": int(normal_count), "Oran": round(norm_pct, 2)},
            {"Durum": "Anomali", "Kayıt": int(anomaly_count), "Oran": round(anom_pct, 2)},
        ]
    )
    df = df[df["Kayıt"] > 0]

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=6, padAngle=0.03)
        .encode(
            theta=alt.Theta("Kayıt:Q", stack=True),
            color=alt.Color(
                "Durum:N",
                scale=alt.Scale(
                    domain=["Normal", "Anomali"],
                    range=[PALETTE["safe"], PALETTE["red"]],
                ),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Durum:N", title="Karar"),
                alt.Tooltip("Kayıt:Q", title="Kayıt Sayısı", format=","),
                alt.Tooltip("Oran:Q", title="Pay (%)", format=".2f"),
            ],
        )
    )

    center_color = (
        PALETTE["red"]
        if anom_pct >= 5.0
        else (PALETTE["orange"] if anom_pct >= 1.5 else PALETTE["text"])
    )
    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"%{anom_pct:.2f}"}]))
        .mark_text(color=center_color, fontSize=23, fontWeight=700, dy=-6)
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": f"ANOMALİ · {scope_label.upper()}"}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)



def build_risk_tier_donut_chart(
    tier_rows: list[dict[str, Any]],
    *,
    threshold_badge: str = "MODEL EŞİĞİ",
    height: int = 275,
) -> alt.LayerChart:
    """Build a model-calibrated 4-level risk tier circular donut chart."""
    total = sum(int(r.get("count", 0)) for r in tier_rows)
    if total <= 0:
        return _empty_donut_chart("Kayıt Yok", height=height)

    non_zero = [
        {
            "Kademe": r["tier"],
            "Kayıt": int(r["count"]),
            "Pay": float(r["share_pct"]),
        }
        for r in tier_rows
        if int(r.get("count", 0)) > 0
    ]
    df = pd.DataFrame(non_zero)
    elevated = sum(int(r.get("count", 0)) for r in tier_rows if r.get("tier") != "Güvenli")
    elevated_pct = (elevated / total) * 100.0

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=5, padAngle=0.025)
        .encode(
            theta=alt.Theta("Kayıt:Q", stack=True),
            color=alt.Color(
                "Kademe:N",
                scale=alt.Scale(domain=RISK_TIER_DOMAIN, range=RISK_TIER_COLORS),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Kademe:N", title="Risk Kademesi"),
                alt.Tooltip("Kayıt:Q", title="Kayıt Sayısı", format=","),
                alt.Tooltip("Pay:Q", title="Oran (%)", format=".2f"),
            ],
        )
    )

    center_color = (
        PALETTE["red"]
        if elevated_pct >= 15.0
        else (PALETTE["orange"] if elevated_pct >= 5.0 else PALETTE["safe"])
    )
    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"{elevated:,}"}]))
        .mark_text(color=center_color, fontSize=21, fontWeight=700, dy=-6)
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": threshold_badge[:22].upper()}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)



def build_model_share_donut_chart(
    model_breakdown: list[dict[str, Any]],
    *,
    metric: str = "total_count",
    height: int = 275,
) -> alt.LayerChart:
    """Build a donut chart showing traffic or anomaly share across models/bundles."""
    if not model_breakdown:
        return _empty_donut_chart("Model Yok", height=height)

    metric_label = "Anomali" if metric == "anomaly_count" else "Kayıt"
    rows = []
    for item in model_breakdown:
        val = int(item.get(metric, 0))
        rows.append(
            {
                "Model": short_bundle_label(str(item["bundle_id"]), max_len=22),
                "bundle_id": str(item["bundle_id"]),
                "model_id": str(item.get("model_id", "")),
                "Değer": val,
                "AnomaliOranı": float(item.get("anomaly_rate_pct", 0.0)),
                "Eşik": float(item.get("threshold", 0.0)),
                "ToplamKayıt": int(item.get("total_count", 0)),
            }
        )

    total_metric = sum(r["Değer"] for r in rows)
    if total_metric <= 0:
        return _empty_donut_chart(f"{metric_label} Yok", height=height)

    for r in rows:
        r["Pay"] = round((r["Değer"] / total_metric) * 100.0, 2)

    df = pd.DataFrame([r for r in rows if r["Değer"] > 0])
    domain, colors = model_color_map([r["Model"] for r in rows])

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=6, padAngle=0.03)
        .encode(
            theta=alt.Theta("Değer:Q", stack=True),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("bundle_id:N", title="Bundle"),
                alt.Tooltip("model_id:N", title="Model ID"),
                alt.Tooltip("Değer:Q", title=metric_label, format=","),
                alt.Tooltip("Pay:Q", title="Pay (%)", format=".2f"),
                alt.Tooltip("AnomaliOranı:Q", title="Anomali Oranı (%)", format=".2f"),
                alt.Tooltip("Eşik:Q", title="Eşik (τ)", format=".5f"),
            ],
        )
    )

    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"{len(model_breakdown)} MODEL"}]))
        .mark_text(color=PALETTE["accent"], fontSize=19, fontWeight=700, dy=-6)
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": f"{metric_label.upper()} DAĞILIMI"}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)



def build_adaptation_status_donut_chart(
    update_events: list[dict[str, Any]],
    *,
    height: int = 265,
) -> alt.LayerChart:
    """Build a donut chart summarizing model adaptation outcomes (activated/rejected/etc.)."""
    if not update_events:
        return _empty_donut_chart("Adaptasyon Yok", height=height)

    counts: dict[str, int] = {}
    for ev in update_events:
        st_name = str(ev.get("status", "unknown"))
        counts[st_name] = counts.get(st_name, 0) + 1

    total = sum(counts.values())
    label_map = {
        "activated": "Aktive Edildi",
        "rejected": "Reddedildi",
        "rolled_back": "Geri Alındı",
        "skipped": "Atlandı",
    }
    rows = [
        {
            "Durum": label_map.get(k, k),
            "status_key": k,
            "Adet": v,
            "Pay": round((v / total) * 100.0, 1),
        }
        for k, v in counts.items()
    ]
    df = pd.DataFrame(rows)
    domain = [r["Durum"] for r in rows]
    colors = [ADAPTATION_STATUS_COLORS.get(r["status_key"], PALETTE["accent"]) for r in rows]
    activated_cnt = counts.get("activated", 0)

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=62, outerRadius=96, cornerRadius=6, padAngle=0.03)
        .encode(
            theta=alt.Theta("Adet:Q", stack=True),
            color=alt.Color(
                "Durum:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Durum:N", title="Sonuç"),
                alt.Tooltip("Adet:Q", title="Olay Sayısı"),
                alt.Tooltip("Pay:Q", title="Oran (%)", format=".1f"),
            ],
        )
    )
    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"{activated_cnt}/{total}"}]))
        .mark_text(
            color=PALETTE["safe"] if activated_cnt > 0 else PALETTE["orange"],
            fontSize=21,
            fontWeight=700,
            dy=-6,
        )
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": "AKTİVASYON"}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=15)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)



def render_circular_gauge_svg(
    *,
    label: str,
    value_pct: float,
    value_text: str,
    subtext: str = "",
    color: str = "#B85D3B",
    size: int = 108,
) -> str:
    """Return an animated, warm-cream SVG circular progress gauge."""
    clamped = max(0.0, min(100.0, float(value_pct)))
    stroke_w = max(7, int(size * 0.085))
    radius = (size - stroke_w * 2) / 2.0
    circumference = 2.0 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)
    cx = size / 2.0

    safe_label = escape(label)
    safe_val = escape(value_text)
    safe_sub = escape(subtext)

    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;'
        f'background:#FFFDF8;border:1px solid #E5DCCB;border-radius:14px;padding:12px 10px 10px 10px;'
        f'text-align:center;box-shadow:0 3px 12px rgba(68,52,34,0.05);">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="overflow:visible;">'
        f'<circle cx="{cx:.1f}" cy="{cx:.1f}" r="{radius:.1f}" fill="none" stroke="#EAE1D1" stroke-width="{stroke_w}" />'
        f'<circle cx="{cx:.1f}" cy="{cx:.1f}" r="{radius:.1f}" fill="none" stroke="{color}" stroke-width="{stroke_w}" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" '
        f'transform="rotate(-90 {cx:.1f} {cx:.1f})" style="transition:stroke-dashoffset 0.55s ease;" />'
        f'<text x="{cx:.1f}" y="{cx - 2:.1f}" text-anchor="middle" dominant-baseline="central" '
        f'fill="#2B241D" font-size="{int(size * 0.19)}" font-weight="700" '
        f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{safe_val}</text>'
        f'<text x="{cx:.1f}" y="{cx + size * 0.16:.1f}" text-anchor="middle" dominant-baseline="central" '
        f'fill="#6E6254" font-size="{int(size * 0.105)}" font-weight="600" '
        f'font-family="Inter, system-ui, sans-serif">{safe_sub}</text>'
        f'</svg>'
        f'<div style="margin-top:6px;font-size:11.5px;font-weight:600;color:#4A3F35;letter-spacing:0.01em;">'
        f'{safe_label}</div></div>'
    )


# ----------------------------------------------------------------------
# Sliding Bar Charts (Kayan Çubuk Grafikler)
# ----------------------------------------------------------------------
def build_sliding_bucket_bar_chart(
    sliding_buckets: list[dict[str, Any]],
    *,
    mode: str = "anomaly_by_model",
    height: int = 335,
) -> alt.Chart | alt.LayerChart:
    """Build a FIFO sliding-window micro-batch bar chart that shifts as new traffic arrives."""
    if not sliding_buckets:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "Akış verisi bekleniyor…"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    rows = []
    ordered_x: list[str] = []
    for b in sliding_buckets:
        x_key = f"#{int(b['seq_end']):,}"
        if x_key in ordered_x:
            x_key = f"B{int(b['slot']):02d} ({x_key})"
        ordered_x.append(x_key)
        rows.append(
            {
                **b,
                "x_key": x_key,
                "model_short": short_bundle_label(str(b["dominant_bundle_id"]), max_len=20),
            }
        )
    df = pd.DataFrame(rows)

    x_enc = alt.X(
        "x_key:N",
        sort=ordered_x,
        title="Kayan Akış Penceresi (Yeni Gelen Dilimler Sağdan Girer →)",
        axis=alt.Axis(labelAngle=-30, labelOverlap=False),
    )

    layers: list[alt.Chart] = []

    if mode == "risk_stacked":
        melted_rows = []
        for r in rows:
            for tier_label, col_key in (
                ("Sarı · İzleme", "risk_yellow"),
                ("Turuncu · Yüksek", "risk_orange"),
                ("Kırmızı · Anomali", "risk_red"),
            ):
                melted_rows.append(
                    {
                        "x_key": r["x_key"],
                        "range_label": r["range_label"],
                        "model_short": r["model_short"],
                        "dominant_bundle_id": r["dominant_bundle_id"],
                        "Kademe": tier_label,
                        "Kayıt": int(r[col_key]),
                        "threshold": float(r["threshold"]),
                    }
                )
        df_m = pd.DataFrame(melted_rows)
        bars = (
            alt.Chart(df_m)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=x_enc,
                y=alt.Y("Kayıt:Q", title="Riskli Akış Sayısı (Sarı / Turuncu / Kırmızı)", stack="zero"),
                color=alt.Color(
                    "Kademe:N",
                    scale=alt.Scale(
                        domain=["Sarı · İzleme", "Turuncu · Yüksek", "Kırmızı · Anomali"],
                        range=[PALETTE["yellow"], PALETTE["orange"], PALETTE["red"]],
                    ),
                    legend=alt.Legend(title=None, columns=3),
                ),
                order=alt.Order("Kademe:N", sort="ascending"),
                tooltip=[
                    alt.Tooltip("range_label:N", title="Akış Aralığı"),
                    alt.Tooltip("dominant_bundle_id:N", title="Aktif Model"),
                    alt.Tooltip("Kademe:N", title="Risk Kademesi"),
                    alt.Tooltip("Kayıt:Q", title="Kayıt Sayısı", format=","),
                    alt.Tooltip("threshold:Q", title="Eşik (τ)", format=".5f"),
                ],
            )
        )
        layers.append(bars)

    elif mode == "score_vs_threshold":
        df["durum"] = df.apply(
            lambda r: "Eşik Üstü (P95 ≥ τ)"
            if r["p95_score"] >= r["threshold"]
            else ("Eşik Yakını (≥ 0.7τ)" if r["p95_score"] >= 0.7 * r["threshold"] else "Normal (P95 < 0.7τ)"),
            axis=1,
        )
        bars = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, opacity=0.90)
            .encode(
                x=x_enc,
                y=alt.Y("p95_score:Q", title="P95 Yeniden Yapılandırma Hatası (MSE) ve Eşik (τ)"),
                color=alt.Color(
                    "durum:N",
                    scale=alt.Scale(
                        domain=["Normal (P95 < 0.7τ)", "Eşik Yakını (≥ 0.7τ)", "Eşik Üstü (P95 ≥ τ)"],
                        range=[PALETTE["safe"], PALETTE["orange"], PALETTE["red"]],
                    ),
                    legend=alt.Legend(title=None, columns=3),
                ),
                tooltip=[
                    alt.Tooltip("range_label:N", title="Akış Aralığı"),
                    alt.Tooltip("dominant_bundle_id:N", title="Aktif Model"),
                    alt.Tooltip("p95_score:Q", title="P95 Skor (MSE)", format=".5f"),
                    alt.Tooltip("mean_score:Q", title="Ort. Skor (MSE)", format=".5f"),
                    alt.Tooltip("threshold:Q", title="Model Eşiği (τ)", format=".5f"),
                    alt.Tooltip("anomaly_count:Q", title="Anomali", format=","),
                ],
            )
        )
        thr_line = (
            alt.Chart(df)
            .mark_line(
                color=PALETTE["text"],
                strokeWidth=2.3,
                strokeDash=[6, 4],
                interpolate="step-after",
            )
            .encode(
                x=alt.X("x_key:N", sort=ordered_x),
                y=alt.Y("threshold:Q"),
            )
        )
        layers.extend([bars, thr_line])

    else:  # "anomaly_by_model"
        domain, colors = model_color_map(df["model_short"].tolist())
        bars = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=x_enc,
                y=alt.Y("anomaly_count:Q", title="Anomali Sayısı (Dilim Başına)"),
                color=alt.Color(
                    "model_short:N",
                    scale=alt.Scale(domain=domain, range=colors),
                    legend=alt.Legend(title="Aktif Model", columns=3),
                ),
                tooltip=[
                    alt.Tooltip("range_label:N", title="Akış Aralığı"),
                    alt.Tooltip("dominant_bundle_id:N", title="Aktif Bundle"),
                    alt.Tooltip("dominant_model_id:N", title="Model ID"),
                    alt.Tooltip("anomaly_count:Q", title="Anomali Sayısı", format=","),
                    alt.Tooltip("anomaly_rate_pct:Q", title="Anomali Oranı (%)", format=".2f"),
                    alt.Tooltip("mean_score:Q", title="Ort. Skor", format=".5f"),
                    alt.Tooltip("threshold:Q", title="Eşik (τ)", format=".5f"),
                    alt.Tooltip("drift_count:Q", title="ADWIN Drift"),
                ],
            )
        )
        layers.append(bars)

        drift_df = df[df["drift_count"] > 0]
        if not drift_df.empty:
            drift_pts = (
                alt.Chart(drift_df)
                .mark_point(
                    shape="diamond",
                    size=95,
                    filled=True,
                    color=PALETTE["yellow"],
                    stroke=PALETTE["text"],
                    strokeWidth=1.2,
                )
                .encode(
                    x=alt.X("x_key:N", sort=ordered_x),
                    y=alt.Y("anomaly_count:Q"),
                    tooltip=[
                        alt.Tooltip("range_label:N", title="Drift Aralığı"),
                        alt.Tooltip("drift_count:Q", title="ADWIN Drift Sayısı"),
                    ],
                )
            )
            layers.append(drift_pts)

    trans_df = df[df["model_transition"] == True]  # noqa: E712
    if not trans_df.empty:
        trans_rule = (
            alt.Chart(trans_df)
            .mark_rule(color=PALETTE["purple"], strokeDash=[4, 4], strokeWidth=2)
            .encode(
                x=alt.X("x_key:N", sort=ordered_x),
                tooltip=[
                    alt.Tooltip("range_label:N", title="Model Geçişi"),
                    alt.Tooltip("dominant_bundle_id:N", title="Yeni Aktif Model"),
                    alt.Tooltip("threshold:Q", title="Yeni Eşik (τ)", format=".5f"),
                ],
            )
        )
        layers.append(trans_rule)

    return _apply_cream_theme(alt.layer(*layers), height=height)


def build_sliding_flow_bar_chart(
    recent_flows: list[dict[str, Any]],
    *,
    active_model: dict[str, Any] | None = None,
    height: int = 335,
) -> alt.Chart | alt.LayerChart:
    """Build a per-flow sliding bar chart for the newest incoming records with threshold rule(s)."""
    if not recent_flows:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "Akış kaydı yok"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    df = pd.DataFrame(recent_flows)
    ordered_seq = df["seq_label"].tolist()
    step = max(1, len(ordered_seq) // 10)
    tick_values = [ordered_seq[i] for i in range(0, len(ordered_seq), step)]
    if ordered_seq[-1] not in tick_values:
        tick_values.append(ordered_seq[-1])

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "seq_label:N",
                sort=ordered_seq,
                title="Son Gelen Tekil Akışlar (Canlı Kayan Kuyruk →)",
                axis=alt.Axis(values=tick_values, labelAngle=-25),
            ),
            y=alt.Y("score:Q", title="Anomali Skoru (MSE)"),
            color=alt.Color(
                "risk_tier:N",
                scale=alt.Scale(domain=RISK_TIER_DOMAIN, range=RISK_TIER_COLORS),
                legend=alt.Legend(title=None, columns=4),
            ),
            tooltip=[
                alt.Tooltip("seq_label:N", title="Sıra"),
                alt.Tooltip("record_id:N", title="Kayıt ID"),
                alt.Tooltip("bundle_id:N", title="Model / Bundle"),
                alt.Tooltip("score:Q", title="Skor (MSE)", format=".6f"),
                alt.Tooltip("threshold:Q", title="Eşik (τ)", format=".6f"),
                alt.Tooltip("ratio_pct:Q", title="Skor / Eşik (%)", format=".1f"),
                alt.Tooltip("risk_tier:N", title="Risk Kademesi"),
                alt.Tooltip("latency_ms:Q", title="Gecikme (ms)", format=".4f"),
            ],
        )
    )

    layers: list[alt.Chart] = [bars]

    tiered = (active_model or {}).get("tiered_thresholds")
    if tiered:
        rule_specs = [
            ("τ_high (Kırmızı)", float(tiered["tau_high"]), PALETTE["red"], [6, 3]),
            ("τ_mid (Turuncu)", float(tiered["tau_mid"]), PALETTE["orange"], [4, 4]),
            ("τ_low (Sarı)", float(tiered["tau_low"]), PALETTE["yellow"], [2, 4]),
        ]
        for label, val, col, dash in rule_specs:
            r_df = pd.DataFrame([{"y": val, "label": f"{label}: {val:.5f}"}])
            layers.append(
                alt.Chart(r_df)
                .mark_rule(color=col, strokeDash=dash, strokeWidth=1.9)
                .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Eşik")])
            )
    else:
        thr_line = (
            alt.Chart(df)
            .mark_line(color=PALETTE["red"], strokeDash=[6, 4], strokeWidth=2.0, interpolate="step-after")
            .encode(
                x=alt.X("seq_label:N", sort=ordered_seq),
                y=alt.Y("threshold:Q"),
            )
        )
        layers.append(thr_line)

    return _apply_cream_theme(alt.layer(*layers), height=height)


# ----------------------------------------------------------------------
# Model Comparison, XAI & Drift Charts
# ----------------------------------------------------------------------
def build_model_comparison_bar_chart(
    model_breakdown: list[dict[str, Any]],
    *,
    metric: str = "anomaly_rate_pct",
    height: int = 230,
) -> alt.Chart | alt.LayerChart:
    """Horizontal bar chart comparing models/bundles in the current run."""
    if not model_breakdown:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "Model verisi yok"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    metric_meta = {
        "anomaly_rate_pct": ("Anomali Oranı (%)", ".2f"),
        "mean_score": ("Ortalama Skor (MSE)", ".5f"),
        "threshold": ("Model Eşiği (τ)", ".5f"),
        "mean_latency_ms": ("Ort. Gecikme (ms)", ".4f"),
    }
    x_title, fmt = metric_meta.get(metric, (metric, ".4f"))

    rows = [
        {
            "Model": short_bundle_label(str(m["bundle_id"]), max_len=24),
            "bundle_id": str(m["bundle_id"]),
            "model_id": str(m.get("model_id", "")),
            "value": float(m.get(metric, 0.0)),
            "total_count": int(m.get("total_count", 0)),
            "anomaly_count": int(m.get("anomaly_count", 0)),
        }
        for m in model_breakdown
    ]
    df = pd.DataFrame(rows)
    domain, colors = model_color_map(df["Model"].tolist())

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=26)
        .encode(
            y=alt.Y("Model:N", sort=domain, title=None),
            x=alt.X("value:Q", title=x_title),
            color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=colors), legend=None),
            tooltip=[
                alt.Tooltip("bundle_id:N", title="Bundle"),
                alt.Tooltip("model_id:N", title="Model ID"),
                alt.Tooltip("value:Q", title=x_title, format=fmt),
                alt.Tooltip("total_count:Q", title="Kayıt", format=","),
                alt.Tooltip("anomaly_count:Q", title="Anomali", format=","),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", dx=6, color=PALETTE["text"], fontSize=11, fontWeight=600)
        .encode(
            y=alt.Y("Model:N", sort=domain),
            x=alt.X("value:Q"),
            text=alt.Text("value:Q", format=fmt),
        )
    )
    return _apply_cream_theme(alt.layer(bars, labels), height=max(height, 56 * len(rows) + 50))


def build_xai_diverging_bar_chart(
    top_features: list[tuple[str, float]],
    *,
    title: str = "",
    height: int = 330,
) -> alt.Chart | alt.LayerChart:
    """Warm cream interactive diverging horizontal bar chart for Integrated Gradients XAI."""
    if not top_features:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "XAI özellik katkısı bulunamadı"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    rows = [
        {
            "Özellik": str(name),
            "Katkı": float(val),
            "Yön": "Anomaliyi Artıran (+Δ MSE)" if float(val) >= 0 else "Normali Destekleyen (-Δ MSE)",
            "Mutlak": abs(float(val)),
        }
        for name, val in top_features
    ]
    df = pd.DataFrame(rows)
    order = [r["Özellik"] for r in rows]

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, height=22)
        .encode(
            y=alt.Y("Özellik:N", sort=order, title=None),
            x=alt.X("Katkı:Q", title="Integrated Gradients Katkısı (Δ MSE)"),
            color=alt.Color(
                "Yön:N",
                scale=alt.Scale(
                    domain=["Anomaliyi Artıran (+Δ MSE)", "Normali Destekleyen (-Δ MSE)"],
                    range=[PALETTE["red"], PALETTE["safe"]],
                ),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Özellik:N", title="Özellik"),
                alt.Tooltip("Katkı:Q", title="Δ MSE Katkısı", format="+.6f"),
                alt.Tooltip("Yön:N", title="Etki Yönü"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(color=PALETTE["axis"], strokeWidth=1.3).encode(x="x:Q")
    layered = alt.layer(bars, zero_rule)
    if title:
        layered = layered.properties(title=title)
    return _apply_cream_theme(layered, height=max(height, 34 * len(rows) + 75))


def build_drift_shift_bar_chart(
    drift_events: list[dict[str, Any]],
    *,
    max_bars: int = 35,
    height: int = 275,
) -> alt.Chart | alt.LayerChart:
    """Sliding bar chart of recent ADWIN concept drift events showing distribution shift magnitude."""
    if not drift_events:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "Kaydedilmiş concept drift olayı yok"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    tail = drift_events[-max_bars:]
    rows = []
    ordered_x: list[str] = []
    for idx, ev in enumerate(tail, start=1):
        stats = ev.get("statistics") or {}
        mean_before = float(stats.get("mean_before", 0.0))
        mean_after = float(stats.get("mean_after", 0.0))
        delta = mean_after - mean_before
        x_lbl = f"#{int(ev['seq_end']):,}"
        if x_lbl in ordered_x:
            x_lbl = f"D{idx} ({x_lbl})"
        ordered_x.append(x_lbl)
        rows.append(
            {
                "x_lbl": x_lbl,
                "drift_id": str(ev["drift_id"]),
                "bundle_id": str(ev["bundle_id"]),
                "Model": short_bundle_label(str(ev["bundle_id"]), max_len=20),
                "seq_end": int(ev["seq_end"]),
                "delta": delta,
                "mean_before": mean_before,
                "mean_after": mean_after,
                "window_before": int(stats.get("window_width_before", 0)),
                "window_after": int(stats.get("window_width_after", 0)),
            }
        )
    df = pd.DataFrame(rows)
    domain, colors = model_color_map(df["Model"].tolist())

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "x_lbl:N",
                sort=ordered_x,
                title="Son ADWIN Drift Noktaları (Kayıt Sırası →)",
                axis=alt.Axis(labelAngle=-35),
            ),
            y=alt.Y("delta:Q", title="Normalize Skor Kayması (Δ Ort.)"),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title="Aktif Model", columns=3),
            ),
            tooltip=[
                alt.Tooltip("drift_id:N", title="Drift ID"),
                alt.Tooltip("bundle_id:N", title="Model / Bundle"),
                alt.Tooltip("seq_end:Q", title="Kayıt Sırası", format=","),
                alt.Tooltip("mean_before:Q", title="Önceki Ort.", format=".4f"),
                alt.Tooltip("mean_after:Q", title="Sonraki Ort.", format=".4f"),
                alt.Tooltip("delta:Q", title="Kayma (Δ)", format="+.4f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame([{"y": 0.0}])).mark_rule(color=PALETTE["axis"], strokeWidth=1.2).encode(y="y:Q")
    return _apply_cream_theme(alt.layer(bars, zero_rule), height=height)


# ----------------------------------------------------------------------
# Latest-Model Evaluation Donut & Breakdown Charts (Warm Cream)
# ----------------------------------------------------------------------
def build_alarm_tier_donut_chart(
    tier_breakdown: list[dict[str, Any]],
    *,
    total_flagged: int,
    height: int = 275,
) -> alt.LayerChart:
    """Donut chart showing flagged anomaly alarms split across Red / Orange / Yellow tiers."""
    alarm_rows = [
        r for r in tier_breakdown if r.get("tier_key") != "normal" and int(r.get("total", 0)) > 0
    ]
    if not alarm_rows or total_flagged <= 0:
        return _empty_donut_chart("Alarm Yok", height=height)

    color_map = {
        "red": PALETTE["red"],
        "orange": PALETTE["orange"],
        "orange_ddos": PALETTE["accent"],
        "yellow": PALETTE["yellow"],
    }
    rows = []
    for r in alarm_rows:
        tot = int(r["total"])
        rows.append(
            {
                "Katman": str(r["tier"]),
                "tier_key": str(r["tier_key"]),
                "Alarm": tot,
                "TP": int(r.get("tp", 0)),
                "FP": int(r.get("fp", 0)),
                "Pay": round((tot / total_flagged) * 100.0, 2),
            }
        )
    df = pd.DataFrame(rows)
    domain = [r["Katman"] for r in rows]
    colors = [color_map.get(r["tier_key"], PALETTE["accent"]) for r in rows]

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=6, padAngle=0.03)
        .encode(
            theta=alt.Theta("Alarm:Q", stack=True),
            color=alt.Color(
                "Katman:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Katman:N", title="Alarm Katmanı"),
                alt.Tooltip("Alarm:Q", title="Toplam Anomali", format=","),
                alt.Tooltip("TP:Q", title="Doğru Saldırı (TP)", format=","),
                alt.Tooltip("FP:Q", title="Yanlış Alarm (FP)", format=","),
                alt.Tooltip("Pay:Q", title="Pay (%)", format=".2f"),
            ],
        )
    )
    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"{total_flagged:,}"}]))
        .mark_text(color=PALETTE["text"], fontSize=22, fontWeight=700, dy=-6)
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": "YAKALANAN ANOMALİ"}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)



def build_attack_detection_donut_chart(
    attack_types: list[dict[str, Any]],
    *,
    tp_total: int,
    fn_total: int,
    fp_total: int,
    mode: str = "attack_types",
    height: int = 275,
) -> alt.LayerChart:
    """Donut chart showing detected attacks by type (or TP vs FP vs Missed)."""
    if mode == "tp_fp" or not attack_types:
        total = int(tp_total) + int(fp_total) + int(fn_total)
        if total <= 0:
            return _empty_donut_chart("Veri Yok", height=height)
        rows = [
            {"Grup": "Doğru Saldırı (TP)", "Adet": int(tp_total), "Pay": round((tp_total / total) * 100.0, 2)},
            {"Grup": "Yanlış Alarm (FP)", "Adet": int(fp_total), "Pay": round((fp_total / total) * 100.0, 2)},
            {"Grup": "Kaçırılan (FN)", "Adet": int(fn_total), "Pay": round((fn_total / total) * 100.0, 2)},
        ]
        df = pd.DataFrame([r for r in rows if r["Adet"] > 0])
        arc = (
            alt.Chart(df)
            .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=6, padAngle=0.03)
            .encode(
                theta=alt.Theta("Adet:Q", stack=True),
                color=alt.Color(
                    "Grup:N",
                    scale=alt.Scale(
                        domain=["Doğru Saldırı (TP)", "Yanlış Alarm (FP)", "Kaçırılan (FN)"],
                        range=[PALETTE["safe"], PALETTE["orange"], PALETTE["red"]],
                    ),
                    legend=alt.Legend(title=None, columns=2),
                ),
                tooltip=[
                    alt.Tooltip("Grup:N", title="Kategori"),
                    alt.Tooltip("Adet:Q", title="Kayıt Sayısı", format=","),
                    alt.Tooltip("Pay:Q", title="Oran (%)", format=".2f"),
                ],
            )
        )
        recall_pct = (tp_total / max(tp_total + fn_total, 1)) * 100.0
        center_val = (
            alt.Chart(pd.DataFrame([{"v": f"%{recall_pct:.2f}"}]))
            .mark_text(color=PALETTE["safe"], fontSize=22, fontWeight=700, dy=-6)
            .encode(text="v:N")
        )
        center_sub = (
            alt.Chart(pd.DataFrame([{"s": "YAKALAMA (RECALL)"}]))
            .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
            .encode(text="s:N")
        )
        return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)


    # Detected attacks by attack type + missed slice
    total_atk = sum(int(a["total"]) for a in attack_types)
    if total_atk <= 0:
        return _empty_donut_chart("Saldırı Yok", height=height)
    rows = []
    for a in attack_types[:6]:
        if int(a["detected"]) > 0:
            rows.append(
                {
                    "Tür": str(a["attack_type"]),
                    "Adet": int(a["detected"]),
                    "Oran": float(a["detection_rate_pct"]),
                    "Pay": round((int(a["detected"]) / total_atk) * 100.0, 2),
                }
            )
    if len(attack_types) > 6:
        rest_det = sum(int(a["detected"]) for a in attack_types[6:])
        if rest_det > 0:
            rows.append(
                {
                    "Tür": "Diğer Saldırılar",
                    "Adet": rest_det,
                    "Oran": 0.0,
                    "Pay": round((rest_det / total_atk) * 100.0, 2),
                }
            )
    if fn_total > 0:
        rows.append(
            {
                "Tür": "Kaçırılan (FN)",
                "Adet": int(fn_total),
                "Oran": 0.0,
                "Pay": round((fn_total / total_atk) * 100.0, 2),
            }
        )
    df = pd.DataFrame(rows)
    non_missed = [r["Tür"] for r in rows if r["Tür"] != "Kaçırılan (FN)"]
    domain = non_missed + (["Kaçırılan (FN)"] if fn_total > 0 else [])
    colors = [MODEL_COLOR_CYCLE[i % len(MODEL_COLOR_CYCLE)] for i in range(len(non_missed))]
    if fn_total > 0:
        colors.append("#C9BFB0")

    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=68, outerRadius=104, cornerRadius=6, padAngle=0.028)
        .encode(
            theta=alt.Theta("Adet:Q", stack=True),
            color=alt.Color(
                "Tür:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("Tür:N", title="Saldırı Türü"),
                alt.Tooltip("Adet:Q", title="Kayıt Sayısı", format=","),
                alt.Tooltip("Pay:Q", title="Toplam Saldırı Payı (%)", format=".2f"),
            ],
        )
    )
    center_val = (
        alt.Chart(pd.DataFrame([{"v": f"{tp_total:,}"}]))
        .mark_text(color=PALETTE["safe"], fontSize=22, fontWeight=700, dy=-6)
        .encode(text="v:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame([{"s": f"/ {total_atk:,} SALDIRI (TP)"}]))
        .mark_text(color=PALETTE["axis"], fontSize=9.5, fontWeight=600, dy=16)
        .encode(text="s:N")
    )
    return _apply_cream_theme(alt.layer(arc, center_val, center_sub), height=height)

def build_adaptive_threshold_evolution_chart(
    history: list[dict[str, Any]],
    *,
    total_records: int,
    view_mode: str = "color_zones",
    height: int = 335,
) -> alt.Chart | alt.LayerChart:
    """Visualize how Green / Yellow / Orange / Red alarm boundaries adapt over the traffic stream.

    Modes:
      - "color_zones": Layered Green (safe), Yellow, Orange, and Red adaptive threshold regions
        over chronological record sequence so non-technical readers immediately see each color zone shifting.
      - "relative_pct": Relative percentage movement of Red, Orange, and Yellow boundaries compared to
        their initial 100% calibration baseline, highlighting each tier's independent adaptation.
    """
    if not history:
        return _apply_cream_theme(
            alt.Chart(pd.DataFrame([{"msg": "Eşik değişim geçmişi bulunamadı"}]))
            .mark_text(color=PALETTE["muted"], fontSize=13)
            .encode(text="msg:N"),
            height=height,
        )

    # Extend last threshold value to end of stream so step-after regions span the full day
    extended = [dict(h) for h in history]
    last_pt = dict(extended[-1])
    if int(total_records) > int(last_pt["seq"]):
        last_pt["seq"] = int(total_records)
        last_pt["reason_tr"] = "Gün Sonu Aktif Sınır"
        extended.append(last_pt)

    if view_mode == "relative_pct":
        line_rows = []
        for h in extended:
            for tier_lbl, rel_key, abs_key in (
                ("Kırmızı Sınır (Kritik)", "rel_high_pct", "tau_high"),
                ("Turuncu Sınır (Yüksek)", "rel_mid_pct", "tau_mid"),
                ("Sarı Sınır (Dikkat / Yeşil Üstü)", "rel_low_pct", "tau_low"),
            ):
                line_rows.append(
                    {
                        "seq": int(h["seq"]),
                        "Renk": tier_lbl,
                        "Oran": float(h[rel_key]),
                        "Deger": float(h[abs_key]),
                        "Neden": str(h["reason_tr"]),
                    }
                )
        df = pd.DataFrame(line_rows)
        y_min = max(65.0, float(df["Oran"].min()) - 6.0)
        y_max = min(135.0, float(df["Oran"].max()) + 6.0)

        color_scale = alt.Scale(
            domain=[
                "Kırmızı Sınır (Kritik)",
                "Turuncu Sınır (Yüksek)",
                "Sarı Sınır (Dikkat / Yeşil Üstü)",
            ],
            range=[PALETTE["red"], PALETTE["orange"], PALETTE["yellow"]],
        )

        baseline = (
            alt.Chart(pd.DataFrame([{"y": 100.0, "lbl": "Başlangıç Sınırı (%100)"}]))
            .mark_rule(color=PALETTE["muted"], strokeDash=[5, 4], strokeWidth=1.4)
            .encode(y="y:Q", tooltip=[alt.Tooltip("lbl:N", title="Referans")])
        )
        lines = (
            alt.Chart(df)
            .mark_line(strokeWidth=2.8, interpolate="step-after")
            .encode(
                x=alt.X("seq:Q", title="İncelenen Bağlantı Sırası (Zaman Akışı →)", axis=alt.Axis(format="~s")),
                y=alt.Y(
                    "Oran:Q",
                    title="Başlangıca Göre Sınır Hareketi (%)",
                    scale=alt.Scale(domain=[y_min, y_max]),
                ),
                color=alt.Color("Renk:N", scale=color_scale, legend=alt.Legend(title=None, columns=3)),
            )
        )
        # Highlight actual update points (exclude synthetic end-of-stream extension)
        upd_rows = [r for r in line_rows if r["Neden"] != "Gün Sonu Aktif Sınır"]
        pts = (
            alt.Chart(pd.DataFrame(upd_rows))
            .mark_point(size=75, filled=True, stroke="#FFFDF8", strokeWidth=1.4)
            .encode(
                x=alt.X("seq:Q"),
                y=alt.Y("Oran:Q"),
                color=alt.Color("Renk:N", scale=color_scale, legend=None),
                tooltip=[
                    alt.Tooltip("seq:Q", title="Bağlantı Sırası", format=","),
                    alt.Tooltip("Renk:N", title="Alarm Sınırı"),
                    alt.Tooltip("Oran:Q", title="Başlangıca Oran (%)", format=".1f"),
                    alt.Tooltip("Deger:Q", title="Gerçek Sınır Değeri", format=".5f"),
                    alt.Tooltip("Neden:N", title="Güncelleme Nedeni"),
                ],
            )
        )
        return _apply_cream_theme(alt.layer(baseline, lines, pts), height=height)

    # Default "color_zones": Layered Green / Yellow / Orange / Red regions over time!
    max_high = max(float(h["tau_high"]) for h in extended)
    y_top = max_high * 1.18

    zone_rows = []
    for h in extended:
        tl = float(h["tau_low"])
        tm = float(h["tau_mid"])
        th = float(h["tau_high"])
        seq = int(h["seq"])
        neden = str(h["reason_tr"])
        zone_rows.extend(
            [
                {"seq": seq, "y0": 0.0, "y1": tl, "Bölge": "Yeşil · Güvenli Alan", "Neden": neden},
                {"seq": seq, "y0": tl, "y1": tm, "Bölge": "Sarı · Dikkat Bölgesi", "Neden": neden},
                {"seq": seq, "y0": tm, "y1": th, "Bölge": "Turuncu · Yüksek Risk", "Neden": neden},
                {"seq": seq, "y0": th, "y1": y_top, "Bölge": "Kırmızı · Kritik Alarm", "Neden": neden},
            ]
        )
    df_z = pd.DataFrame(zone_rows)
    zone_scale = alt.Scale(
        domain=[
            "Yeşil · Güvenli Alan",
            "Sarı · Dikkat Bölgesi",
            "Turuncu · Yüksek Risk",
            "Kırmızı · Kritik Alarm",
        ],
        range=[PALETTE["safe"], PALETTE["yellow"], PALETTE["orange"], PALETTE["red"]],
    )

    areas = (
        alt.Chart(df_z)
        .mark_area(interpolate="step-after", opacity=0.26)
        .encode(
            x=alt.X("seq:Q", title="İncelenen Bağlantı Sırası (Zaman Akışı →)", axis=alt.Axis(format="~s")),
            y=alt.Y("y0:Q", title="Alarm Sınırı (Anomali Skoru)", scale=alt.Scale(domain=[0.0, y_top])),
            y2="y1:Q",
            color=alt.Color("Bölge:N", scale=zone_scale, legend=alt.Legend(title=None, columns=4)),
        )
    )

    # Crisp boundary lines on top of each zone
    df_ext = pd.DataFrame(extended)
    line_specs = [
        ("tau_low", PALETTE["safe"], "Sarı Sınır (Yeşil Üstü)"),
        ("tau_mid", PALETTE["orange"], "Turuncu Sınır"),
        ("tau_high", PALETTE["red"], "Kırmızı Sınır"),
    ]
    layers: list[alt.Chart] = [areas]
    for col_name, col_hex, label_txt in line_specs:
        layers.append(
            alt.Chart(df_ext)
            .mark_line(color=col_hex, strokeWidth=2.5, interpolate="step-after")
            .encode(
                x=alt.X("seq:Q"),
                y=alt.Y(f"{col_name}:Q"),
            )
        )
        df_real = pd.DataFrame([h for h in history])
        layers.append(
            alt.Chart(df_real)
            .mark_point(color=col_hex, size=65, filled=True, stroke="#FFFDF8", strokeWidth=1.3)
            .encode(
                x=alt.X("seq:Q"),
                y=alt.Y(f"{col_name}:Q"),
                tooltip=[
                    alt.Tooltip("seq:Q", title="Bağlantı Sırası", format=","),
                    alt.Tooltip(f"{col_name}:Q", title=label_txt, format=".5f"),
                    alt.Tooltip("reason_tr:N", title="Güncelleme Nedeni"),
                ],
            )
        )

    return _apply_cream_theme(alt.layer(*layers), height=height)
