"""
Ứng dụng Streamlit — Hệ thống Cảnh báo Sớm Nguy cơ Tiểu đường (CO3029 - Khai phá Dữ liệu).
Đồng bộ thiết kế Clinical Screening Studio 2 cột với app/static/index.html,
tái sử dụng lõi suy luận Ensemble + SHAP + Radar 6 trục + Luật If-Then từ app/predictor.py.

Chạy cục bộ:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

import streamlit as st

from app.predictor import (
    AGE_LABELS,
    EDU_LABELS,
    GENHLTH_LABELS,
    INCOME_LABELS,
    PRESET_PROFILES,
    SELECTED_FEATURES,
    DiabetesPredictor,
    bmi_category_vi,
)

BINARY_YES_NO: dict[int, str] = {0: "Không", 1: "Có"}

MODEL_META: dict[str, tuple[str, str]] = {
    "Logistic Regression": ("Logistic Reg.", "w = 0.35"),
    "Decision Tree": ("Decision Tree", "w = 0.25"),
    "Baseline MLP": ("PyTorch MLP", "w = 0.40"),
    "Weighted Ensemble": ("Tổ hợp Ensemble", "Chốt quyết định"),
}

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
  font-family: 'Be Vietnam Pro', system-ui, -apple-system, sans-serif;
  color: #0f292e;
}
.block-container {
  max-width: 1320px !important;
  padding-top: 1.4rem !important;
  padding-bottom: 2.5rem !important;
}
.stNumberInput, .stSelectbox, .stSlider, .stRadio {
  font-variant-numeric: tabular-nums;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff;
  border: 1px solid #d4e2e3 !important;
  border-radius: 14px !important;
  box-shadow: 0 1px 3px rgba(15, 41, 46, 0.04), 0 8px 24px rgba(15, 41, 46, 0.04);
}
.cs-topbar {
  background: #ffffff;
  border: 1px solid #d4e2e3;
  border-radius: 14px;
  padding: 16px 20px;
  margin-bottom: 18px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}
.cs-brand { display: flex; align-items: center; gap: 14px; }
.cs-mark {
  width: 42px; height: 42px; border-radius: 10px; background: #0d7a75; color: #fff;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.cs-title { font-size: 20px; font-weight: 800; color: #0f292e; line-height: 1.25; margin: 0; }
.cs-sub { font-size: 13px; color: #436168; margin: 2px 0 0; }
.cs-chips { display: flex; flex-wrap: wrap; gap: 8px; font-variant-numeric: tabular-nums; }
.cs-chip {
  background: #edf3f3; border: 1px solid #d4e2e3; border-radius: 8px;
  padding: 5px 10px; font-size: 12px; color: #436168; white-space: nowrap;
}
.cs-chip strong { color: #0f292e; font-weight: 700; }
.cs-sec-head {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin: 14px 0 8px; padding-top: 12px; border-top: 1px solid #d4e2e3;
}
.cs-sec-head.first { margin-top: 4px; padding-top: 0; border-top: none; }
.cs-sec-title { font-size: 15.5px; font-weight: 700; color: #0f292e; display: flex; align-items: center; gap: 8px; }
.cs-step {
  display: inline-flex; width: 23px; height: 23px; align-items: center; justify-content: center;
  border-radius: 6px; background: #e2f3f1; color: #0d7a75; font-size: 12px; font-weight: 800;
}
.cs-badge {
  font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
  background: #edf3f3; border: 1px solid #d4e2e3; color: #436168; font-variant-numeric: tabular-nums;
}
.cs-models {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px;
  margin: 14px 0 16px; font-variant-numeric: tabular-nums;
}
@media (max-width: 640px) { .cs-models { grid-template-columns: repeat(2, 1fr); } }
.cs-mcard {
  background: #edf3f3; border: 1px solid #d4e2e3; border-radius: 8px; padding: 8px 6px; text-align: center;
}
.cs-mcard.ens { background: #e2f3f1; border-color: #0d7a75; }
.cs-mname { font-size: 11px; font-weight: 600; color: #436168; }
.cs-mval { font-size: 16.5px; font-weight: 800; color: #0f292e; margin-top: 2px; }
.cs-mw { font-size: 10.5px; color: #627d84; }
.cs-radar-wrap {
  display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 12px; align-items: center;
}
@media (max-width: 640px) { .cs-radar-wrap { grid-template-columns: 1fr; justify-items: center; } }
.cs-axis-row {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding: 5px 8px; border-radius: 6px; background: #edf3f3; margin-bottom: 5px; font-size: 12px;
}
.cs-axis-row.exceeded { background: #fef5e6; border: 1px solid #f5c97e; }
.cs-shap-row {
  display: grid; grid-template-columns: minmax(140px, 1.15fr) minmax(105px, 1fr) 58px;
  align-items: center; gap: 10px; font-size: 12.5px; margin-bottom: 7px; font-variant-numeric: tabular-nums;
}
.cs-rule-box {
  background: #edf3f3; border: 1px solid #d4e2e3; border-radius: 10px; padding: 12px 14px;
}
.cs-disclaimer {
  margin-top: 14px; padding: 10px 13px; border-radius: 8px;
  background: #edf3f3; border-left: 3px solid #0d7a75; font-size: 12px; color: #436168; line-height: 1.45;
}
</style>
"""


def _bmi_needle_pct(bmi: float) -> float:
    if bmi <= 18.5:
        return max(2.0, ((bmi - 12.0) / 6.5) * 18.0)
    if bmi <= 25.0:
        return 18.0 + ((bmi - 18.5) / 6.5) * 22.0
    if bmi <= 30.0:
        return 40.0 + ((bmi - 25.0) / 5.0) * 20.0
    return min(98.0, 60.0 + ((bmi - 30.0) / 20.0) * 40.0)


def _init_session_state() -> None:
    if "GenHlth" not in st.session_state:
        for k, v in PRESET_PROFILES["healthy"]["values"].items():
            st.session_state[k] = v
        st.session_state["active_preset"] = "healthy"


def _apply_preset(preset_key: str) -> None:
    for k, v in PRESET_PROFILES[preset_key]["values"].items():
        st.session_state[k] = v
    st.session_state["active_preset"] = preset_key
    st.session_state["_needs_predict"] = True


def _sync_bmi_from_hw() -> None:
    h = float(st.session_state.get("height_cm", 170))
    w = float(st.session_state.get("weight_kg", 64.0))
    if h > 0 and w > 0:
        bmi = w / ((h / 100.0) ** 2)
        st.session_state["BMI"] = round(min(69.0, max(12.0, bmi)), 1)


@st.cache_resource(show_spinner="Đang nạp mô hình LR + DT + MLP & SHAP...")
def load_predictor() -> DiabetesPredictor:
    models_dir = Path(__file__).resolve().parent / "models"
    required = [
        "logreg_selected.joblib",
        "decision_tree_selected.joblib",
        "mlp_scaler_selected.joblib",
        "mlp_selected.pt",
        "shap_background_selected.npy",
        "web_app_config.json",
    ]
    missing = [f for f in required if not (models_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Thiếu tệp mô hình trong thư mục models/: "
            + ", ".join(missing)
            + ". Hãy chạy `python src/download_assets.py --only models`."
        )
    return DiabetesPredictor(models_dir=models_dir)


def _build_radar_svg(radar_profile: list[dict[str, Any]], risk_level: str) -> str:
    cx, cy, max_r = 105.0, 96.0, 70.0
    n = len(radar_profile)
    stroke_col = {"low": "#0f7b49", "medium": "#d97706", "high": "#dc2626"}.get(risk_level, "#0d7a75")
    fill_col = {
        "low": "rgba(18,148,88,0.18)",
        "medium": "rgba(217,119,6,0.20)",
        "high": "rgba(220,38,38,0.20)",
    }.get(risk_level, "rgba(13,122,117,0.18)")

    def polar(idx: int, pct: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + (idx * 2.0 * math.pi) / n
        r = (min(100.0, max(0.0, pct)) / 100.0) * max_r
        return cx + r * math.cos(ang), cy + r * math.sin(ang)

    parts: list[str] = ['<svg viewBox="0 0 210 192" width="210" height="192" aria-hidden="true">']
    for pct in (25.0, 50.0, 75.0, 100.0):
        pts = " ".join(f"{polar(i, pct)[0]:.1f},{polar(i, pct)[1]:.1f}" for i in range(n))
        if pct == 50.0:
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#0f292e" stroke-width="1.3" stroke-dasharray="3 3"/>')
        else:
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#d4e2e3" stroke-width="1"/>')

    for i in range(n):
        x2, y2 = polar(i, 100.0)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#dde7e8" stroke-width="1"/>')

    data_pts = " ".join(f"{polar(i, float(ax['score']))[0]:.1f},{polar(i, float(ax['score']))[1]:.1f}" for i, ax in enumerate(radar_profile))
    parts.append(f'<polygon points="{data_pts}" fill="{fill_col}" stroke="{stroke_col}" stroke-width="2"/>')

    short_labels = ["SK chung", "BMI", "Tuổi", "Tim-Mạch", "Thể chất", "Lối sống"]
    for i, ax in enumerate(radar_profile):
        vx, vy = polar(i, float(ax["score"]))
        dot_r = 4.2 if ax["exceeds"] else 3.2
        dot_c = "#dc2626" if ax["exceeds"] else "#0d7a75"
        parts.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="{dot_r}" fill="{dot_c}" stroke="#ffffff" stroke-width="1.4"/>')

        lx, ly = polar(i, 118.0)
        anchor = "end" if lx < cx - 10 else ("start" if lx > cx + 10 else "middle")
        lbl = html.escape(short_labels[i] if i < len(short_labels) else str(ax["axis"]))
        parts.append(f'<text x="{lx:.1f}" y="{ly + 3.0:.1f}" text-anchor="{anchor}" font-size="9.5" font-weight="600" fill="#436168">{lbl}</text>')

    parts.append("</svg>")
    return "".join(parts)


def _render_result(result: dict[str, Any], show_all_shap: bool) -> None:
    level = result["risk_level"]
    palette = {
        "low": ("#e6f6ee", "#96dfbc", "#0f7b49", "#129458"),
        "medium": ("#fef5e6", "#f5c97e", "#9a4706", "#d97706"),
        "high": ("#fdecec", "#f5a6ae", "#b91c1c", "#dc2626"),
    }[level]
    bg, border, fg, fill_col = palette

    flag_txt = (
        "GẮN CỜ SÀNG LỌC SỚM (NHÃN 1 • VƯỢT NGƯỠNG F2)"
        if result["is_at_risk"]
        else "DƯỚI NGƯỠNG CẢNH BÁO (NHÃN 0 • TIẾP TỤC DUY TRÌ)"
    )

    banner_html = (
        f'<div style="background:{bg};border:1px solid {border};color:{fg};border-radius:10px;'
        f'padding:15px 18px;display:flex;justify-content:space-between;align-items:center;gap:12px;">'
        f'<div>'
        f'<div style="font-size:11.5px;font-weight:700;letter-spacing:0.02em;opacity:0.92;">{flag_txt}</div>'
        f'<div style="font-size:17px;font-weight:800;margin-top:3px;">{html.escape(str(result["risk_label"]))}</div>'
        f'<div style="font-size:12.5px;margin-top:4px;opacity:0.92;font-variant-numeric:tabular-nums;">'
        f'Ngưỡng F2 ngoài mẫu: {result["threshold_pct"]:.1f}% &bull; Mức nền quần thể: {result["base_score_pct"]:.1f}%</div>'
        f'</div>'
        f'<div style="font-size:36px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums;">{result["risk_pct"]:.1f}%</div>'
        f'</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)

    risk_w = min(100.0, max(0.0, float(result["risk_pct"])))
    thresh_w = min(100.0, max(0.0, float(result["threshold_pct"])))
    gauge_html = (
        f'<div style="margin:12px 0 8px;">'
        f'<div style="position:relative;height:14px;background:#edf3f3;border:1px solid #d4e2e3;border-radius:999px;">'
        f'<div style="width:{risk_w:.1f}%;height:100%;background:{fill_col};border-radius:999px;"></div>'
        f'<div style="position:absolute;left:{thresh_w:.1f}%;top:-5px;bottom:-5px;width:2.5px;background:#0f292e;">'
        f'<div style="position:absolute;top:18px;transform:translateX(-50%);font-size:11.5px;font-weight:700;'
        f'color:#0f292e;white-space:nowrap;font-variant-numeric:tabular-nums;">Ngưỡng F2: {thresh_w:.1f}%</div>'
        f'</div></div>'
        f'<div style="margin-top:22px;font-size:12px;color:#436168;line-height:1.45;">'
        f'Điểm nguy cơ chuẩn hóa từ mô hình cân bằng lớp (<code>class_weight</code>), dùng để đối chiếu trực tiếp với ngưỡng sàng lọc tối ưu F2 ngoài mẫu (không phải xác suất chẩn đoán tuyệt đối trên tỷ lệ nền 16.02%).'
        f'</div></div>'
    )
    st.markdown(gauge_html, unsafe_allow_html=True)

    mcards = []
    for name, score in result["model_scores"].items():
        short_lbl, w_lbl = MODEL_META.get(name, (name, ""))
        ens_cls = " ens" if name == "Weighted Ensemble" else ""
        mcards.append(
            f'<div class="cs-mcard{ens_cls}">'
            f'<div class="cs-mname">{html.escape(short_lbl)}</div>'
            f'<div class="cs-mval">{float(score):.1f}%</div>'
            f'<div class="cs-mw">{html.escape(w_lbl)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="cs-models">{"".join(mcards)}</div>', unsafe_allow_html=True)

    radar_profile = result.get("radar_profile", [])
    if radar_profile:
        exceeded_cnt = result.get("exceeded_axes_count", sum(1 for x in radar_profile if x["exceeds"]))
        svg_markup = _build_radar_svg(radar_profile, level)
        axis_rows = []
        for ax in radar_profile:
            cls = "cs-axis-row exceeded" if ax["exceeds"] else "cs-axis-row"
            val_col = "#9a4706;font-weight:700;" if ax["exceeds"] else "#436168;"
            axis_rows.append(
                f'<div class="{cls}">'
                f'<span style="font-weight:600;color:#0f292e;">{html.escape(str(ax["axis"]))}</span>'
                f'<span style="color:{val_col}font-size:11.5px;">{html.escape(str(ax["detail"]))}</span>'
                f'</div>'
            )
        radar_section = (
            f'<div class="cs-sec-head">'
            f'<div class="cs-sec-title">Hồ sơ Radar 6 trục chỉ số sức khỏe</div>'
            f'<span class="cs-badge">{exceeded_cnt}/6 trục vượt ngưỡng chuẩn</span>'
            f'</div>'
            f'<div class="cs-radar-wrap">'
            f'<div>{svg_markup}</div>'
            f'<div style="width:100%;font-variant-numeric:tabular-nums;">{"".join(axis_rows)}</div>'
            f'</div>'
        )
        st.markdown(radar_section, unsafe_allow_html=True)

    st.markdown(
        f'<div class="cs-sec-head">'
        f'<div class="cs-sec-title">Giải thích cục bộ SHAP (Phân kỳ âm / dương)</div>'
        f'<span class="cs-badge">Nền: {result["base_score_pct"]:.1f}%</span>'
        f'</div>'
        f'<div style="font-size:12px;color:#436168;margin-bottom:8px;">'
        f'Nhánh trái <strong style="color:#0f7b49">xanh (-)</strong> giúp giảm nguy cơ; nhánh phải <strong style="color:#b91c1c">đỏ (+)</strong> đẩy tăng nguy cơ.'
        f'</div>',
        unsafe_allow_html=True,
    )

    items = result.get("all_contributions", result["contributions"]) if show_all_shap else result["contributions"]
    max_abs = max((abs(float(c["impact_pct"])) for c in items), default=1.0) or 1.0
    shap_rows = []
    for c in items:
        pct = float(c["impact_pct"])
        half_w = min(49.0, (abs(pct) / max_abs) * 49.0)
        is_pos = pct >= 0
        left_pct = 50.0 if is_pos else (50.0 - half_w)
        bar_col = "#dc2626" if is_pos else "#129458"
        txt_col = "#b91c1c" if is_pos else "#0f7b49"
        sign = "+" if is_pos else ""
        disp = html.escape(str(c.get("value_display", c["value"])))
        lbl = html.escape(str(c["label"]))
        shap_rows.append(
            f'<div class="cs-shap-row">'
            f'<div style="min-width:0;line-height:1.25;">'
            f'<strong style="display:block;color:#0f292e;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{lbl}</strong>'
            f'<span style="display:block;color:#627d84;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{disp}</span>'
            f'</div>'
            f'<div style="position:relative;height:12px;background:#edf3f3;border-radius:6px;overflow:hidden;">'
            f'<div style="position:absolute;left:50%;top:0;bottom:0;width:1.5px;background:#94a3b8;z-index:2;"></div>'
            f'<div style="position:absolute;top:1px;bottom:1px;left:{left_pct:.1f}%;width:{max(1.5, half_w):.1f}%;background:{bar_col};border-radius:4px;"></div>'
            f'</div>'
            f'<div style="text-align:right;font-weight:700;color:{txt_col};">{sign}{pct:.1f}%</div>'
            f'</div>'
        )
    st.markdown("".join(shap_rows), unsafe_allow_html=True)

    rule = result.get("matched_rule")
    if rule:
        rule_html = (
            f'<div class="cs-sec-head">'
            f'<div class="cs-sec-title">Đối chiếu Tập luật If-Then (CART độ sâu 3)</div>'
            f'<span class="cs-badge">Luật #{rule["rule_rank"]} &bull; Lift {rule["lift"]:.2f}&times;</span>'
            f'</div>'
            f'<div class="cs-rule-box">'
            f'<div style="font-size:12.5px;font-weight:600;color:#0f292e;margin-bottom:8px;">'
            f'NẾU ({html.escape(str(rule["condition_vi"]))}) &rArr; <strong>{html.escape(str(rule["conclusion_vi"]))}</strong></div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;font-size:11.5px;font-variant-numeric:tabular-nums;">'
            f'<span style="padding:3px 8px;border-radius:6px;background:#fff;border:1px solid #d4e2e3;color:#436168;">'
            f'Độ tin cậy thực tế: <strong style="color:#0f292e;">{rule["confidence_pct"]:.2f}%</strong></span>'
            f'<span style="padding:3px 8px;border-radius:6px;background:#fff;border:1px solid #d4e2e3;color:#436168;">'
            f'Độ nâng Lift: <strong style="color:#0f292e;">{rule["lift"]:.2f}&times;</strong> (so với nền 16.02%)</span>'
            f'<span style="padding:3px 8px;border-radius:6px;background:#fff;border:1px solid #d4e2e3;color:#436168;">'
            f'Độ phủ Test: <strong style="color:#0f292e;">{rule["support_pct"]:.2f}%</strong> ({int(rule["test_samples"]):,} mẫu)</span>'
            f'</div></div>'
        )
        st.markdown(rule_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="cs-sec-head"><div class="cs-sec-title">Khuyến nghị hành động cá nhân hóa</div></div>',
        unsafe_allow_html=True,
    )
    for rec in result["recommendations"]:
        st.markdown(f"- {rec}")

    st.markdown(
        '<div class="cs-disclaimer">'
        '<strong>Lưu ý y khoa:</strong> Công cụ chỉ phục vụ sàng lọc tham khảo ban đầu từ dữ liệu khảo sát cộng đồng tự khai báo (CDC BRFSS 2015), '
        '<strong>không thay thế chẩn đoán lâm sàng</strong> hoặc xét nghiệm máu (FPG, HbA1c) của bác sĩ chuyên khoa.'
        '</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Hệ thống Cảnh báo Sớm Nguy cơ Tiểu đường — CO3029",
        layout="wide",
    )
    _init_session_state()
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)

    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Không thể khởi tạo mô hình: {exc}")
        st.stop()

    m = predictor.test_metrics or {}
    n_test = int(m.get("TP", 0)) + int(m.get("FN", 0)) + int(m.get("FP", 0)) + int(m.get("TN", 0))
    n_test_str = f"{n_test:,} mẫu" if n_test > 0 else "49,797 mẫu"
    recall_str = f"{float(m.get('Recall', 0.8634)) * 100:.1f}%"
    auc_str = f"{float(m.get('ROC_AUC', 0.8195)):.3f}"
    thresh_str = f"{predictor.threshold * 100:.1f}%"

    st.markdown(
        f'<div class="cs-topbar">'
        f'<div class="cs-brand">'
        f'<div class="cs-mark" aria-hidden="true">'
        f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M22 12h-4l-3 9L9 3l-3 9H2"></path></svg></div>'
        f'<div>'
        f'<h1 class="cs-title">Hệ thống Cảnh báo Sớm Nguy cơ Tiểu đường</h1>'
        f'<p class="cs-sub">Sàng lọc không xâm lấn 13 chỉ số khảo sát CDC BRFSS 2015 kết hợp giải thích XAI đa tầng (CO3029)</p>'
        f'</div></div>'
        f'<div class="cs-chips">'
        f'<span class="cs-chip">Tập Test độc lập: <strong>{n_test_str}</strong></span>'
        f'<span class="cs-chip">Độ nhạy Recall: <strong>{recall_str}</strong></span>'
        f'<span class="cs-chip">ROC-AUC: <strong>{auc_str}</strong></span>'
        f'<span class="cs-chip">Ngưỡng tối ưu F2: <strong>{thresh_str}</strong></span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    col_intake, col_report = st.columns([7.0, 5.4], gap="large")

    with col_intake:
        with st.container(border=True):
            st.markdown("**Mẫu hồ sơ lâm sàng đối chứng nhanh:**")
            p_cols = st.columns(3)
            p_cols[0].button(
                "Người khỏe mạnh",
                use_container_width=True,
                on_click=_apply_preset,
                args=("healthy",),
            )
            p_cols[1].button(
                "Cận biên tiền tiểu đường",
                use_container_width=True,
                on_click=_apply_preset,
                args=("prediabetes",),
            )
            p_cols[2].button(
                "Nguy cơ cao đa bệnh nền",
                use_container_width=True,
                on_click=_apply_preset,
                args=("highrisk",),
            )

            cur_bmi_preview = float(st.session_state.get("BMI", 22.1))
            st.markdown(
                f'<div class="cs-sec-head">'
                f'<div class="cs-sec-title"><span class="cs-step">1</span> Chỉ số cơ thể &amp; Tự cảm nhận sức khỏe</div>'
                f'<span class="cs-badge">BMI {cur_bmi_preview:.1f} &bull; {bmi_category_vi(cur_bmi_preview)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.radio(
                "1. Bạn tự đánh giá sức khỏe tổng quát hiện tại ở mức nào?",
                options=list(GENHLTH_LABELS.keys()),
                format_func=lambda k: GENHLTH_LABELS[k],
                horizontal=True,
                key="GenHlth",
            )

            st.selectbox(
                "2. Nhóm tuổi hiện tại của bạn (mốc tầm soát chuẩn ADA bắt đầu từ 45 tuổi)",
                options=list(AGE_LABELS.keys()),
                format_func=lambda k: f"Nhóm {k} — {AGE_LABELS[k]}",
                key="Age",
            )

            b1, b2, b3 = st.columns(3)
            with b1:
                st.number_input(
                    "Chiều cao (cm)",
                    min_value=100,
                    max_value=230,
                    step=1,
                    key="height_cm",
                    on_change=_sync_bmi_from_hw,
                )
            with b2:
                st.number_input(
                    "Cân nặng (kg)",
                    min_value=30.0,
                    max_value=220.0,
                    step=0.5,
                    key="weight_kg",
                    on_change=_sync_bmi_from_hw,
                )
            with b3:
                cur_bmi = float(st.session_state.get("BMI", 22.1))
                st.number_input(
                    f"3. BMI (12–69) [{bmi_category_vi(cur_bmi)}]",
                    min_value=12.0,
                    max_value=69.0,
                    step=0.1,
                    key="BMI",
                )

            needle_left = _bmi_needle_pct(float(st.session_state.get("BMI", 22.1)))
            st.markdown(
                f'<div style="margin:2px 0 12px;">'
                f'<div style="position:relative;height:9px;display:grid;grid-template-columns:18fr 22fr 20fr 40fr;gap:2px;">'
                f'<div style="background:#60a5fa;border-radius:999px 0 0 999px;"></div>'
                f'<div style="background:#16a34a;"></div>'
                f'<div style="background:#f59e0b;"></div>'
                f'<div style="background:#dc2626;border-radius:0 999px 999px 0;"></div>'
                f'<div style="position:absolute;left:{needle_left:.1f}%;top:-4px;width:10px;height:17px;border-radius:4px;'
                f'background:#0f292e;border:2px solid #fff;transform:translateX(-50%);"></div>'
                f'</div>'
                f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#627d84;margin-top:4px;font-variant-numeric:tabular-nums;">'
                f'<span>&lt;18.5 Thiếu cân</span><span>18.5–24.9 Bình thường</span><span>25.0–29.9 Thừa cân</span><span>&ge;30.0 Béo phì</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            h1, h2 = st.columns(2)
            with h1:
                st.slider(
                    "4. Số ngày mệt mỏi / ốm thể chất (30 ngày qua)",
                    min_value=0,
                    max_value=30,
                    step=1,
                    key="PhysHlth",
                )
            with h2:
                st.slider(
                    "5. Số ngày căng thẳng tinh thần (30 ngày qua)",
                    min_value=0,
                    max_value=30,
                    step=1,
                    key="MentHlth",
                )

            active_flags = sum(
                int(st.session_state.get(k, 0))
                for k in ("HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke", "DiffWalk")
            )
            act_txt = "Có vận động" if int(st.session_state.get("PhysActivity", 1)) == 1 else "Ít vận động"
            st.markdown(
                f'<div class="cs-sec-head">'
                f'<div class="cs-sec-title"><span class="cs-step">2</span> Tiền sử tim mạch – chuyển hóa &amp; Vận động</div>'
                f'<span class="cs-badge">{active_flags}/5 bệnh nền &bull; {act_txt}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            with m1:
                st.radio(
                    "6. Từng được chẩn đoán Huyết áp cao?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="HighBP",
                )
                st.radio(
                    "8. Tiền sử Bệnh mạch vành / Nhồi máu cơ tim?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="HeartDiseaseorAttack",
                )
                st.radio(
                    "10. Gặp khó khăn khi đi bộ hoặc leo cầu thang?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="DiffWalk",
                )
            with m2:
                st.radio(
                    "7. Từng được chẩn đoán Mỡ máu (Cholesterol) cao?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="HighChol",
                )
                st.radio(
                    "9. Tiền sử từng bị Đột quỵ?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="Stroke",
                )
                st.radio(
                    "11. Có tập thể dục ngoài công việc (30 ngày qua)?",
                    options=[0, 1],
                    format_func=lambda k: BINARY_YES_NO[k],
                    horizontal=True,
                    key="PhysActivity",
                )

            st.markdown(
                '<div class="cs-sec-head">'
                '<div class="cs-sec-title"><span class="cs-step">3</span> Đặc điểm kinh tế – xã hội</div>'
                '<span class="cs-badge">Thang chuẩn BRFSS</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            s1, s2 = st.columns(2)
            with s1:
                st.selectbox(
                    "12. Trình độ học vấn cao nhất",
                    options=list(EDU_LABELS.keys()),
                    format_func=lambda k: f"Mức {k} — {EDU_LABELS[k]}",
                    key="Education",
                )
            with s2:
                st.selectbox(
                    "13. Thu nhập hộ gia đình hằng năm",
                    options=list(INCOME_LABELS.keys()),
                    format_func=lambda k: f"Mức {k} — {INCOME_LABELS[k]}",
                    key="Income",
                )

            a1, a2 = st.columns([4, 1.3])
            submit_clicked = a1.button(
                "Phân tích & Giải thích nguy cơ",
                type="primary",
                use_container_width=True,
            )
            a2.button(
                "Đặt lại",
                use_container_width=True,
                on_click=_apply_preset,
                args=("healthy",),
            )

    should_predict = (
        submit_clicked
        or st.session_state.pop("_needs_predict", False)
        or "last_result" not in st.session_state
    )
    if should_predict:
        answers = {feat: float(st.session_state[feat]) for feat in SELECTED_FEATURES}
        with st.spinner("Đang tính toán dự đoán & giải thích SHAP..."):
            st.session_state["last_result"] = predictor.predict_single(answers)

    with col_report:
        with st.container(border=True):
            top_r1, top_r2 = st.columns([3, 1.4])
            top_r1.markdown("**Phiếu Kết quả Sàng lọc & Giải thích XAI**")
            show_all_shap = top_r2.checkbox("Đủ 13 biến SHAP", value=False)
            _render_result(st.session_state["last_result"], show_all_shap=show_all_shap)


if __name__ == "__main__":
    main()
