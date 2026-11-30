"""
Ứng dụng Streamlit Cảnh báo sớm Nguy cơ Bệnh Tiểu đường (CO3029 - Khai phá Dữ liệu).
Tái sử dụng lõi suy luận & giải thích SHAP từ app/predictor.py trên bộ 13 đặc trưng Selected.

Chạy cục bộ:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from app.predictor import SELECTED_FEATURES, DiabetesPredictor

GENHLTH_OPTIONS: dict[int, str] = {
    1: "1 — Xuất sắc (Excellent)",
    2: "2 — Rất tốt (Very Good)",
    3: "3 — Tốt (Good)",
    4: "4 — Khá / Trung bình (Fair)",
    5: "5 — Kém (Poor)",
}

AGE_OPTIONS: dict[int, str] = {
    1: "18 – 24 tuổi",
    2: "25 – 29 tuổi",
    3: "30 – 34 tuổi",
    4: "35 – 39 tuổi",
    5: "40 – 44 tuổi",
    6: "45 – 49 tuổi",
    7: "50 – 54 tuổi",
    8: "55 – 59 tuổi",
    9: "60 – 64 tuổi",
    10: "65 – 69 tuổi",
    11: "70 – 74 tuổi",
    12: "75 – 79 tuổi",
    13: "80 tuổi trở lên",
}

EDU_OPTIONS: dict[int, str] = {
    1: "1 — Chưa đi học / Mẫu giáo",
    2: "2 — Tiểu học / THCS",
    3: "3 — Chưa tốt nghiệp THPT",
    4: "4 — Tốt nghiệp THPT / GED",
    5: "5 — Cao đẳng / Đại học dở dang",
    6: "6 — Tốt nghiệp Đại học trở lên",
}

INCOME_OPTIONS: dict[int, str] = {
    1: "1 — Dưới $10,000",
    2: "2 — $10,000 – $15,000",
    3: "3 — $15,000 – $20,000",
    4: "4 — $20,000 – $25,000",
    5: "5 — $25,000 – $35,000",
    6: "6 — $35,000 – $50,000",
    7: "7 — $50,000 – $75,000",
    8: "8 — Từ $75,000 trở lên",
}

PRESETS: dict[str, dict[str, float | int]] = {
    "healthy": {
        "GenHlth": 2,
        "Age": 4,
        "height_cm": 170,
        "weight_kg": 64.0,
        "BMI": 22.1,
        "PhysHlth": 0,
        "MentHlth": 1,
        "HighBP": 0,
        "HighChol": 0,
        "HeartDiseaseorAttack": 0,
        "Stroke": 0,
        "DiffWalk": 0,
        "PhysActivity": 1,
        "Education": 6,
        "Income": 7,
    },
    "prediabetes": {
        "GenHlth": 3,
        "Age": 8,
        "height_cm": 168,
        "weight_kg": 82.0,
        "BMI": 29.1,
        "PhysHlth": 5,
        "MentHlth": 4,
        "HighBP": 1,
        "HighChol": 1,
        "HeartDiseaseorAttack": 0,
        "Stroke": 0,
        "DiffWalk": 0,
        "PhysActivity": 0,
        "Education": 5,
        "Income": 5,
    },
    "highrisk": {
        "GenHlth": 5,
        "Age": 11,
        "height_cm": 165,
        "weight_kg": 96.0,
        "BMI": 35.3,
        "PhysHlth": 20,
        "MentHlth": 10,
        "HighBP": 1,
        "HighChol": 1,
        "HeartDiseaseorAttack": 1,
        "Stroke": 0,
        "DiffWalk": 1,
        "PhysActivity": 0,
        "Education": 3,
        "Income": 2,
    },
}

BINARY_YES_NO: dict[int, str] = {0: "Không", 1: "Có"}


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Thiếu cân"
    if bmi < 25.0:
        return "Bình thường"
    if bmi < 30.0:
        return "Thừa cân"
    return "Béo phì"


def _init_session_state() -> None:
    if "GenHlth" not in st.session_state:
        for k, v in PRESETS["healthy"].items():
            st.session_state[k] = v


def _apply_preset(preset_key: str) -> None:
    for k, v in PRESETS[preset_key].items():
        st.session_state[k] = v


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


def _render_result(result: dict[str, Any]) -> None:
    level = result["risk_level"]
    palette = {
        "low": ("#dcfce7", "#86efac", "#15803d", "#16a34a"),
        "medium": ("#fef3c7", "#fcd34d", "#b45309", "#d97706"),
        "high": ("#fee2e2", "#fca5a5", "#b91c1c", "#dc2626"),
    }[level]
    bg, border, fg, fill_col = palette

    conclusion = (
        "Gắn cờ sàng lọc sớm (Nhãn 1)" if result["is_at_risk"] else "Không gắn cờ (Nhãn 0)"
    )

    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid {border}; color:{fg};
                    border-radius:12px; padding:18px 20px; margin:12px 0 10px;
                    display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;">
          <div>
            <div style="font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.4px;">
              Kết quả sàng lọc (Weighted Ensemble)
            </div>
            <div style="font-size:19px; font-weight:800; margin-top:3px;">
              {html.escape(str(result["risk_label"]))}
            </div>
            <div style="font-size:13px; opacity:0.92; margin-top:4px;">
              Ngưỡng cảnh báo tối ưu F2: {result["threshold_pct"]:.1f}% &bull; Kết luận: {conclusion}
            </div>
          </div>
          <div style="font-size:38px; font-weight:800; line-height:1;">
            {result["risk_pct"]:.1f}%
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Lưu ý diễn giải: Tỷ lệ % ở đây là điểm nguy cơ chuẩn hóa từ mô hình cân bằng lớp "
        f"(chưa hiệu chỉnh theo tỷ lệ nền dân số 16.02%), dùng để đối chiếu với ngưỡng sàng lọc "
        f"tối ưu F2 ({result['threshold_pct']:.1f}%) chứ không phải xác suất chẩn đoán tuyệt đối."
    )

    risk_w = min(100.0, max(0.0, float(result["risk_pct"])))
    thresh_w = min(100.0, max(0.0, float(result["threshold_pct"])))
    st.markdown(
        f"""
        <div style="position:relative; height:14px; background:#e2e8f0; border-radius:999px; margin:10px 0 28px;">
          <div style="width:{risk_w:.1f}%; height:100%; background:{fill_col}; border-radius:999px;"></div>
          <div style="position:absolute; left:{thresh_w:.1f}%; top:-5px; bottom:-5px; width:2px; background:#0f172a;">
            <div style="position:absolute; top:20px; transform:translateX(-50%); font-size:11.5px;
                        font-weight:700; color:#334155; white-space:nowrap;">
              Ngưỡng: {thresh_w:.1f}%
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    for col, (name, score) in zip(cols, result["model_scores"].items()):
        col.metric(label=name, value=f"{score:.1f}%")

    st.subheader("Giải thích các câu trả lời ảnh hưởng mạnh nhất (SHAP cục bộ)")
    st.markdown(
        f"Thanh <span style='color:#dc2626;font-weight:700'>màu đỏ (+)</span> biểu thị yếu tố làm tăng điểm nguy cơ; "
        f"thanh <span style='color:#16a34a;font-weight:700'>màu xanh (-)</span> biểu thị yếu tố giúp giảm điểm nguy cơ "
        f"so với mức nền quần thể (**{result['base_score_pct']:.1f}%**).",
        unsafe_allow_html=True,
    )

    contribs = result["contributions"]
    max_abs = max((abs(c["impact_pct"]) for c in contribs), default=1.0) or 1.0
    rows_html = []
    for c in contribs:
        pct = float(c["impact_pct"])
        width = min(100.0, (abs(pct) / max_abs) * 100.0)
        sign = "+" if pct >= 0 else ""
        bar_col = "#dc2626" if pct >= 0 else "#16a34a"
        txt_col = "#dc2626" if pct >= 0 else "#15803d"
        val_disp = int(c["value"]) if float(c["value"]).is_integer() else round(float(c["value"]), 1)
        rows_html.append(
            f"""
            <div style="display:grid; grid-template-columns:210px 1fr 68px; align-items:center; gap:10px;
                        font-size:13px; margin-bottom:8px;">
              <div><strong>{html.escape(str(c["label"]))}</strong>
                <span style="color:#64748b">(= {val_disp})</span></div>
              <div style="height:10px; background:#f1f5f9; border-radius:6px; overflow:hidden;">
                <div style="width:{width:.1f}%; height:100%; background:{bar_col}; border-radius:6px;"></div>
              </div>
              <div style="text-align:right; font-weight:700; color:{txt_col};">{sign}{pct:.1f}%</div>
            </div>
            """
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)

    st.subheader("Khuyến nghị sức khỏe ban đầu")
    for rec in result["recommendations"]:
        st.markdown(f"- {rec}")

    st.info(
        "**Lưu ý y khoa:** Hệ thống được huấn luyện trên dữ liệu khảo sát cộng đồng tự khai báo "
        "(CDC BRFSS 2015), chỉ đóng vai trò công cụ sàng lọc tham khảo ban đầu và **không thay thế "
        "chẩn đoán lâm sàng** hay xét nghiệm sinh hóa (HbA1c, đường huyết lúc đói) của bác sĩ."
    )


def main() -> None:
    st.set_page_config(
        page_title="Cảnh Báo Sớm Nguy Cơ Tiểu Đường — CO3029",
        page_icon="🩺",
        layout="centered",
    )
    _init_session_state()

    st.markdown(
        """
        <div style="text-align:center; margin-bottom:10px;">
          <span style="display:inline-block; background:#dbeafe; color:#1e40af; font-size:12px;
                       font-weight:700; padding:4px 12px; border-radius:999px; letter-spacing:0.4px;">
            KHAI PHÁ DỮ LIỆU (CO3029) &bull; CDC BRFSS 2015
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.title("Cảnh Báo Sớm Nguy Cơ Bệnh Tiểu Đường")
    st.caption(
        "Trả lời 13 câu hỏi khảo sát sức khỏe dưới đây để hệ thống mô hình tổ hợp "
        "(Logistic Regression + Decision Tree + MLP) dự đoán mức nguy cơ và giải thích các yếu tố ảnh hưởng bằng SHAP."
    )

    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Không thể khởi tạo mô hình: {exc}")
        st.stop()

    st.markdown("**Điền nhanh mẫu thử:**")
    p_cols = st.columns(3)
    p_cols[0].button("Người khỏe mạnh", use_container_width=True, on_click=_apply_preset, args=("healthy",))
    p_cols[1].button(
        "Nguy cơ tiền tiểu đường", use_container_width=True, on_click=_apply_preset, args=("prediabetes",)
    )
    p_cols[2].button(
        "Nguy cơ cao đa bệnh nền", use_container_width=True, on_click=_apply_preset, args=("highrisk",)
    )

    st.divider()
    st.subheader("1. Chỉ số cơ thể & Tự đánh giá sức khỏe")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox(
            "1. Bạn tự đánh giá sức khỏe tổng quát ở mức nào?",
            options=list(GENHLTH_OPTIONS.keys()),
            format_func=lambda k: GENHLTH_OPTIONS[k],
            key="GenHlth",
        )
    with c2:
        st.selectbox(
            "2. Nhóm tuổi hiện tại của bạn",
            options=list(AGE_OPTIONS.keys()),
            format_func=lambda k: AGE_OPTIONS[k],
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
            f"3. BMI (12 – 69) [{bmi_category(cur_bmi)}]",
            min_value=12.0,
            max_value=69.0,
            step=0.1,
            key="BMI",
        )

    h1, h2 = st.columns(2)
    with h1:
        st.number_input(
            "4. Số ngày sức khỏe thể chất không tốt (30 ngày qua)",
            min_value=0,
            max_value=30,
            step=1,
            key="PhysHlth",
        )
    with h2:
        st.number_input(
            "5. Số ngày căng thẳng / bất ổn tinh thần (30 ngày qua)",
            min_value=0,
            max_value=30,
            step=1,
            key="MentHlth",
        )

    st.subheader("2. Tiền sử bệnh lý nền & Vận động")
    m1, m2 = st.columns(2)
    with m1:
        st.radio(
            "6. Đã từng được chẩn đoán Huyết áp cao?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="HighBP",
        )
        st.radio(
            "8. Có tiền sử Bệnh mạch vành hoặc Nhồi máu cơ tim?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="HeartDiseaseorAttack",
        )
        st.radio(
            "10. Có gặp khó khăn khi đi bộ hoặc leo cầu thang?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="DiffWalk",
        )
    with m2:
        st.radio(
            "7. Đã từng được chẩn đoán Mỡ máu (Cholesterol) cao?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="HighChol",
        )
        st.radio(
            "9. Có tiền sử từng bị Đột quỵ?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="Stroke",
        )
        st.radio(
            "11. Có tập thể dục / vận động ngoài công việc (30 ngày qua)?",
            options=[0, 1],
            format_func=lambda k: BINARY_YES_NO[k],
            horizontal=True,
            key="PhysActivity",
        )

    st.subheader("3. Đặc điểm kinh tế – xã hội")
    s1, s2 = st.columns(2)
    with s1:
        st.selectbox(
            "12. Trình độ học vấn cao nhất",
            options=list(EDU_OPTIONS.keys()),
            format_func=lambda k: EDU_OPTIONS[k],
            key="Education",
        )
    with s2:
        st.selectbox(
            "13. Mức thu nhập hộ gia đình hằng năm (thang BRFSS)",
            options=list(INCOME_OPTIONS.keys()),
            format_func=lambda k: INCOME_OPTIONS[k],
            key="Income",
        )

    a1, a2 = st.columns([4, 1])
    submit_clicked = a1.button("Dự đoán nguy cơ", type="primary", use_container_width=True)
    a2.button("Đặt lại", use_container_width=True, on_click=_apply_preset, args=("healthy",))

    if submit_clicked:
        answers = {feat: float(st.session_state[feat]) for feat in SELECTED_FEATURES}
        with st.spinner("Đang tính toán dự đoán & giải thích SHAP..."):
            st.session_state["last_result"] = predictor.predict_single(answers)

    if "last_result" in st.session_state:
        st.divider()
        _render_result(st.session_state["last_result"])


if __name__ == "__main__":
    main()
