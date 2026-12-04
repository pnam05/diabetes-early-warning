"""
Module suy luận mô hình, giải thích cục bộ SHAP, hồ sơ Radar 6 trục và khớp Luật If-Then
cho Hệ thống Cảnh báo sớm Nguy cơ Tiểu đường (CO3029 - Khai phá Dữ liệu).

Sử dụng bộ 13 đặc trưng chọn lọc (Selected) với 3 mô hình thành phần (Logistic Regression,
Decision Tree CART, PyTorch MLP) kết hợp bằng Weighted Soft Voting Ensemble.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

SELECTED_FEATURES = [
    "GenHlth",
    "HighBP",
    "BMI",
    "HighChol",
    "Age",
    "DiffWalk",
    "PhysHlth",
    "HeartDiseaseorAttack",
    "Income",
    "Education",
    "PhysActivity",
    "Stroke",
    "MentHlth",
]

FEATURE_LABELS_VI = {
    "GenHlth": "Sức khỏe tổng quát",
    "HighBP": "Huyết áp cao",
    "BMI": "Chỉ số khối cơ thể (BMI)",
    "HighChol": "Mỡ máu (Cholesterol) cao",
    "Age": "Nhóm tuổi",
    "DiffWalk": "Khó đi bộ / leo cầu thang",
    "PhysHlth": "Số ngày mệt mỏi thể chất",
    "HeartDiseaseorAttack": "Tiền sử bệnh tim mạch",
    "Income": "Thu nhập hộ gia đình",
    "Education": "Trình độ học vấn",
    "PhysActivity": "Vận động thể chất",
    "Stroke": "Tiền sử đột quỵ",
    "MentHlth": "Số ngày căng thẳng tinh thần",
}

GENHLTH_LABELS: dict[int, str] = {
    1: "Xuất sắc (1/5)",
    2: "Rất tốt (2/5)",
    3: "Tốt (3/5)",
    4: "Khá / Trung bình (4/5)",
    5: "Kém (5/5)",
}

AGE_LABELS: dict[int, str] = {
    1: "18–24 tuổi",
    2: "25–29 tuổi",
    3: "30–34 tuổi",
    4: "35–39 tuổi",
    5: "40–44 tuổi",
    6: "45–49 tuổi",
    7: "50–54 tuổi",
    8: "55–59 tuổi",
    9: "60–64 tuổi",
    10: "65–69 tuổi",
    11: "70–74 tuổi",
    12: "75–79 tuổi",
    13: "Từ 80 tuổi",
}

EDU_LABELS: dict[int, str] = {
    1: "Chưa đi học / Mẫu giáo",
    2: "Tiểu học / THCS",
    3: "Chưa tốt nghiệp THPT",
    4: "Tốt nghiệp THPT / GED",
    5: "Cao đẳng / ĐH dở dang",
    6: "Tốt nghiệp Đại học+",
}

INCOME_LABELS: dict[int, str] = {
    1: "Dưới $10,000",
    2: "$10,000 – $15,000",
    3: "$15,000 – $20,000",
    4: "$20,000 – $25,000",
    5: "$25,000 – $35,000",
    6: "$35,000 – $50,000",
    7: "$50,000 – $75,000",
    8: "Từ $75,000 trở lên",
}

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "healthy": {
        "title": "Người khỏe mạnh",
        "subtitle": "35–39 tuổi, BMI 22.1, vận động đều",
        "values": {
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
    },
    "prediabetes": {
        "title": "Cận biên tiền tiểu đường",
        "subtitle": "55–59 tuổi, BMI 29.1, tăng HA & mỡ máu",
        "values": {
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
    },
    "highrisk": {
        "title": "Nguy cơ cao đa bệnh nền",
        "subtitle": "70–74 tuổi, BMI 35.3, bệnh mạch vành",
        "values": {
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
    },
}


def bmi_category_vi(bmi: float) -> str:
    if bmi < 18.5:
        return "Thiếu cân"
    if bmi < 25.0:
        return "Bình thường"
    if bmi < 30.0:
        return "Thừa cân"
    return "Béo phì"


def format_feature_value(feature: str, value: float) -> str:
    """Chuyển mã số thô BRFSS sang nhãn ngôn ngữ tự nhiên tiếng Việt cho bảng SHAP."""
    iv = int(round(float(value)))
    if feature == "GenHlth":
        return GENHLTH_LABELS.get(iv, str(iv))
    if feature == "Age":
        return AGE_LABELS.get(iv, str(iv))
    if feature == "Education":
        return EDU_LABELS.get(iv, str(iv))
    if feature == "Income":
        return INCOME_LABELS.get(iv, str(iv))
    if feature == "BMI":
        return f"{float(value):.1f} kg/m² ({bmi_category_vi(float(value))})"
    if feature in ("PhysHlth", "MentHlth"):
        return f"{iv} ngày / tháng"
    if feature in ("HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke", "DiffWalk", "PhysActivity"):
        return "Có" if iv == 1 else "Không"
    return str(value)


def evaluate_decision_rule(answers: dict[str, float]) -> dict[str, Any]:
    """
    Đối chiếu hồ sơ cá nhân với 8 nút lá phân lớp If-Then của cây quyết định CART nông (độ sâu 3)
    đã kiểm định độc lập trên N_test = 49,797 mẫu (Bảng 5 — Mục 4.3 báo cáo CO3029, tỷ lệ nền 16.02%).
    """
    high_bp = float(answers["HighBP"]) > 0.5
    gen_poor = float(answers["GenHlth"]) > 2.5
    bmi = float(answers["BMI"])
    age = float(answers["Age"])

    if high_bp:
        if gen_poor:
            if bmi > 30.5:
                return {
                    "rule_rank": 1,
                    "leaf_id": 14,
                    "condition_vi": "Huyết áp cao = Có  ∧  Sức khỏe chung ≥ 3 (Tốt → Kém)  ∧  BMI > 30.5",
                    "conclusion_vi": "Nhóm nguy cơ rất cao (Nhãn 1)",
                    "is_high_risk_leaf": True,
                    "test_samples": 6131,
                    "support_pct": 12.31,
                    "confidence_pct": 43.74,
                    "lift": 2.73,
                }
            return {
                "rule_rank": 2,
                "leaf_id": 13,
                "condition_vi": "Huyết áp cao = Có  ∧  Sức khỏe chung ≥ 3 (Tốt → Kém)  ∧  BMI ≤ 30.5",
                "conclusion_vi": "Nhóm nguy cơ tăng cao (Nhãn 1)",
                "is_high_risk_leaf": True,
                "test_samples": 7414,
                "support_pct": 14.89,
                "confidence_pct": 27.72,
                "lift": 1.73,
            }
        if bmi > 29.5:
            return {
                "rule_rank": 3,
                "leaf_id": 11,
                "condition_vi": "Huyết áp cao = Có  ∧  Sức khỏe chung ≤ 2 (Rất tốt/Xuất sắc)  ∧  BMI > 29.5",
                "conclusion_vi": "Nhóm nguy cơ trung bình–cao (Nhãn 1)",
                "is_high_risk_leaf": True,
                "test_samples": 2857,
                "support_pct": 5.74,
                "confidence_pct": 22.23,
                "lift": 1.39,
            }
        return {
            "rule_rank": 5,
            "leaf_id": 10,
            "condition_vi": "Huyết áp cao = Có  ∧  Sức khỏe chung ≤ 2 (Rất tốt/Xuất sắc)  ∧  BMI ≤ 29.5",
            "conclusion_vi": "Nhóm nguy cơ dưới nền quần thể (Nhãn 0)",
            "is_high_risk_leaf": False,
            "test_samples": 5080,
            "support_pct": 10.20,
            "confidence_pct": 10.98,
            "lift": 0.69,
        }

    if gen_poor:
        if age > 5.5:
            return {
                "rule_rank": 4,
                "leaf_id": 7,
                "condition_vi": "Huyết áp cao = Không  ∧  Sức khỏe chung ≥ 3 (Tốt → Kém)  ∧  Tuổi ≥ 45",
                "conclusion_vi": "Nhóm nguy cơ cận biên (Nhãn 1)",
                "is_high_risk_leaf": True,
                "test_samples": 7277,
                "support_pct": 14.61,
                "confidence_pct": 16.82,
                "lift": 1.05,
            }
        return {
            "rule_rank": 6,
            "leaf_id": 6,
            "condition_vi": "Huyết áp cao = Không  ∧  Sức khỏe chung ≥ 3 (Tốt → Kém)  ∧  Tuổi < 45",
            "conclusion_vi": "Nhóm nguy cơ thấp (Nhãn 0)",
            "is_high_risk_leaf": False,
            "test_samples": 2907,
            "support_pct": 5.84,
            "confidence_pct": 6.57,
            "lift": 0.41,
        }

    if age > 8.5:
        return {
            "rule_rank": 7,
            "leaf_id": 4,
            "condition_vi": "Huyết áp cao = Không  ∧  Sức khỏe chung ≤ 2 (Rất tốt/Xuất sắc)  ∧  Tuổi ≥ 60",
            "conclusion_vi": "Nhóm nguy cơ thấp ở người lớn tuổi (Nhãn 0)",
            "is_high_risk_leaf": False,
            "test_samples": 6065,
            "support_pct": 12.18,
            "confidence_pct": 6.27,
            "lift": 0.39,
        }
    return {
        "rule_rank": 8,
        "leaf_id": 3,
        "condition_vi": "Huyết áp cao = Không  ∧  Sức khỏe chung ≤ 2 (Rất tốt/Xuất sắc)  ∧  Tuổi < 60",
        "conclusion_vi": "Nhóm bảo vệ tối ưu (Nhãn 0)",
        "is_high_risk_leaf": False,
        "test_samples": 12066,
        "support_pct": 24.23,
        "confidence_pct": 2.09,
        "lift": 0.13,
    }


def build_radar_profile(answers: dict[str, float]) -> list[dict[str, Any]]:
    """
    Chuẩn hóa 13 câu trả lời thành 6 trục nguy cơ y sinh trên thang [0, 100].
    Mốc 50.0 là ngưỡng cảnh báo chuẩn cho mọi trục (điểm > 50 nghĩa là vượt ngưỡng cần lưu ý).
    """
    gen = int(round(float(answers["GenHlth"])))
    gen_score = {1: 12.0, 2: 32.0, 3: 58.0, 4: 80.0, 5: 100.0}.get(gen, 50.0)

    bmi = float(answers["BMI"])
    if bmi < 18.5:
        bmi_score = 42.0
    elif bmi < 25.0:
        bmi_score = 18.0 + ((bmi - 18.5) / 6.5) * 30.0
    elif bmi < 30.0:
        bmi_score = 52.0 + ((bmi - 25.0) / 5.0) * 23.0
    else:
        bmi_score = min(100.0, 76.0 + ((bmi - 30.0) / 15.0) * 24.0)

    age = int(round(float(answers["Age"])))
    if age <= 5:
        age_score = 14.0 + (age - 1) * 7.5
    else:
        age_score = min(98.0, 55.0 + (age - 6) * 6.1)

    cm_flags = [
        int(round(float(answers["HighBP"]))),
        int(round(float(answers["HighChol"]))),
        int(round(float(answers["HeartDiseaseorAttack"]))),
        int(round(float(answers["Stroke"]))),
    ]
    cm_count = sum(cm_flags)
    if cm_count == 0:
        cm_score = 12.0
    elif cm_count == 1:
        cm_score = 56.0 if cm_flags[0] == 1 else 53.0
    elif cm_count == 2:
        cm_score = 78.0
    elif cm_count == 3:
        cm_score = 92.0
    else:
        cm_score = 100.0

    diff_walk = int(round(float(answers["DiffWalk"])))
    phys_days = float(answers["PhysHlth"])
    ment_days = float(answers["MentHlth"])
    burden_score = min(
        100.0,
        10.0 + (45.0 if diff_walk == 1 else 0.0) + (phys_days / 30.0) * 45.0 + (ment_days / 30.0) * 20.0,
    )

    active = int(round(float(answers["PhysActivity"])))
    income = int(round(float(answers["Income"])))
    edu = int(round(float(answers["Education"])))
    lifestyle_score = min(
        100.0,
        10.0 + (44.0 if active == 0 else 0.0) + (8 - income) * 4.2 + (6 - edu) * 3.2,
    )

    axes = [
        {
            "axis": "Sức khỏe chung",
            "score": round(gen_score, 1),
            "threshold": 50.0,
            "exceeds": gen_score > 50.0,
            "detail": GENHLTH_LABELS.get(gen, str(gen)),
        },
        {
            "axis": "Chỉ số BMI",
            "score": round(bmi_score, 1),
            "threshold": 50.0,
            "exceeds": bmi >= 25.0,
            "detail": f"{bmi:.1f} kg/m² ({bmi_category_vi(bmi)})",
        },
        {
            "axis": "Độ tuổi",
            "score": round(age_score, 1),
            "threshold": 50.0,
            "exceeds": age >= 6,
            "detail": AGE_LABELS.get(age, str(age)),
        },
        {
            "axis": "Tim mạch – Mỡ máu",
            "score": round(cm_score, 1),
            "threshold": 50.0,
            "exceeds": cm_count >= 1,
            "detail": f"{cm_count}/4 bệnh nền",
        },
        {
            "axis": "Thể chất & Vận động khó",
            "score": round(burden_score, 1),
            "threshold": 50.0,
            "exceeds": burden_score > 50.0,
            "detail": "Khó đi lại" if diff_walk == 1 else f"{int(phys_days)} ngày mệt/tháng",
        },
        {
            "axis": "Lối sống & Bảo vệ XH",
            "score": round(lifestyle_score, 1),
            "threshold": 50.0,
            "exceeds": lifestyle_score > 50.0,
            "detail": (
                "Ít vận động"
                if active == 0
                else ("Có vận động • Bảo vệ XH thấp" if lifestyle_score > 50.0 else "Có tập thể dục")
            ),
        },
    ]
    return axes


class DiabetesMLP(nn.Module):
    """Kiến trúc MLP đồng bộ tuyệt đối với notebooks/04_MLP_model.ipynb."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DiabetesPredictor:
    """Nạp checkpoints bộ Selected (13 biến), dự đoán xác suất và giải thích SHAP cục bộ."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self.config = self._load_config()
        self.features: list[str] = self.config.get("features", SELECTED_FEATURES)
        self.weights: dict[str, float] = self.config.get(
            "weights", {"logreg": 0.35, "dt": 0.25, "mlp": 0.40}
        )
        self.threshold: float = float(self.config.get("threshold", 0.41))
        self.test_metrics: dict[str, Any] = self.config.get("test_metrics_selected", {})
        self._shap_lock = threading.Lock()

        # 1. Nạp 3 mô hình bộ Selected (13 đặc trưng)
        self.logreg = joblib.load(self.models_dir / "logreg_selected.joblib")
        self.dt = joblib.load(self.models_dir / "decision_tree_selected.joblib")
        self.mlp_scaler = joblib.load(self.models_dir / "mlp_scaler_selected.joblib")

        self.mlp = DiabetesMLP(len(self.features))
        state = torch.load(
            self.models_dir / "mlp_selected.pt", map_location="cpu", weights_only=True
        )
        self.mlp.load_state_dict(state)
        self.mlp.eval()

        # 2. Nạp tập nền đại diện để tính SHAP cục bộ cho Weighted Ensemble
        bg_path = self.models_dir / "shap_background_selected.npy"
        if bg_path.exists():
            self.background = np.load(bg_path)
        else:
            self.background = np.array(
                [[2, 0, 26, 0, 7, 0, 0, 0, 6, 5, 1, 0, 0]], dtype=float
            )

        self.explainer = shap.PermutationExplainer(
            self.predict_ensemble_batch,
            self.background,
            seed=42,
        )

    def _load_config(self) -> dict[str, Any]:
        cfg_path = self.models_dir / "web_app_config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _to_dataframe(self, X: np.ndarray | pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[self.features].copy()
        return pd.DataFrame(np.asarray(X, dtype=float), columns=self.features)

    def predict_components(self, X: np.ndarray | pd.DataFrame) -> dict[str, np.ndarray]:
        df = self._to_dataframe(X)
        p_lr = self.logreg.predict_proba(df)[:, 1]
        p_dt = self.dt.predict_proba(df)[:, 1]
        X_sc = self.mlp_scaler.transform(df)
        with torch.no_grad():
            logits = self.mlp(torch.tensor(X_sc, dtype=torch.float32))
            p_mlp = torch.sigmoid(logits).numpy()
            if p_mlp.ndim == 0:
                p_mlp = np.array([float(p_mlp)])
        p_ens = (
            self.weights["logreg"] * p_lr
            + self.weights["dt"] * p_dt
            + self.weights["mlp"] * p_mlp
        )
        return {
            "logreg": np.asarray(p_lr, dtype=float),
            "dt": np.asarray(p_dt, dtype=float),
            "mlp": np.asarray(p_mlp, dtype=float),
            "ensemble": np.asarray(p_ens, dtype=float),
        }

    def predict_ensemble_batch(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["ensemble"]

    def build_recommendations(self, answers: dict[str, float], risk_score: float) -> list[str]:
        recs: list[str] = []
        thr_pct = f"{self.threshold * 100:.1f}%"
        if risk_score >= self.threshold:
            recs.append(
                f"Điểm sàng lọc vượt ngưỡng F2 ({thr_pct}): nên chủ động xét nghiệm đường huyết lúc đói (FPG) hoặc HbA1c tại cơ sở y tế để xác nhận sớm giai đoạn tiền tiểu đường / tiểu đường."
            )
        else:
            recs.append(
                f"Điểm sàng lọc hiện nằm dưới ngưỡng cảnh báo ({thr_pct}): tiếp tục duy trì lối sống cân bằng và kiểm tra đường huyết định kỳ hằng năm."
            )

        bmi = float(answers["BMI"])
        if bmi >= 30:
            recs.append(
                f"Chỉ số BMI ở ngưỡng béo phì ({bmi:.1f} kg/m²): giảm 5–10% cân nặng kết hợp hạn chế tinh bột tinh chế và đồ uống có đường giúp cải thiện rõ rệt độ nhạy insulin."
            )
        elif bmi >= 25:
            recs.append(
                f"Chỉ số BMI ở ngưỡng thừa cân ({bmi:.1f} kg/m²): nên điều chỉnh khẩu phần năng lượng và đưa BMI dần về vùng chuẩn 18.5–24.9 kg/m²."
            )

        if int(answers["HighBP"]) == 1 or int(answers["HighChol"]) == 1:
            recs.append(
                "Có tiền sử tăng huyết áp hoặc rối loạn mỡ máu: cần theo dõi sát huyết áp/lipid máu, giảm muối (<5g/ngày), hạn chế chất béo bão hòa và tuân thủ hướng dẫn điều trị của bác sĩ."
            )

        if int(answers["HeartDiseaseorAttack"]) == 1 or int(answers["Stroke"]) == 1:
            recs.append(
                "Có bệnh sử tim mạch / đột quỵ: thuộc nhóm nguy cơ tim mạch – chuyển hóa cao, cần tầm soát đồng thời đường huyết và chức năng thận theo lịch hẹn chuyên khoa."
            )

        if int(answers["PhysActivity"]) == 0:
            recs.append(
                "Chưa duy trì vận động thể chất trong 30 ngày qua: khuyến nghị đạt tối thiểu 150 phút/tuần vận động nhịp điệu vừa phải (đi bộ nhanh, đạp xe, bơi lội)."
            )

        if int(answers["GenHlth"]) >= 4 or float(answers["PhysHlth"]) >= 14:
            recs.append(
                "Tự cảm nhận sức khỏe chung hoặc số ngày mệt mỏi thể chất ở mức đáng lưu ý: nên khám tổng quát để rà soát các rối loạn chuyển hóa tiềm ẩn."
            )

        return recs

    def predict_single(self, answers: dict[str, float]) -> dict[str, Any]:
        row = np.array([[float(answers[f]) for f in self.features]], dtype=float)
        comps = self.predict_components(row)
        p_ens = float(comps["ensemble"][0])
        is_at_risk = p_ens >= self.threshold

        if p_ens < self.threshold:
            risk_level = "low"
            risk_label = "Nguy cơ thấp — Dưới ngưỡng sàng lọc"
        elif p_ens < 0.65:
            risk_level = "medium"
            risk_label = "Cảnh báo sớm — Nguy cơ trung bình, cần tầm soát"
        else:
            risk_level = "high"
            risk_label = "Cảnh báo sớm — Nguy cơ cao, khuyến nghị xét nghiệm sớm"

        with self._shap_lock:
            shap_exp = self.explainer(row, max_evals=150)
        shap_vals = shap_exp.values[0]
        base_val = float(shap_exp.base_values[0])

        contributions = []
        for idx, feat in enumerate(self.features):
            val = float(answers[feat])
            sv = float(shap_vals[idx])
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS_VI.get(feat, feat),
                    "value": val,
                    "value_display": format_feature_value(feat, val),
                    "shap_value": round(sv, 4),
                    "impact_pct": round(sv * 100.0, 2),
                }
            )
        contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

        radar_profile = build_radar_profile(answers)
        exceeded_axes = sum(1 for item in radar_profile if item["exceeds"])

        return {
            "risk_score": round(p_ens, 4),
            "risk_pct": round(p_ens * 100.0, 1),
            "threshold": round(self.threshold, 2),
            "threshold_pct": round(self.threshold * 100.0, 1),
            "is_at_risk": is_at_risk,
            "risk_level": risk_level,
            "risk_label": risk_label,
            "base_score_pct": round(base_val * 100.0, 1),
            "model_weights": self.weights,
            "model_scores": {
                "Logistic Regression": round(float(comps["logreg"][0]) * 100.0, 1),
                "Decision Tree": round(float(comps["dt"][0]) * 100.0, 1),
                "Baseline MLP": round(float(comps["mlp"][0]) * 100.0, 1),
                "Weighted Ensemble": round(p_ens * 100.0, 1),
            },
            "contributions": contributions[:8],
            "all_contributions": contributions,
            "radar_profile": radar_profile,
            "exceeded_axes_count": exceeded_axes,
            "matched_rule": evaluate_decision_rule(answers),
            "recommendations": self.build_recommendations(answers, p_ens),
            "validation_summary": self.test_metrics,
        }
