"""
Module suy luận mô hình và giải thích cục bộ SHAP cho trang Web Cảnh báo sớm Tiểu đường (CO3029).
Sử dụng bộ 13 đặc trưng chọn lọc (Selected) với 3 mô hình thành phần (Logistic Regression,
Decision Tree, PyTorch MLP) kết hợp bằng Weighted Soft Voting Ensemble.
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
    "BMI": "Chỉ số BMI",
    "HighChol": "Mỡ máu (Cholesterol) cao",
    "Age": "Nhóm tuổi",
    "DiffWalk": "Khó đi lại / leo cầu thang",
    "PhysHlth": "Số ngày mệt mỏi thể chất",
    "HeartDiseaseorAttack": "Tiền sử bệnh tim mạch",
    "Income": "Thu nhập hộ gia đình",
    "Education": "Trình độ học vấn",
    "PhysActivity": "Vận động thể chất",
    "Stroke": "Tiền sử đột quỵ",
    "MentHlth": "Số ngày bất ổn tinh thần",
}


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
            # Fallback nếu chưa sinh background từ notebook 05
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
        if risk_score >= self.threshold:
            recs.append(
                "Điểm nguy cơ vượt ngưỡng cảnh báo sớm: bạn nên chủ động khám tầm soát đường huyết lúc đói (FPG) hoặc xét nghiệm HbA1c tại cơ sở y tế."
            )
        else:
            recs.append(
                "Điểm nguy cơ hiện ở mức thấp so với ngưỡng cảnh báo: tiếp tục duy trì lối sống lành mạnh và kiểm tra sức khỏe định kỳ mỗi năm."
            )

        bmi = float(answers["BMI"])
        if bmi >= 30:
            recs.append(
                f"Chỉ số BMI hiện ở mức béo phì ({bmi:.1f} kg/m²): giảm 5–10% cân nặng thông qua chế độ ăn giảm tinh bột tinh chế giúp giảm đáng kể kháng insulin."
            )
        elif bmi >= 25:
            recs.append(
                f"Chỉ số BMI ở ngưỡng thừa cân ({bmi:.1f} kg/m²): nên kiểm soát khẩu phần và theo dõi cân nặng hướng về vùng 18.5–24.9."
            )

        if int(answers["HighBP"]) == 1 or int(answers["HighChol"]) == 1:
            recs.append(
                "Tiền sử tăng huyết áp / mỡ máu cao là yếu tố đồng hành mật thiết với tiểu đường tuýp 2: cần tuân thủ phác đồ kiểm soát huyết áp, mỡ máu và giảm muối/chất béo bão hòa."
            )

        if int(answers["PhysActivity"]) == 0:
            recs.append(
                "Bạn chưa duy trì vận động thể chất trong 30 ngày qua: khuyến nghị tập thể dục cường độ trung bình ít nhất 150 phút/tuần (đi bộ nhanh, đạp xe, bơi lội)."
            )

        if int(answers["GenHlth"]) >= 4 or float(answers["PhysHlth"]) >= 14:
            recs.append(
                "Tự đánh giá sức khỏe tổng quát hoặc thể chất đang ở mức kém: nên trao đổi trực tiếp với bác sĩ để đánh giá toàn diện các yếu tố chuyển hóa."
            )

        return recs

    def predict_single(self, answers: dict[str, float]) -> dict[str, Any]:
        row = np.array([[float(answers[f]) for f in self.features]], dtype=float)
        comps = self.predict_components(row)
        p_ens = float(comps["ensemble"][0])
        is_at_risk = p_ens >= self.threshold

        if p_ens < self.threshold:
            risk_level = "low"
            risk_label = "Nguy cơ thấp (Chưa vượt ngưỡng cảnh báo)"
        elif p_ens < 0.65:
            risk_level = "medium"
            risk_label = "Cảnh báo sớm: Nguy cơ trung bình – cần tầm soát"
        else:
            risk_level = "high"
            risk_label = "Cảnh báo sớm: Nguy cơ cao – khuyến nghị xét nghiệm sớm"

        # Giải thích cục bộ SHAP cho cá nhân này (bảo vệ đa luồng bằng Lock)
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
                    "shap_value": round(sv, 4),
                    "impact_pct": round(sv * 100.0, 2),
                }
            )
        contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

        return {
            "risk_score": round(p_ens, 4),
            "risk_pct": round(p_ens * 100.0, 1),
            "threshold": round(self.threshold, 2),
            "threshold_pct": round(self.threshold * 100.0, 1),
            "is_at_risk": is_at_risk,
            "risk_level": risk_level,
            "risk_label": risk_label,
            "base_score_pct": round(base_val * 100.0, 1),
            "model_scores": {
                "Logistic Regression": round(float(comps["logreg"][0]) * 100.0, 1),
                "Decision Tree": round(float(comps["dt"][0]) * 100.0, 1),
                "Baseline MLP": round(float(comps["mlp"][0]) * 100.0, 1),
                "Weighted Ensemble": round(p_ens * 100.0, 1),
            },
            "contributions": contributions[:8],
            "recommendations": self.build_recommendations(answers, p_ens),
        }
