"""
Ứng dụng Web đơn giản dự đoán sớm nguy cơ bệnh Tiểu đường từ câu trả lời khảo sát.
Học phần: Khai phá Dữ liệu (CO3029) - Trường Đại học Bách Khoa, ĐHQG-HCM.

Dùng chuẩn HTTP server đa luồng tích hợp sẵn của Python (ThreadingHTTPServer)
để chạy ổn định trên mọi máy Windows/Linux/Docker mà không phụ thuộc DLL ngoài.

Cách chạy từ thư mục gốc dự án:
    python -m app.main
    python -m app.main --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from app.predictor import DiabetesPredictor

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MAX_BODY_BYTES = 64 * 1024

FIELD_RULES: dict[str, tuple[type, float, float]] = {
    "GenHlth": (int, 1, 5),
    "HighBP": (int, 0, 1),
    "BMI": (float, 12.0, 69.0),
    "HighChol": (int, 0, 1),
    "Age": (int, 1, 13),
    "DiffWalk": (int, 0, 1),
    "PhysHlth": (int, 0, 30),
    "HeartDiseaseorAttack": (int, 0, 1),
    "Income": (int, 1, 8),
    "Education": (int, 1, 6),
    "PhysActivity": (int, 0, 1),
    "Stroke": (int, 0, 1),
    "MentHlth": (int, 0, 30),
}

PREDICTOR: DiabetesPredictor | None = None


def validate_payload(raw: dict[str, Any]) -> dict[str, float]:
    """Kiểm tra hợp lệ toàn bộ 13 câu trả lời khảo sát trước khi dự đoán."""
    if not isinstance(raw, dict):
        raise ValueError("Dữ liệu gửi lên phải ở định dạng JSON object.")

    cleaned: dict[str, float] = {}
    for field, (cast_fn, lo, hi) in FIELD_RULES.items():
        if field not in raw:
            raise ValueError(f"Thiếu trường câu trả lời bắt buộc: {field}")
        raw_val = raw[field]
        if isinstance(raw_val, bool):
            raise ValueError(f"Giá trị không hợp lệ (boolean) cho trường {field}: {raw_val!r}")
        if cast_fn is int and isinstance(raw_val, float) and not raw_val.is_integer():
            raise ValueError(f"Trường {field} phải là số nguyên, nhận được {raw_val!r}")
        try:
            val = cast_fn(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Giá trị không hợp lệ cho trường {field}: {raw_val!r}") from exc
        if not (lo <= val <= hi):
            raise ValueError(f"Trường {field} phải nằm trong khoảng [{lo}, {hi}], nhận được {val}.")
        cleaned[field] = float(val)
    return cleaned


class DiabetesWebHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_path: Path) -> None:
        body = html_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_html(STATIC_DIR / "index.html")
        elif path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model_loaded": PREDICTOR is not None,
                    "threshold": PREDICTOR.threshold if PREDICTOR else None,
                    "weights": PREDICTOR.weights if PREDICTOR else None,
                    "validation_summary": PREDICTOR.test_metrics if PREDICTOR else None,
                },
            )
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Không tìm thấy đường dẫn."})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint không tồn tại."})
            return

        if PREDICTOR is None:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"detail": "Mô hình chưa sẵn sàng."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Thiếu nội dung JSON gửi lên."})
                return
            if length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"detail": f"Dữ liệu gửi lên vượt quá giới hạn {MAX_BODY_BYTES} bytes."},
                )
                return
            raw_bytes = self.rfile.read(length)
            raw_json = json.loads(raw_bytes.decode("utf-8"))
            answers = validate_payload(raw_json)
            result = PREDICTOR.predict_single(answers)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(err)})
        except Exception as exc:  # pragma: no cover
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"detail": f"Lỗi dự đoán: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[WebApp] {self.address_string()} - {format % args}")


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    global PREDICTOR
    print("[WebApp] Đang nạp mô hình Selected (LR + DT + MLP + SHAP)...")
    PREDICTOR = DiabetesPredictor()
    server = ThreadingHTTPServer((host, port), DiabetesWebHandler)
    print(f"[WebApp] Sẵn sàng tại http://{host}:{port} (Ngưỡng cảnh báo F2 = {PREDICTOR.threshold:.2f})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebApp] Đã dừng máy chủ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy trang Web Cảnh báo sớm Tiểu đường (CO3029).")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ host (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng phục vụ (mặc định: 8000)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)
