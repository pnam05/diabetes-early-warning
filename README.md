# Hệ Thống Cảnh Báo Sớm Nguy Cơ Tiểu Đường (CO3029 - Khai phá Dữ liệu)

Dự án Bài tập lớn môn **Khai phá Dữ liệu (CO3029 - HK261)** — Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách Khoa, ĐHQG-HCM.  
**Đề tài:** Áp dụng quy trình 5 giai đoạn KDD / CRISP-DM xây dựng hệ thống cảnh báo sớm nguy cơ mắc bệnh tiểu đường (gồm Tiền tiểu đường và Tiểu đường) từ dữ liệu khảo sát hành vi sức khỏe **CDC BRFSS 2015**, tích hợp giải thích mô hình khả diễn (**SHAP, LIME, Luật `If-Then`**) và đóng gói **trang Web khảo sát trực tuyến**.

**Sinh viên thực hiện:**
* Nguyễn Bá Nam — MSSV: `2312167` — Lớp: `L01`
* Phan Trần Trung Nam — MSSV: `2312184` — Lớp: `L02`

**Mã nguồn (GitHub):** https://github.com/pnam05/diabetes-early-warning

**Demo trực tuyến:** [Streamlit](https://diabetes-early-warning-fcjcbep4yr5pptd3f2lejw.streamlit.app/) (`https://diabetes-early-warning-fcjcbep4yr5pptd3f2lejw.streamlit.app/`)

---

## 1. Liên kết & Tải nhanh Dữ liệu (`data/`) và Mô hình (`models/`)

Dữ liệu thô/sạch và các checkpoints đã huấn luyện được lưu trữ công khai trên Google Drive:

* **Dữ liệu (`data/` — gồm `raw/` và `processed/`):**  
  https://drive.google.com/drive/folders/1ZUIgEIbEgQ1cO4QuTUbzMaabvK7RCmMs?usp=sharing
* **Mô hình & dự đoán (`models/` — checkpoints `.joblib`, `.pt`, mảng xác suất `.npy`/`.csv`, cấu hình Web App):**  
  https://drive.google.com/drive/folders/1-wnyLl-tX9aoFTJioJHBvnx3-XoNAx8x?usp=sharing

**Tải tự động bằng 1 lệnh (sau khi cài `requirements-dev.txt` để có `gdown`; 6 tệp mô hình `Selected` chạy Web đã có sẵn trong `models/`):**
```bash
python src/download_assets.py
```

---

## 2. Cấu trúc thư mục

```text
DM/
├── app/                                 # Giao diện Web Clinical Studio (HTML/CSS/JS + HTTP Server cổng 8000)
│   ├── main.py                          # HTTP Server đa luồng tích hợp sẵn (ThreadingHTTPServer, cổng 8000)
│   ├── predictor.py                     # Nạp LR + DT + MLP (Selected), Weighted Ensemble, SHAP, Radar & Luật If-Then
│   └── static/index.html                # Giao diện sàng lọc 2 cột trực quan (Gauge F2, SHAP 2 chiều, Radar, Luật)
├── streamlit_app.py                     # Giao diện Web Streamlit đồng bộ thiết kế, sẵn sàng deploy Streamlit Cloud
├── .streamlit/config.toml               # Cấu hình theme giao diện chuẩn y tế cho Streamlit
├── data/
│   ├── raw/                             # 3 tệp dữ liệu gốc BRFSS 2015 từ Kaggle (tải qua download_assets.py)
│   ├── processed/                       # diabetes_full.csv (21 biến) & diabetes_selected.csv (13 biến)
│   ├── link_data.txt                    # Liên kết tải Google Drive cho thư mục data/
│   └── README.md                        # Từ điển dữ liệu chi tiết 22 cột
├── models/                              # 6 tệp mô hình Selected chạy Web ngay + link tải full checkpoints
├── notebooks/
│   ├── 01_eda_feature_selection.ipynb   # EDA, Làm sạch, PCA, Đối chứng SMOTE/Undersampling & Top 13 đặc trưng
│   ├── 02_model_A.ipynb                 # Mô hình A: Logistic Regression (L2, 5-fold OOF CV)
│   ├── 03_model_B.ipynb                 # Mô hình B: Decision Tree CART (GridSearchCV 5-fold, OOF threshold, Luật If-Then)
│   ├── 04_MLP_model.ipynb               # Mô hình C: Baseline MLP PyTorch (Early Stopping, lưu StandardScaler)
│   ├── 05_ensemble_and_evaluation.ipynb # Soft Voting Ensemble (ngưỡng ngoài mẫu sạch), Phân tích lỗi, SHAP & LIME
│   └── figures/                         # Bộ biểu đồ EDA, PCA, Resampling, ROC/PR, SHAP, LIME & minh họa Web App
├── src/
│   ├── metrics.py                       # Chia tập 80:20 (seed=42), tính metrics, tìm ngưỡng F2 & OOF CV
│   └── download_assets.py               # Script tải tự động data/ và models/ từ Google Drive
├── DM_report/                           # Mã nguồn LaTeX báo cáo 5 Chương chuẩn CO3029
├── Report_CO3029.pdf                    # Báo cáo hoàn chỉnh môn Khai phá Dữ liệu (CO3029)
├── requirements.txt                     # Thư viện chạy Web App / Streamlit Cloud (PyTorch CPU gọn nhẹ)
├── requirements-dev.txt                 # Thư viện đầy đủ chạy lại toàn bộ 5 notebooks
├── Dockerfile                           # Đóng gói Docker chạy trực tiếp trang Web (cổng 8000 / 8501)
└── README.md
```

---

## 3. Cài đặt môi trường & Khởi chạy Trang Web Demo

### Cách 1: Python `venv` + `requirements.txt`

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

# 2. Cài đặt thư viện chạy Web App / Streamlit (không cần download_assets.py vì 6 tệp Selected đã có sẵn trong models/)
pip install --upgrade pip
pip install -r requirements.txt

# (Tùy chọn) Nếu cần chạy lại toàn bộ 5 notebooks, cài thêm thư viện dev và tải dữ liệu/checkpoints đầy đủ:
# pip install -r requirements-dev.txt
# python src/download_assets.py

# 3a. Khởi chạy trang Web Streamlit (http://localhost:8501)
streamlit run streamlit_app.py

# 3b. Hoặc khởi chạy trang Web Python thuần (http://127.0.0.1:8000)
python -m app.main --host 127.0.0.1 --port 8000
```

### Cách 2: Trang Web đã deploy trực tuyến trên Streamlit Community Cloud

* **Truy cập trực tiếp bản đã triển khai:** [Streamlit](https://diabetes-early-warning-fcjcbep4yr5pptd3f2lejw.streamlit.app/) (`https://diabetes-early-warning-fcjcbep4yr5pptd3f2lejw.streamlit.app/`)
* Để tự deploy lại: đẩy mã nguồn lên GitHub (`.gitignore` đã giữ lại 6 tệp mô hình `Selected` cần thiết trong `models/` và bỏ qua `data/` nặng), sau đó truy cập [share.streamlit.io](https://share.streamlit.io) $\rightarrow$ **New app** $\rightarrow$ chọn repository, branch và file chính **`streamlit_app.py`** $\rightarrow$ **Deploy**.

### Cách 3: Docker (`Dockerfile`)

```bash
# Build Docker image (PyTorch CPU gọn nhẹ)
docker build -t diabetes-dm .

# Khởi chạy trang Web sàng lọc tại http://localhost:8000
docker run --rm -p 8000:8000 diabetes-dm
```

---

## 4. Chạy lại toàn bộ pipeline Khai phá Dữ liệu (Notebooks `01` $\rightarrow$ `05`)

Mở thư mục `notebooks/` và chạy tuần tự 5 notebook (hoặc bằng dòng lệnh):

```bash
cd notebooks
python -m nbconvert --to notebook --execute --inplace \
  01_eda_feature_selection.ipynb \
  02_model_A.ipynb \
  03_model_B.ipynb \
  04_MLP_model.ipynb \
  05_ensemble_and_evaluation.ipynb
```

Tóm tắt quy trình 5 giai đoạn KDD trong pipeline:
1. **Hiểu dữ liệu & Tiền xử lý (`01_eda_feature_selection.ipynb`):** Gộp Tiền tiểu đường (`1.0`) + Tiểu đường (`2.0`) thành nhãn `1`, lọc 599 ngoại lai `BMI >= 70`, xử lý 4,096 xung đột nhãn biên, giảm chiều **PCA** ($14/21$ thành phần cho $\ge 80\%$ phương sai), đối chứng 5-fold CV giữa `Không cân bằng`, `Class Weight (balanced)`, `RandomUnderSampler` và `SMOTE`, và chọn lọc đa tiêu chí **Top 13 đặc trưng** (`diabetes_selected.csv`).
2. **Mô hình hóa & Tối ưu hóa (`02`, `03`, `04`):** Huấn luyện 3 họ mô hình độc lập (`Logistic Regression`, `Decision Tree CART` với `GridSearchCV` 5-fold, `PyTorch MLP` lưu kèm `StandardScaler`), trích xuất tập luật `If-Then` kèm `Support / Confidence / Lift`.
3. **Đánh giá & Giải thích XAI (`05_ensemble_and_evaluation.ipynb`):** Chọn toàn bộ ngưỡng $F_2$ ngoài mẫu (OOF 5-Fold cho LR & DT; Validation ngoài mẫu sạch cho MLP & Soft Voting Ensemble — không rò rỉ tập Test). Tích hợp **SHAP** (toàn cục & cục bộ) và **LIME** trên Weighted Soft Voting Ensemble.
4. **Đóng gói Ứng dụng Web (`app/`):** Trang Web đơn giản cho người dùng nhập 13 câu trả lời khảo sát (hoặc chọn 3 mẫu thử nhanh) để nhận điểm nguy cơ, lời giải thích SHAP cục bộ và khuyến nghị sức khỏe thời gian thực.

---

## 5. Kết quả kiểm thử tóm tắt (Tập Test cố định $N = 49{,}797$, ngưỡng ngoài mẫu)

| Bộ đặc trưng | Mô hình | Ngưỡng $\tau^*$ | AP (PR-AUC) | ROC-AUC | $F_2$-Score | Recall | Precision | Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (21) | Logistic Regression | 0.42 | 0.4419 | 0.8184 | 0.6261 | 84.17% | 30.92% | 64.14% |
| Full (21) | Decision Tree (OOF) | 0.43 | 0.4357 | 0.8123 | 0.6167 | 84.32% | 29.73% | 61.99% |
| Full (21) | Baseline MLP | 0.46 | **0.4556** | **0.8231** | 0.6302 | 84.29% | **31.36%** | **64.81%** |
| Full (21) | Ensemble (Weighted) | 0.43 | 0.4543 | 0.8226 | **0.6310** | **85.62%** | 30.75% | 63.22% |
| Selected (13) | Logistic Regression | 0.41 | 0.4378 | 0.8150 | 0.6198 | 84.25% | 30.12% | 62.72% |
| Selected (13) | Decision Tree (OOF) | 0.43 | 0.4378 | 0.8128 | 0.6182 | 85.35% | 29.40% | 60.92% |
| Selected (13) | Baseline MLP | 0.44 | **0.4514** | **0.8199** | 0.6244 | 84.23% | **30.69%** | **63.71%** |
| Selected (13) | Ensemble (Weighted) | 0.41 | 0.4504 | 0.8195 | **0.6261** | **86.34%** | 29.82% | 61.25% |
