# Dockerfile đóng gói ứng dụng Web & pipeline BTL Khai phá Dữ liệu (CO3029)
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Thư viện hệ thống tối thiểu cho matplotlib / scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt phụ thuộc (mặc định dùng PyTorch CPU wheel để tối ưu dung lượng image)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url ${TORCH_INDEX_URL} "torch>=2.0.0" \
    && python -c "lines=[l.strip() for l in open('requirements.txt') if l.strip() and not l.strip().startswith('#') and not l.strip().startswith('torch')]; open('/tmp/req_no_torch.txt','w').write('\n'.join(lines)+'\n')" \
    && pip install -r /tmp/req_no_torch.txt \
    && rm -f /tmp/req_no_torch.txt

# Sao chép ứng dụng Web (HTML + Streamlit), mã nguồn và 6 tệp mô hình Selected
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/
COPY .streamlit/ ./.streamlit/
COPY streamlit_app.py README.md ./

EXPOSE 8000 8501

# Mặc định khởi chạy trang Web sàng lọc Clinical Studio (http://localhost:8000)
CMD ["python", "-m", "app.main", "--host", "0.0.0.0", "--port", "8000"]
