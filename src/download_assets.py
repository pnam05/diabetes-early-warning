"""
Tiện ích tải dữ liệu (data/) và mô hình đã huấn luyện (models/) từ Google Drive công khai.
Học phần: Khai phá Dữ liệu (CO3029) - Hệ thống Cảnh báo sớm Nguy cơ Tiểu đường.

Cách chạy từ thư mục gốc dự án:
    python src/download_assets.py
    python src/download_assets.py --only data
    python src/download_assets.py --only models
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gdown

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DRIVE_FOLDERS = {
    "data": {
        "url": "https://drive.google.com/drive/folders/1ZUIgEIbEgQ1cO4QuTUbzMaabvK7RCmMs?usp=sharing",
        "dest": PROJECT_ROOT / "data",
    },
    "models": {
        "url": "https://drive.google.com/drive/folders/1-wnyLl-tX9aoFTJioJHBvnx3-XoNAx8x?usp=sharing",
        "dest": PROJECT_ROOT / "models",
    },
}


def download_folder(name: str, quiet: bool = False) -> None:
    cfg = DRIVE_FOLDERS[name]
    dest: Path = cfg["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[download_assets] Đang tải thư mục '{name}' vào {dest} ...")
    gdown.download_folder(
        url=cfg["url"],
        output=str(dest),
        quiet=quiet,
        use_cookies=False,
    )
    print(f"[download_assets] Hoàn tất tải '{name}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải dữ liệu và checkpoints dự án từ Google Drive."
    )
    parser.add_argument(
        "--only",
        choices=["all", "data", "models"],
        default="all",
        help="Chọn thành phần cần tải (mặc định: all).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Ẩn thanh tiến trình tải xuống.",
    )
    args = parser.parse_args()

    targets = ["data", "models"] if args.only == "all" else [args.only]
    for target in targets:
        download_folder(target, quiet=args.quiet)


if __name__ == "__main__":
    main()
