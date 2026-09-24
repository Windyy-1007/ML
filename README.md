# ViClickbait-2025: reproducible clickbait analysis

Pipeline phân tích và chuẩn bị dữ liệu cho bài toán phát hiện clickbait tiếng Việt.
Repo này tự động tải dữ liệu từ URL công khai, kiểm tra chất lượng dữ liệu, chuẩn hóa
tên cột, tạo stratified split cố định và sinh báo cáo/biểu đồ EDA.

## Nguồn dữ liệu

- Dataset: [ViClickbait-2025 trên GitHub](https://github.com/blanatole/ViClickbait-2025)
- URL mặc định: `https://raw.githubusercontent.com/blanatole/ViClickbait-2025/refs/heads/main/clickbait_dataset_vietnamese.csv`
- Bản phát hành dữ liệu: [Mendeley Data, DOI 10.17632/3wc46bfcjc.1](https://data.mendeley.com/datasets/3wc46bfcjc/1)

Raw data không được commit vào Git. Lệnh pipeline sẽ tải lại khi cần.

## Cài đặt và chạy

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/run_pipeline.py
```

Các artifact chính sau khi chạy:

- `data/raw/viclickbait_2025.csv`: dữ liệu gốc tải từ URL.
- `data/processed/viclickbait_clean.csv`: dữ liệu đã chuẩn hóa/loại bản ghi lỗi.
- `data/processed/split_indices.csv`: index dùng chung cho mọi model.
- `data/processed/train.csv`, `val.csv`, `test.csv`: ba split stratified.
- `reports/data_quality_report.json`: schema, missing, duplicate và label audit.
- `reports/eda_summary.json`, `reports/eda_observations.md`: thống kê và nhận xét.
- `figures/*.png`: biểu đồ EDA.

Muốn tải lại dữ liệu:

```bash
python scripts/run_pipeline.py --force-download
```

## Nguyên tắc reproducibility và chống leakage

- Seed chung là `42`, khai báo trong `config/config.json`.
- Split train/validation/test dùng stratification theo label.
- Bản ghi trùng ID, URL hoặc tiêu đề chuẩn hóa được audit và loại trước khi split.
- `record_id` và `text_key` được kiểm tra không giao nhau giữa các split.
- Mọi model phải đọc `data/processed/split_indices.csv`, không tự chia lại dữ liệu.
- Các metric chính: Accuracy, Precision, Recall, F1 và Macro-F1.

## Cấu trúc repo

```text
config/       cấu hình dùng chung
data/         raw và processed data (không commit dữ liệu)
features/     feature artifacts sinh ra trong các bước sau
figures/      biểu đồ EDA
modules/      mã dùng chung cho data, split, EDA và config
notebooks/    notebook entry points
reports/      báo cáo JSON/Markdown
scripts/      command-line entry points
tests/        kiểm thử pipeline
```

## Thiết lập GitHub

Repo local đã được chuẩn bị để commit và push lên GitHub. Sau khi tạo một remote
trống trên GitHub, chạy:

```bash
git remote add origin https://github.com/<username>/<repo>.git
git add .
git commit -m "Initial reproducible ViClickbait-2025 pipeline"
git branch -M main
git push -u origin main
```

## Citation và license dữ liệu

Hãy cite bài/data article ViClickbait-2025 và tuân thủ license/điều khoản của nguồn
dữ liệu. Code trong repo có thể dùng cho mục đích học tập; dữ liệu gốc thuộc về
các tác giả dataset.
