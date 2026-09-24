# Nhận xét EDA ViClickbait-2025

## 01 — Class distribution

- Dataset có **3,413 mẫu**, trong đó clickbait **1,065 (31.2%)**.
- Tỷ lệ lớp là cơ sở để giữ stratification trong mọi split và nên báo cáo Macro-F1 cùng các metric chính.

## 02 — Text length

- Tiêu đề có trung bình **14.9 từ** và **66.6 ký tự**; median lần lượt là **15.0** và **66.0**.
- Phân bố theo label cho biết liệu độ dài tiêu đề có thể là một tín hiệu bề mặt của clickbait hay không; đây chỉ là tương quan mô tả, không phải bằng chứng nhân quả.

## 03 — Word frequency

- Biểu đồ cho thấy các từ xuất hiện nhiều nhất trong headline sau khi chuẩn hóa khoảng trắng và viết thường.
- Tần suất cao có thể phản ánh chủ đề/source của dataset, vì vậy không nên diễn giải trực tiếp là từ khóa clickbait.

## 04 — N-gram frequency

- Bigram phổ biến giúp nhận diện cụm từ báo chí lặp lại và là đầu vào hữu ích cho TF-IDF/ngram baseline.
- Khi huấn luyện, vectorizer phải fit trên train בלבד để tránh leakage thống kê từ validation/test.

## 05 — Source distribution

- Số mẫu giữa các nguồn có thể không đồng đều; metric tổng thể vì vậy cần được đọc cùng breakdown theo source.

## 06 — Category distribution

- Category có phân bố lệch và một số nhóm có thể rất nhỏ; các nhóm nhỏ cần được xem xét khi diễn giải clickbait ratio.

## 07 — Clickbait ratio by source

- Nguồn có ratio clickbait cao nhất trong dữ liệu là **Kênh14 (76.9%)**.
- Đây là thống kê mô tả của sample hiện có, không kết luận chất lượng biên tập của nguồn.

## 08 — Clickbait ratio by category

- Category có ratio clickbait cao nhất là **Giải trí & Showbiz (70.6%)**.
- Với category ít mẫu, ratio có phương sai lớn; nên kèm sample count khi báo cáo.

## 09 — Time distribution

- Phân bố theo tháng cho biết phạm vi thời gian thu thập và giúp phát hiện concentration theo một giai đoạn.
- Nếu đánh giá khả năng tổng quát hóa theo thời gian, cần cân nhắc time-based holdout riêng thay vì chỉ dùng random split.

## Ví dụ tiêu biểu

### Clickbait

- `article_0060` — Yêu nhau lắm
- `article_0061` — Nhà giàu cũng khóc
- `article_0069` — Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
- `article_0150` — Midu lần đầu tiết lộ bí mật liên quan đến chồng thiếu gia
- `article_0151` — Diệp Lâm Anh gặp sự cố sức khoẻ

### Non-clickbait

- `article_0001` — Sân bay Vinh đóng cửa 6 tháng để nâng cấp
- `article_0002` — 5 người thoát nạn khi ôtô bị lũ cuốn
- `article_0004` — Quy hoạch 9 khu chức năng phía đông TP HCM
- `article_0006` — Tổng Bí thư trao quyết định thành lập Cơ quan Ủy ban Trung ương MTTQ Việt Nam
- `article_0010` — Quốc hội bước vào tuần làm việc cuối cùng của kỳ họp dài kỷ lục
