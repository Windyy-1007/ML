# Nhận xét EDA ViClickbait-2025

> Mọi thống kê về văn bản tính trên tiêu đề **đã bỏ đuôi tên báo** (" - Báo X"), tức đúng phần văn bản mô hình nhìn thấy. Đuôi được phân tích riêng ở mục 13.

## 00 — Làm sạch dữ liệu

- File gốc có **3,414 dòng**; sau làm sạch còn **3,368 dòng** (bỏ 46 dòng).
- Trùng tiêu đề y hệt: 1 dòng. Trùng sau khi bỏ đuôi tên báo: **39 dòng**, chủ yếu là bài Báo Mới đăng lại từ VietNamNet, SaoStar, 24h… Nếu không gộp, hai bản của cùng một bài có thể rơi vào train và test (rò rỉ dữ liệu).
- **7 cặp trùng có nhãn mâu thuẫn** (cùng tiêu đề, một bản clickbait, một bản không) → bỏ cả 14 dòng vì không có nhãn đáng tin. Đây cũng là dấu hiệu nhãn của dataset có nhiễu, nên trần hiệu năng của mọi mô hình bị giới hạn.
- Cột ngày trộn nhiều định dạng; sau khi parse đúng chỉ còn 0 giá trị không đọc được (các dòng trống vốn đã trống trong file gốc).

## 01 — Class distribution

- Dataset có **3,368 mẫu**: clickbait **1,047 (31.1%)**, non-clickbait **2,321**.
- Lớp lệch khoảng 1:2,2 → giữ stratification khi chia tập; metric chính là **Macro-F1** (accuracy của mô hình luôn đoán "non-clickbait" đã là 68.9%).

## 02 — Text length

- Trung bình **13.9 từ / 61.7 ký tự** (median 14 từ / 62 ký tự).
- Theo nhãn: clickbait 14.1 từ, non-clickbait 13.8 từ (62.4 và 61.4 ký tự) → gần như không khác nhau, nên **độ dài không phải tín hiệu phân biệt đáng kể**.

## 03 — Word frequency

- Từ phổ biến nhất: *của*, *công*, *người*, *nam*, *ở*, *có*, *không*, *việt*. Đây là âm tiết (chưa tách từ), gồm hư từ và âm tiết của các cụm phổ biến như *Việt Nam*, *công an*; tần suất chung không cho biết từ nào đặc trưng cho clickbait, xem mục 11–12.
- Nếu không bỏ đuôi tên báo, từ đứng đầu là *báo* (683 lần, sau khi bỏ đuôi còn 167). Phần chênh lệch đến từ đuôi " - Báo X", là artefact của nguồn tổng hợp chứ không phải đặc điểm của tiêu đề.

## 04 — N-gram frequency

- Bigram phổ biến: *việt nam*, *hà nội*, *tp hcm*, *thế giới*, *triệu đồng*, *tỷ đồng* — chủ yếu là địa danh và cụm từ báo chí, gợi ý chủ đề hơn là phong cách viết.
- Vectorizer (BoW/TF-IDF) chỉ được fit trên train để tránh rò rỉ thống kê từ validation/test.

## 05 — Source distribution

- 8 nguồn, lớn nhất là Báo Mới (693 mẫu), nhỏ nhất là Kênh14 (52 mẫu) → cần đọc metric tổng cùng breakdown theo nguồn.

## 06 — Category distribution

- 13 chuyên mục; "Other" chiếm 32.7% nên category là thông tin thô, không đủ tinh để phân tích sâu.

## 07 — Clickbait ratio by source

- Cao nhất: **Kênh14** 76.9% (n=52), **SaoStar** 65.4% (n=283); thấp nhất: **Báo Mới** 19.0% (n=693), **VnExpress** 14.5% (n=608).
- Nhãn phụ thuộc mạnh vào nguồn, nên mô hình có thể học "văn phong của báo" thay vì "clickbait". Khi đánh giá cần báo cáo kết quả theo từng nguồn. Đây là thống kê của mẫu, không phải nhận định về chất lượng biên tập của báo.

## 08 — Clickbait ratio by category

- Cao nhất: **Giải trí & Showbiz** 70.4% (n=233), **Sức khỏe & Đời sống** 57.3% (n=227); thấp nhất: **Tin tức tổng hợp** 4.1% (n=193).
- Nhóm dưới 100 mẫu (Văn hóa & Nghệ thuật (n=65)) có tỷ lệ dao động lớn; nên kèm n khi báo cáo (đã ghi trên hình).

## 09 — Time distribution

- 3,337 mẫu có ngày hợp lệ, từ 2021-11-19 đến 2025-06-23; riêng **2025-06 chiếm 3,152 mẫu (94.5%)** (trục y dùng thang log).
- Dữ liệu tập trung trong vài tuần nên random split không kiểm tra được khả năng tổng quát hóa theo thời gian; nêu đây là giới hạn trong báo cáo.

## 10 — Surface cues by label

- Tín hiệu mạnh (gấp ≥ 2 lần, ≥ 30 tiêu đề):
  - Từ gây tò mò (danh sách tự chọn): 9.4% tiêu đề clickbait so với 0.8% tiêu đề thường (gấp 11.4 lần)
  - Từ chỉ định (này, đây, đó): 3.6% tiêu đề clickbait so với 0.5% tiêu đề thường (gấp 7.7 lần)
  - Dấu ?: 20.6% tiêu đề clickbait so với 3.4% tiêu đề thường (gấp 6.0 lần)
  - Từ để hỏi (gì, ai, nào, vì sao…): 13.9% tiêu đề clickbait so với 2.6% tiêu đề thường (gấp 5.3 lần)
  - Ngoặc kép / ngoặc đơn: 32.5% tiêu đề clickbait so với 11.6% tiêu đề thường (gấp 2.8 lần)
  - Bắt đầu bằng số: 7.3% tiêu đề clickbait so với 2.8% tiêu đề thường (gấp 2.6 lần)
- Tín hiệu ngược (phổ biến hơn ở tiêu đề thường): Có chữ số: 31.7% tiêu đề clickbait so với 40.6% tiêu đề thường. Tiêu đề tin thường hay nêu số liệu cụ thể (ngày, số tiền, số người), nên chữ số không phải dấu hiệu clickbait; riêng số đứng đầu câu (kiểu "5 cách…") thì nghiêng về clickbait.
- Gần như không phân biệt: Dấu hai chấm.
- Hệ quả: **dấu câu mang tín hiệu**, nên dự đoán các preset bỏ dấu câu (`lower_nopunct…`) sẽ kém hơn; đây là giả thuyết để bảng ablation kiểm chứng. Lưu ý: danh sách "từ gây tò mò" do nhóm tự chọn, chỉ mang tính minh họa.

## 11 — Top content words by label

- Clickbait: *người*, *không*, *khi*, *xe*, *nam*, *thế*, *làm*, *con*.
- Non-clickbait: *công*, *nam*, *đồng*, *việt*, *người*, *không*, *báo*, *mới*.
- Hai danh sách trùng nhiều vì tần suất thô bị chi phối bởi chủ đề chung; mục 12 cho thấy rõ khác biệt hơn.

## 12 — Distinctive words (log-odds)

- Nghiêng về clickbait: *sốc*, *cãi*, *ngờ*, *chê*, *hot*, *ngồi*, *này*, *chú*.
- Nghiêng về non-clickbait: *xếp*, *vận*, *phó*, *vinh*, *án*, *tổ*, *tướng*, *xét*.
- "Từ" ở đây là âm tiết (chưa tách từ), ví dụ *ngờ* đến từ *bất ngờ*, *cãi* từ *tranh cãi*. Nhóm clickbait nghiêng về cảm xúc và gây tò mò (*sốc*, *bất ngờ*, *tranh cãi*, *gây chú ý*, *âm thầm*, *thói quen*) và từ chỉ định (*này*); nhóm thường nghiêng về hành chính, thông tin thủ tục (*UBND*, *phường*, *quy hoạch*, *dự án*, *vận hành*, *bảng xếp hạng*).
- Đây là thống kê mô tả trên toàn bộ dữ liệu, không dùng để chọn đặc trưng cho mô hình (tránh rò rỉ từ tập test).

## 13 — Publisher suffix (" - Báo X")

- **678 tiêu đề** có đuôi tên báo; gần như toàn bộ thuộc **Báo Mới (97.8% tiêu đề của nguồn này)**.
- Tỷ lệ clickbait: có đuôi **19.5%** so với không đuôi **34.0%**.
- Nếu giữ đuôi, mô hình có thể học đường tắt "có chữ *Báo …* → không phải clickbait". Vì vậy mọi preset đều bỏ đuôi; preset `lower_keep_suffix` được giữ lại chỉ để đo mức ảnh hưởng của đường tắt này.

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
