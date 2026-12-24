# Lấy ảnh từ video và chấm điểm

Cần cài ffmpeg và `pip install -r requirements-label.txt`.

1. Điền `cuts.csv`, mỗi pha cầu một dòng. Xem ví dụ trong `mau/cuts_vi_du.csv`.

| Cột | Ghi gì |
|---|---|
| match | Tên trận, chỉ chữ không dấu và số, ví dụ `tran01` |
| link | Link video hoặc đường dẫn file trên máy |
| start, end | Lúc bắt đầu và kết thúc pha cầu, dạng phút:giây, ví dụ `1:05` |
| court_color | Màu sân |
| split | `train`, `val` hoặc `test`. Một trận chỉ thuộc một tập |

2. Trong thư mục này, chạy `python cat_clip.py cuts.csv`. Ảnh nằm trong `frames/`.
3. Mở `label.html` bằng Chrome, chọn thư mục `frames`, chấm sân và chân (mỗi bàn chân một điểm) rồi bấm Tải CSV.

Chỉ lấy đoạn máy quay đứng yên phía sau sân, đánh đơn. Video và ảnh không được commit.
