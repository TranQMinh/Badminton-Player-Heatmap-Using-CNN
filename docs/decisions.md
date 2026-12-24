# Nhật ký quyết định

Biên soạn cho: **Trần Quang Minh – Meloncheo**

Mỗi lần chốt hoặc đổi hướng thì thêm một dòng.

| Ngày | Quyết định | Lý do |
|---|---|---|
| 22/12/2026 | Bỏ YOLO khỏi phần chạy, tự train model tìm chân (FootNet) | Đề không cho dùng model có sẵn để tạo ra kết quả |
| 22/12/2026 | Thêm model tự tìm sân (CourtNet) | Chương trình phải tự chạy, không click tay |
| 23/12/2026 | Hai model, hai bộ nhãn, chung một danh sách chia tập | Tránh cùng một video nằm ở cả train và test |
| 23/12/2026 | Model phải chạy được trên mọi màu sân | Không biết trước màu sân trong video chấm |
| 23/12/2026 | Chỉ tính lúc đang đánh cầu, chỉ đánh đơn, khung 16:9 | Phạm vi của đề bài |
| 23/12/2026 | Làm cho chạy tốt trước, tối ưu 24 FPS sau | Chưa có model chạy đúng thì chưa biết cần tối ưu phần nào |
| 23/12/2026 | Baseline là CNN thường, U-Net để so sánh sau | Đây là phần đã học, dễ giải thích |
| 24/12/2026 | Làm CourtNet trước, train trên ảnh gốc trước ảnh làm giàu | Có mốc để biết làm giàu data giúp được bao nhiêu |
| 24/12/2026 | Thử model trên notebook, chia folder sân và chân | Hai model độc lập, mỗi lần thử có một bản ghi riêng |
| 24/12/2026 | Cửa sổ nền trắng: video 16:9, mũi tên và FPS, heatmap có nền cùng màu sân. Mặc định chỉ hiện nửa sân gần, có danh sách chọn Bên ta, Bên địch, Cả 2 | Đơn giản, dễ so heatmap với video |
| 24/12/2026 | Khâu làm data được dùng mọi công cụ, kể cả model pretrained | Chỉ model và phần chạy mới phải tự train |
| 24/12/2026 | Nhãn chân: mỗi bàn chân một điểm, điểm giữa do code tính. FootNet ra 8 số | Chấm vào chỗ có thật trên ảnh. Khi hai chân dang rộng, điểm giữa rơi vào chỗ sân trống |
