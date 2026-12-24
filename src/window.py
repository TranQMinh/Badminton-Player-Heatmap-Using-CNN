"""Cửa sổ chương trình: chỉ hiển thị, không chứa model và không tính toán.

Bố cục, nền trắng, càng đơn giản càng tốt:
    - Trái: khung video 16:9. Chưa có video thì hiện nút Browse file.
    - Giữa: mũi tên, bên dưới là FPS.
    - Phải: heatmap, phía trên có danh sách chọn "Bên ta" (mặc định), "Bên địch", "Cả 2".

Các trường hợp phải xử lý được:
    - Bấm Browse file rồi bấm Cancel: giữ nguyên màn hình, không báo lỗi.
    - Chọn file không phải video: báo lỗi trong cửa sổ, cho chọn lại.
    - Video không phải 16:9: thêm viền cho đủ khung, không kéo méo hình.
    - Chưa chạy: FPS hiện "--", heatmap là sân trống.
    - Frame video và heatmap phải là của cùng một thời điểm.
    - Model chạy lâu: cửa sổ vẫn bấm được, không bị đơ.
    - Đóng cửa sổ khi đang chạy: dừng hẳn chương trình, không để chạy ngầm.
"""

# TODO: nhóm viết
