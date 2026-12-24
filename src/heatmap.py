"""Cộng thời gian VĐV đứng ở từng ô sân (không đếm số mẫu) rồi vẽ heatmap.

Luôn cộng cho cả hai người, mỗi người một bảng riêng. Lựa chọn "Bên ta", "Bên địch", "Cả 2"
chỉ quyết định bảng nào được vẽ, nên đổi lựa chọn giữa chừng không mất dữ liệu.
"Bên ta" là người đứng gần camera (near), "Bên địch" là người ở xa (far).
Nền có màu của sân trong video: lấy median (giá trị đứng giữa) màu các pixel trong sân. Vạch sân màu trắng.

Các trường hợp phải xử lý được:
    - Điểm nằm ngoài sân 6,10 x 13,40 m: VĐV được bước ra ngoài biên, nên chừa lề quanh sân.
    - Chưa có dữ liệu nào: vẽ sân trống, không chia cho 0.
    - Sân màu xanh dương: vùng ít điểm cũng xanh dương, cần viền sáng để không chìm vào nền.
"""

# TODO: nhóm viết
