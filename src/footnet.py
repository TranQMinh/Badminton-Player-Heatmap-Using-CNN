"""Class FootNet và hàm tìm chân.

Vào: một frame BGR đọc từ OpenCV.
Ra: {"near": ((u1, v1), (u2, v2)) hoặc None, "far": ... hoặc None}, là hai bàn chân tính bằng pixel ảnh gốc.

Model ra 8 số: (B, 2, 2, 2) = ảnh, [near, far], [chân bên trái, chân bên phải trên ảnh], (u, v).
Vị trí của người: đổi từng bàn chân ra mét bằng homography rồi lấy trung bình hai điểm.

Chép class model vào đây khi đã chọn được notebook tốt nhất trong notebooks/foot/.
"""

# TODO: nhóm viết
