"""Đọc ảnh và nhãn, dùng chung cho mọi notebook.

Mỗi mẫu trả về:
    ảnh      (3, 288, 512), RGB, giá trị 0 đến 1
    điểm     (20, 2) với sân, (2, 2, 2) với chân: [near, far] x [chân 1, chân 2] x (u/W, v/H)
    visible  (20,) hoặc (2, 2), bằng 0 thì không tính loss điểm đó

Cần nhớ:
    - Chia tập theo data/splits.csv, không chia ngẫu nhiên.
    - visible = 0 thì u, v trống, đọc vào thành NaN. Đổi NaN thành 0 trước khi tính loss, vì NaN x 0 vẫn là NaN.
    - Chân 1 là chân bên trái trên ảnh. Người chỉ thấy một chân thì chân đó luôn ở chỗ chân 1,
      dù nó nằm bên nào: đơn giản nhất là bỏ cả người đó khỏi loss.
    - Lật ngang ảnh lúc train thì phải đổi chỗ chân 1 với chân 2.
    - W, H là kích thước ảnh gốc của chính ảnh đó: data có cả ảnh 1920x1080 lẫn 1280x720.
    - OpenCV đọc ảnh ra BGR, phải đổi sang RGB.
    - Ảnh làm giàu chỉ được thêm vào train.
"""

# TODO: nhóm viết
