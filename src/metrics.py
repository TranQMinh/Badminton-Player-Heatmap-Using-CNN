"""Thước đo dùng chung, để số của hai người so được với nhau.

Sai số = khoảng cách trung bình giữa điểm đoán và nhãn, tính bằng pixel trên ảnh 512x288, chỉ tính điểm visible = 1.
Với chân, mỗi bàn chân là một điểm.

Ví dụ kiểm tra: đoán (0,50; 0,40), nhãn (0,51; 0,42).
    ngang 0,01 x 512 = 5,12    dọc 0,02 x 288 = 5,76    sai số = căn(5,12² + 5,76²) = 7,71 px
"""

# TODO: nhóm viết
