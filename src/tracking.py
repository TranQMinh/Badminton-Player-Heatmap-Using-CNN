"""Làm mượt vị trí chân (mét) theo thời gian. Không dùng frame tương lai.

Các trường hợp phải xử lý được:
    - Một frame không thấy chân: giữ vị trí gần nhất trong thời gian ngắn, quá lâu thì ngừng cộng heatmap.
    - Điểm nhảy xa bất thường so với frame trước: bỏ, vì người không chạy nhanh như vậy.
    - VĐV nhảy: điểm bị đẩy ra xa camera, không cộng vào heatmap.
"""

# TODO: nhóm viết
