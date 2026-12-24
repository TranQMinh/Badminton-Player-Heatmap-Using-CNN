"""Mở chương trình.

    python run.py              mở cửa sổ, bấm Browse file để chọn video
    python run.py video.mp4    mở cửa sổ và chạy luôn video đó

File này chỉ nối các phần trong src/: court -> footnet -> tracking -> heatmap -> window.
Cách vẽ cửa sổ nằm ở src/window.py, cách vẽ heatmap nằm ở src/heatmap.py.

Các trường hợp phải xử lý được:
    - Không mở được video, hoặc đường dẫn có dấu, có khoảng trắng: báo lỗi rõ ràng.
    - Video không ghi FPS (đọc ra 0): dùng 30.
    - Frame đầu chưa tìm được sân: thử tiếp các frame sau, chưa vẽ heatmap.
    - Frame sau mất sân: dùng lại homography gần nhất, vì máy quay đứng yên.
    - Máy không có GPU: tự chuyển sang CPU.
    - Xử lý chậm hơn video: bỏ frame cũ, luôn lấy frame mới nhất.
    - Hết video: lưu heatmap ra file ảnh.
    - Đang chạy mà chọn video khác: xóa homography, vị trí chân và heatmap cũ rồi mới chạy.
"""

# TODO: nhóm viết
raise SystemExit("run.py chưa được viết")
