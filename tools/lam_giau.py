"""Làm giàu data (augmentation): tạo thêm ảnh từ ảnh train, kèm nhãn mới.

Đọc  data/court_images.csv, court_points.csv, labels.csv, splits.csv
Ghi  data/aug/<video>_<frame>_<phép>.jpg
     data/court_points_aug.csv   image,video,frame,point,u,v,visible
     data/labels_aug.csv         image,video,frame,side,u1,v1,visible1,u2,v2,visible2,airborne,source

image ghi tương đối so với data/, ví dụ aug/match_17_4590_lat.jpg. video và frame giữ tên ảnh gốc.

Phép làm thay đổi hình thì nhãn phải đổi theo. W, H là cỡ ảnh gốc:
    màu, sáng, mờ, nhiễu    u, v giữ nguyên
    che một ô nhỏ           u, v giữ nguyên. Điểm sân bị che vẫn để visible = 1, vì nhãn gốc cũng
                            chấm cả điểm khuất sau người. Chân bị che hẳn: visible = 0, u và v để trống
    lật ngang               u mới = W - u, v giữ nguyên; điểm sân đổi tên x1 với x5, x2 với x4;
                            hai bàn chân đổi chỗ cho nhau, vì chân 1 luôn là chân bên trái trên ảnh
    cắt từ góc (x0, y0)     u mới = u - x0, v mới = v - y0
    đổi cỡ s lần            u mới = u * s, v mới = v * s
    xoay nhẹ, phối cảnh     nhân điểm với đúng ma trận đã dùng cho ảnh
Điểm rơi ra ngoài ảnh mới: visible = 0, u và v để trống.
Chỉ còn thấy một bàn chân thì ghi nó vào u1, v1, còn u2, v2 để trống.

Ví dụ lật ngang ảnh rộng 1920: chân 1 (900; 860), chân 2 (1000; 850)
    1920 - 900 = 1020, 1920 - 1000 = 920. Nhãn mới: chân 1 (920; 850), chân 2 (1020; 860)

Thứ tự gợi ý: đổi màu sân, rồi cắt và phóng to, cuối cùng mới che một phần.
    - Đổi màu sân: tách người ra trước (được dùng model segmentation có sẵn), chỉ đổi màu mặt sân.
      Vạch sân phải còn trắng và còn nhìn thấy.
    - Dán người để che điểm: cắt gọn theo viền người. Mảnh dán không được dính vạch trắng, vì model sẽ
      tưởng đó là vạch sân. Ảnh có dán người chỉ ghi vào court_points_aug.csv, không ghi vào labels_aug.csv,
      vì người dán thêm có chân mà không có nhãn.
    - Làm thử 30 ảnh, vẽ nhãn lên xem bằng mắt, đúng rồi mới chạy hết.
Không lật dọc: người gần và người xa sẽ đổi chỗ, video thật không có cảnh đó.
"""

# TODO: nhóm viết
