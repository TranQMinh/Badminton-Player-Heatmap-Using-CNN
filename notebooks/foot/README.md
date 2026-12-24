# Notebook tìm chân (FootNet)

Vào: ảnh. Ra: hai bàn chân của người gần (near) và người xa (far), tức 2 người × 2 bàn chân × (u, v) = 8 số. Nhãn: `data/labels.csv`, ý nghĩa từng cột ở [data/README.md](../../data/README.md).

Chân 1 là chân bên trái trên ảnh. Riêng người chỉ thấy một bàn chân (hiện có 4 dòng), chân đó luôn ghi ở chỗ chân 1 dù nó nằm bên nào. Cách đơn giản nhất là không tính loss cho các dòng này.

Tạo notebook mới: chép `notebooks/mau_notebook.ipynb` vào đây, đặt tên `<tên>_<số>_<việc>.ipynb`, ví dụ `minh_01_baseline_cnn.ipynb`. Mỗi người tự đếm số của mình.

## Bảng kết quả

Sai số trung bình trên tập val, pixel trên ảnh 512×288. Sai số tính trên từng bàn chân, không phải điểm giữa. Thử không tốt cũng ghi, vì báo cáo cần cả phần đó.

| Notebook | Người | Data | Sai số val (px) | Nhận xét |
|---|---|---|---|---|
| Mốc: luôn đoán vị trí trung bình | | goc_v1 | 36,9 | near 40,2, far 33,7. Model phải thấp hơn số này |
