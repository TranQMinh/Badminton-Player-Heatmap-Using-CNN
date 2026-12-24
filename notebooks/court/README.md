# Notebook tìm sân (CourtNet)

Vào: ảnh. Ra: 20 giao điểm vạch sân. Nhãn: `data/court_points.csv`.

Tạo notebook mới: chép `notebooks/mau_notebook.ipynb` vào đây, đặt tên `<tên>_<số>_<việc>.ipynb`, ví dụ `minh_01_baseline_cnn.ipynb`. Mỗi người tự đếm số của mình.

## Bảng kết quả

Sai số trung bình trên tập val, pixel trên ảnh 512×288. Thử không tốt cũng ghi, vì báo cáo cần cả phần đó.

| Notebook | Người | Data | Sai số val (px) | Nhận xét |
|---|---|---|---|---|
| Mốc: luôn đoán vị trí trung bình | | goc_v1 | 17,4 | Model phải thấp hơn số này |
