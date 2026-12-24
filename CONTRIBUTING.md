# Cách nhóm làm việc

Biên soạn cho: **Trần Quang Minh – Meloncheo**

## Quy tắc

- Làm data (`tools/`): dùng công cụ nào cũng được, kể cả model pretrained (đã có người train sẵn) như YOLO, Mediapipe.
- Model và chương trình (`notebooks/`, `src/`, `run.py`): train từ đầu, không dùng pretrained.
- Mỗi việc một branch và một pull request, người khác xem rồi mới gộp vào `main`.
- Mỗi notebook một chủ. Muốn sửa notebook của người khác thì chép ra file mới.
- Nhãn tập test phải chấm tay. Tập test chỉ chạy một lần ở cuối.
- Chạy `python tools/kiem_tra.py` trước khi mở pull request.
- Repo sẽ công khai cùng toàn bộ lịch sử commit. Không đưa lên token, email, số điện thoại, tin nhắn riêng, ảnh hay video chưa được phép dùng.

## Đường đi của một model

Thử trong `notebooks/`, bản tốt nhất chép class vào `src/`, weights (trọng số đã train) vào `weights/`, rồi `run.py` gọi.

Tạo notebook mới: chép `notebooks/mau_notebook.ipynb` vào `notebooks/court/` hoặc `notebooks/foot/`, đặt tên `<tên>_<số>_<việc>.ipynb`.

## Công cụ

| File | Việc |
|---|---|
| `tools/kiem_tra.py` | Kiểm tra data, notebook, code trước khi mở pull request |
| `tools/gop_nhan.py` | Gộp nhãn của nhiều người vào file chung |
| `tools/them_anh.py` | Thêm ảnh mới trong `data/raw/` vào `court_images.csv` |
| `tools/kiem_tra_csv.html` | Xem và sửa điểm sân: mở bằng Chrome, chọn thư mục `data` |
| `tools/kiem_tra_chan.html` | Xem, sửa và chấm điểm chân: mở bằng Chrome, chọn thư mục `data` |
| `tools/label_kit/` | Cắt clip từ video và chấm điểm bằng tay, xem [README](tools/label_kit/README.md) |
| `tools/autolabel.py` | Gán nhãn chân tự động bằng YOLO, bỏ qua video thuộc tập test |
| `tools/lam_giau.py` | Làm giàu data (khung, nhóm viết) |
| `tools/convert_court.py` | Đổi nhãn Roboflow sang CSV (đã chạy, giữ để làm lại được) |

Cài thêm khi gán nhãn: `pip install -r requirements-label.txt`
