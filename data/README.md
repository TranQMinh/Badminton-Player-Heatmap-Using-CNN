# Dữ liệu

`u`, `v` là pixel trên ảnh gốc, tính từ góc trên bên trái. Điểm không thấy: `visible = 0`, `u` và `v` để trống.

## Có trong repo

| File | Cột | Nội dung |
|---|---|---|
| `splits.csv` | video, split | Chia tập theo video: 1.197 ảnh train, 151 val, 152 test |
| `court_images.csv` | video, frame, image, width, height, note | Đường dẫn (tính từ `data/`) và kích thước từng ảnh |
| `court_points.csv` | video, frame, point, u, v, visible | 1.500 ảnh × 20 điểm sân |
| `labels.csv` | video, frame, side, u1, v1, visible1, u2, v2, visible2, airborne, source | Hai bàn chân của mỗi người: 752 ảnh train và val, mỗi ảnh 2 dòng. Xem mục dưới |
| `labels_can_xem.csv` | video, frame, side, reason | Danh sách ảnh người phải xem, gồm các ảnh test cần chấm tay |
| `phien_ban.csv` | phien_ban, ngay, nguoi, file_tren_drive, so_anh, ghi_chu | Mỗi lần đổi bộ ảnh thì thêm một dòng |

Khi làm giàu data sẽ có thêm:

| File | Cột |
|---|---|
| `court_points_aug.csv` | image, video, frame, point, u, v, visible |
| `labels_aug.csv` | image, video, frame, side, u1, v1, visible1, u2, v2, visible2, airborne, source |

## Nhãn chân: `labels.csv`

Mỗi người một dòng, mỗi ảnh 2 dòng (`near` rồi `far`). Ví dụ (số minh họa):

```csv
video,frame,side,u1,v1,visible1,u2,v2,visible2,airborne,source
match_13,8466,near,900,860,1,1000,850,1,0,manual
match_13,8466,far,610,402,1,,,0,0,auto
match_20,150,near,720,790,1,805,770,1,1,manual
```

| Cột | Nghĩa |
|---|---|
| `side` | `near` là người ở nửa sân gần camera, `far` là người ở nửa sân xa |
| `u1`, `v1` | Bàn chân nằm bên trái **trên ảnh** (u nhỏ hơn), chỗ đế giày chạm sân |
| `u2`, `v2` | Bàn chân nằm bên phải trên ảnh. Không phải chân trái, chân phải của người đó |
| `visible1`, `visible2` | 1 là thấy, 0 là bị che và để trống tọa độ |
| `airborne` | 1 khi cả hai chân rời sàn. Vẫn chấm đúng chỗ bàn chân đang nằm trên ảnh |
| `source` | `manual` là người chấm hoặc đã sửa, `auto` là máy gán |

- Chỉ thấy một bàn chân thì ghi vào `u1`, `v1`, dù nó nằm bên nào. Dòng đó không tính được điểm giữa.
- Điểm giữa không lưu trong file. Code tính khi cần: đổi từng bàn chân ra mét, rồi lấy trung bình. Dòng ví dụ đầu, tính trên ảnh: ((900 + 1000) / 2; (860 + 850) / 2) = (950; 855).
- Lật ngang ảnh thì `u` mới = W - u, rồi đổi chỗ chân 1 với chân 2 để chân 1 vẫn nằm bên trái.
- File kiểu cũ (8 cột, mỗi người một điểm giữa) không tách tự động thành hai bàn chân được. Mở `tools/kiem_tra_chan.html`, bấm "Nạp file kiểu cũ": trang giữ phần còn dùng được và hiện điểm cũ làm mốc để chấm lại.

## Chỉ có trên máy và trên Drive (git bỏ qua)

| Folder | Nội dung | File trên Drive |
|---|---|---|
| `court_roboflow/` | 1.500 ảnh gốc | `data_court.zip` |
| `raw/` | Ảnh nhóm tự lấy từ video, tên `<video>_<frame>.jpg` | `raw_v1.zip` |
| `aug/` | Ảnh làm giàu, chỉ từ ảnh train | `aug_v1.zip` |
| `dang_lam/` | Bản nhãn riêng của từng người trước khi gộp | không đưa lên |

Drive là folder riêng của nhóm. Người ngoài nhóm tải ảnh gốc từ [Roboflow](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk) (bản v8, định dạng COCO) và giải nén vào `data/court_roboflow/CourtBadmintion.v8i.coco/`.

Trong mỗi file zip, đường dẫn phải bắt đầu bằng `data/`. Giải nén ở thư mục gốc của repo bằng `unzip -n data_court.zip`. Chữ `-n` giữ lại CSV mới trong repo, không để CSV cũ trong zip ghi đè.

## Việc còn thiếu

- `labels.csv` do máy gán, chưa ai kiểm tra. Cột `airborne` đang là 0 hết.
- Tập test chưa có nhãn chân. Nhãn máy của tập này đã bỏ ra, phải chấm tay.
- `court_points.csv` là nhãn gốc, chưa gộp 493 điểm nhóm đã sửa khi kiểm tra.
- `splits.csv` là bản đề xuất, nhóm chưa chốt.
- Khoảng 174 trong 185 video là sân xanh lá, cần thêm sân màu khác.

## Tên điểm sân

`x1` đến `x5` từ trái sang phải, `y1` đến `y6` từ xa đến gần camera. Ví dụ `x1y6` là góc sân gần bên trái.

| Tên | x1 | x2 | x3 | x4 | x5 |
|---|---|---|---|---|---|
| mét | 0 | 0,46 | 3,05 | 5,64 | 6,10 |

| Tên | y1 | y2 | y3 | y4 | y5 | y6 |
|---|---|---|---|---|---|---|
| mét | 0 | 0,76 | 4,72 | 8,68 | 12,64 | 13,40 |

Lưới ở y = 6,70 m.

## Nguồn

Ảnh và nhãn sân: "CourtBadmintion" của [HighlightSportBT](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk), Roboflow Universe, giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Thay đổi so với bản gốc: đổi từ COCO sang CSV; bỏ 2 điểm chân lưới; bỏ 8 bản nhãn trùng; gộp `match_79` vào `match_44`; đổi lại tên trái/phải ở `other_01` frame 22035. Nhãn chân do nhóm tạo thêm bằng `tools/autolabel.py`.
