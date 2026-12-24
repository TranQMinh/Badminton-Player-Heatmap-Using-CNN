# Model đã train

Chỉ để hai file cuối cùng: `courtnet.pt` và `footnet.pt`. Các bản thử nằm trên Drive, folder `runs/`.

Mỗi lần commit lại file `.pt`, git giữ cả bản cũ lẫn bản mới, nên chỉ commit khi đã chọn xong.

| File | Từ notebook | Sai số val (px) | Phiên bản data | Ngày |
|---|---|---|---|---|
| `courtnet.pt` | | | | |
| `footnet.pt` | | | | |

Lưu bằng `torch.save(model.state_dict(), ...)` và đọc bằng `torch.load(..., map_location="cpu", weights_only=True)` để mở được trên máy không có GPU.
