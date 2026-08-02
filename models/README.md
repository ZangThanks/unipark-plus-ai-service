# Model weights

Thư mục này chứa file weight YOLOv8 dùng để detect biển số (`plate_detector.pt`).
File `.pt` không được commit vào git (xem `.gitignore`).

## Lấy model

Chạy script tải model pretrained công khai:

```
python scripts/download_model.py
```

Script này tải `best.pt` từ Hugging Face repo `Koushim/yolov8-license-plate-detection`
(YOLOv8n, 1 class `license_plate`) và lưu thành `models/plate_detector.pt`.

Đây là model pretrained để hệ thống chạy được ngay. Khi có dữ liệu ảnh thực tế tại
bãi xe (đặc biệt là biển số Việt Nam), nên fine-tune lại model này bằng
`ultralytics` CLI/API rồi thay thế file `plate_detector.pt`.

## Dùng model khác

Nếu đã có sẵn file `.pt` khác, chỉ cần đặt vào thư mục này và trỏ `MODEL_PATH`
trong `.env` tới đường dẫn tương ứng — không cần sửa code.
