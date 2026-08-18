# Model detect biển số

Mặc định (`DETECTOR_BACKEND=local` trong `.env`) service detect biển số hoàn toàn cục bộ bằng
`ultralytics.YOLO` load file `.pt` tại đây (`plate_detector.pt`, không commit vào git — xem
`.gitignore`) — không cần internet lúc chạy, latency thấp và ổn định hơn hẳn so với gọi API.

## Lấy model

**Train cục bộ (khuyến nghị)** — dùng dataset thật đã export từ Roboflow (project
`huynh-thanh-giang/unipark-license-plate`, 2 class `car_license_plate`/`motorcycle_license_plate`,
xem [dataset/README.md](../dataset/README.md)):

```
.venv\Scripts\python.exe scripts\train_local_model.py
```

Script tự train (YOLOv11n, mặc định 100 epoch) rồi copy weight tốt nhất đè vào
`models/plate_detector.pt` — không cần thao tác gì thêm.

**Model pretrained công khai (chỉ để chạy thử nhanh, chưa tối ưu cho biển số VN)** — nếu chưa kịp
train, chạy `python scripts/download_model.py` để tải `best.pt` từ Hugging Face repo
`Koushim/yolov8-license-plate-detection` (YOLOv8n, 1 class `license_plate`).

**File weight có sẵn khác** — chỉ cần đặt vào thư mục này với tên `plate_detector.pt` (hoặc trỏ
`MODEL_PATH` trong `.env` tới đường dẫn khác) — không cần sửa code, `LocalPlateDetector`
(`app/services/detector.py`) dùng chung cho mọi checkpoint ultralytics YOLO (cả YOLOv8 lẫn
YOLOv11).

## Chuyển sang gọi Roboflow Hosted Inference API (thay vì chạy cục bộ)

Đặt `DETECTOR_BACKEND=roboflow` trong `.env` nếu muốn/cần gọi API cloud thay vì chạy model cục bộ
(ví dụ máy không đủ mạnh để train/chạy inference). Cần điền `ROBOFLOW_API_KEY` và
`ROBOFLOW_MODEL_ID` (dạng `workspace/project/version`) — thông tin nhạy cảm, không commit git.
Đánh đổi: mỗi request `/api/v1/plate/recognize` cần gọi mạng ra ngoài (thêm độ trễ, phụ thuộc kết
nối internet và giới hạn gói Roboflow). Lỗi gọi API (sai key, hết quota, mất mạng) khiến endpoint
trả `502` — xem README.md.
