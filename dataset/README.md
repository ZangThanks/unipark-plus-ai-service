# Dataset — Fine-tune YOLOv8 nhận diện biển số

Hướng dẫn chuẩn bị dữ liệu và fine-tune lại `models/plate_detector.pt` bằng ảnh thực tế
(đặc biệt là biển số Việt Nam) để cải thiện độ chính xác so với model pretrained gốc.

## Ý nghĩa các thư mục

| Thư mục | Ý nghĩa |
|---|---|
| `dataset/images/train/` | Ảnh gốc dùng để train (~80% tổng số ảnh) |
| `dataset/images/val/` | Ảnh gốc dùng để validate trong lúc train, đánh giá model có học tốt không (~20%) |
| `dataset/labels/train/` | File nhãn `.txt` (định dạng YOLO) tương ứng 1-1 với từng ảnh trong `images/train/` |
| `dataset/labels/val/` | File nhãn `.txt` tương ứng 1-1 với từng ảnh trong `images/val/` |
| `dataset/data.yaml` | File cấu hình khai báo đường dẫn + danh sách class cho Ultralytics đọc khi train |

## Ảnh nào cần bỏ vào đâu

- Mỗi ảnh trong `images/train/` hoặc `images/val/` **phải có 1 file `.txt` cùng tên** (khác đuôi)
  trong `labels/train/` hoặc `labels/val/` tương ứng.
  Ví dụ: `images/train/xe001.jpg` ↔ `labels/train/xe001.txt`.
- Nên là ảnh thực tế chụp từ (hoặc sát với) camera sẽ lắp ở cổng bãi xe: nhiều góc/ánh sáng
  ngày-đêm/loại xe (ô tô, xe máy)/loại biển (1 dòng, 2 dòng, trắng/vàng/xanh) càng đa dạng càng tốt.
- Ảnh không chứa biển số vẫn dùng được (negative example) — để file `.txt` tương ứng rỗng (0 dòng),
  không bắt buộc phải có ở lần train đầu tiên.
- Chia tỷ lệ khoảng 80% ảnh vào `train/`, 20% vào `val/` (Roboflow tự làm việc này khi export, xem
  bên dưới).

## Format file nhãn (`.txt`)

Mỗi dòng trong file `.txt` là 1 bounding box:

```
class_id x_center y_center width height
```

- Toạ độ chuẩn hoá theo tỷ lệ ảnh (giá trị 0.0–1.0), không phải pixel.
- Dataset chỉ có 1 class `license_plate` nên `class_id` luôn là `0`.
- Ví dụ ảnh có 1 biển số: file `.txt` chỉ có 1 dòng, dạng `0 0.512 0.634 0.145 0.081`.

## Cấu hình `dataset/data.yaml`

```yaml
path: .                  # thư mục gốc dataset (chính là thư mục chứa file data.yaml này)
train: images/train
val: images/val

nc: 1
names: ["license_plate"]
```

- `path`: thư mục gốc dataset; `train`/`val` là đường dẫn tương đối tính từ `path`.
- `nc`: số lượng class (ở đây là `1`).
- `names`: danh sách tên class theo đúng thứ tự `class_id` (id `0` → `license_plate`).
- Giữ đúng tên class `license_plate` vì model gốc `models/plate_detector.pt`
  (`Koushim/yolov8-license-plate-detection`, xem [../models/README.md](../models/README.md)) đã
  dùng tên class này — khớp tên giúp fine-tune tiếp từ model có sẵn thay vì train lại từ đầu.

## Xuất dữ liệu bằng Roboflow

[Roboflow](https://roboflow.com) dùng để gắn nhãn và export sẵn đúng format Ultralytics YOLOv8:

1. Tạo project mới trên roboflow.com, chọn loại **Object Detection**.
2. Upload toàn bộ ảnh thu thập được (kéo-thả hàng loạt).
3. Vào **Annotate**: vẽ bounding box quanh từng vùng biển số trong mỗi ảnh, gắn nhãn class
   `license_plate` (chỉ 1 class, đặt tên thống nhất — đúng như trong `data.yaml`).
4. Sau khi gắn nhãn hết, vào **Generate** (Generate New Version):
   - Chọn tỷ lệ chia Train/Valid (khuyến nghị ~80/20, khớp với cấu trúc `images/train` +
     `images/val` hiện có — không cần tạo thêm tập Test).
   - Có thể bật **Preprocessing** (Auto-Orient, Resize 640×640 cho khớp `imgsz=640` lúc train) và
     **Augmentation** (flip, brightness...) để tăng số lượng ảnh training — không bắt buộc ở lần đầu.
   - Bấm **Generate**.
5. Vào **Export Dataset** → chọn format **"YOLOv8"** → **"download zip to computer"**.
6. Giải nén zip, copy đúng vào cấu trúc project này:
   - `train/images/*` → `dataset/images/train/`
   - `train/labels/*` → `dataset/labels/train/`
   - `valid/images/*` → `dataset/images/val/`
   - `valid/labels/*` → `dataset/labels/val/`
   - File `data.yaml` Roboflow xuất ra: đối chiếu rồi cập nhật `dataset/data.yaml` theo mẫu ở trên
     — Roboflow thường ghi đường dẫn tuyệt đối riêng của máy họ tải về, cần sửa lại `path`/
     `train`/`val` cho khớp cấu trúc thư mục trong repo này.

## Chạy fine-tune sau khi có dataset

```
.venv\Scripts\yolo.exe detect train data=dataset/data.yaml model=models/plate_detector.pt epochs=100 imgsz=640
```

- `model=models/plate_detector.pt`: load từ model hiện có để fine-tune tiếp (transfer learning),
  không train từ đầu.
- Theo dõi `mAP50`/`precision`/`recall` hiển thị trong lúc train để biết model học có tốt không.
- Model tốt nhất sau khi train nằm ở `runs/detect/train/weights/best.pt` — copy đè file này vào
  `models/plate_detector.pt` (đúng path đã cấu hình trong `.env`, không cần sửa code).
- Test lại bằng ảnh thực tế (kể cả ảnh từng bị model cũ đoán sai) để xác nhận đã cải thiện.
- Máy không có GPU rời thì train trên CPU sẽ rất chậm — nên dùng Google Colab (free tier có GPU)
  cho bước train, sau đó tải `best.pt` về máy này.
