# Dataset — train YOLOv11 nhận diện biển số

Dataset thật dùng để train nằm ở **`../dataset-downloaded/`** (thư mục ngang cấp với
`unipark-plus-ai-service/`, do Roboflow export trực tiếp từ project
`huynh-thanh-giang/unipark-license-plate` v1 — đúng project được cấu hình qua `ROBOFLOW_MODEL_ID`
khi dùng backend `roboflow`). Thư mục `dataset/` bên trong repo này (`images/train`, `images/val`,
`labels/train`, `labels/val`) chỉ còn là scaffold rỗng từ lần khởi tạo project trước, **không còn
dùng nữa** — không cần bỏ ảnh vào đây.

## Cấu trúc `../dataset-downloaded/`

```
dataset-downloaded/
  data.yaml
  train/images/  train/labels/   (1062 ảnh)
  valid/images/  valid/labels/   (135 ảnh)
  test/images/   test/labels/    (10 ảnh)
```

- Định dạng nhãn: YOLO `.txt` chuẩn (`class_id x_center y_center width height`, toạ độ chuẩn hoá
  0.0–1.0), 1 file `.txt` cho mỗi ảnh.
- 2 class: `car_license_plate` (id `0`), `motorcycle_license_plate` (id `1`) — xem
  `dataset-downloaded/data.yaml`.
- Ảnh đã được Roboflow tiền xử lý: auto-orient, resize 640×640 (khớp sẵn `imgsz=640` lúc train),
  cùng augmentation (flip, crop, brightness, noise) tạo thêm bản sao cho tập `train/`.

## Train

```
.venv\Scripts\python.exe scripts\train_local_model.py
```

Script sẽ:
1. Load `yolo11n.pt` (COCO-pretrained, Ultralytics tự tải).
2. Train trên `../dataset-downloaded/data.yaml` (100 epoch, `imgsz=640`, early-stop nếu 30 epoch
   liền không cải thiện — có thể chỉnh qua tham số dòng lệnh, xem `--help`).
3. Nếu `models/plate_detector.pt` đã có sẵn, tự backup thành `models/plate_detector.pt.bak`
   (ghi đè bản backup cũ nếu có — chỉ giữ 1 đời gần nhất) trước khi copy weight vừa train
   (`best.pt`) đè vào `models/plate_detector.pt` (đúng đường dẫn `MODEL_PATH` mặc định trong
   `.env`). Muốn khôi phục model trước đó: xoá `plate_detector.pt`, đổi tên `plate_detector.pt.bak`
   thành `plate_detector.pt`.

Sau khi train xong, đặt `DETECTOR_BACKEND=local` trong `.env` rồi khởi động lại service — không
cần sửa code, `LocalPlateDetector` (`app/services/detector.py`) đã hỗ trợ sẵn checkpoint YOLOv11.

Có GPU rời (NVIDIA) thì nên cài `torch` bản có CUDA trước khi train (nhanh hơn nhiều lần so với
CPU — ví dụ máy dùng để phát triển project này train 1207 ảnh/100 epoch chỉ mất ~15 phút trên
RTX 4060 nhờ early-stop, thay vì hàng giờ trên CPU):

```
.venv\Scripts\python.exe -m pip uninstall torch torchvision -y
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Nếu `cu124` không có wheel khớp version torch/Python tại thời điểm cài, xem lệnh chính xác tại
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Máy chỉ có CPU thì
bỏ qua bước này, script vẫn chạy được (`--device cpu`), chỉ chậm hơn nhiều.

## Đánh giá

- `mAP50`/`precision`/`recall` in ra cuối quá trình train tính trên tập `valid/` (135 ảnh) — số
  liệu đáng tin cậy nhất vì đây là tập không dùng để học.
- Tập `test/` chỉ có 10 ảnh, chỉ mang tính tham khảo thêm, không đủ lớn để kết luận:
  ```
  .venv\Scripts\yolo.exe detect val model=models/plate_detector.pt data=../dataset-downloaded/data.yaml split=test
  ```
- Nên test thêm bằng ảnh thực tế mới, không nằm trong `dataset-downloaded/` (kể cả ảnh trong
  `assets/` — một vài ảnh ở đó đã lọt vào tập `train/` khi Roboflow export, nên không phải ảnh
  "chưa từng thấy" theo đúng nghĩa).

## Thêm ảnh mới + train lại (khi có thêm dữ liệu)

Nguồn dữ liệu gốc của dataset hiện tại là project Roboflow
[`huynh-thanh-giang/unipark-license-plate`](https://universe.roboflow.com/huynh-thanh-giang/unipark-license-plate)
— khuyến nghị **gán nhãn ảnh mới ngay trên Roboflow** (thay vì gán nhãn thủ công bằng tool khác)
vì đây là nơi đang quản lý toàn bộ dataset, tự động export đúng format, tự chia
train/valid/test, có sẵn preprocessing/augmentation. Các bước:

1. **Upload ảnh mới** — đăng nhập workspace `huynh-thanh-giang`, mở project
   `unipark-license-plate`, vào tab **Upload**, kéo-thả ảnh mới vào.
2. **Annotate (gán nhãn)** — với mỗi ảnh mới, vẽ bounding box quanh biển số, gán đúng 1 trong 2
   class hiện có: `car_license_plate` hoặc `motorcycle_license_plate` (giữ nguyên tên, phân biệt
   hoa/thường). Muốn thêm class mới (vd. biển số xe tải) là thay đổi lớn hơn — phải sửa lại
   `nc`/`names`, model cũ (2 class) không tương thích ngược, không nằm trong phạm vi hướng dẫn này.
3. **Generate version mới** — vào **Generate**, tạo version mới (v2, v3...). Có thể giữ nguyên tỷ
   lệ chia train/valid/test và preprocessing/augmentation như lần trước để nhất quán. **Lưu ý**:
   mỗi version Roboflow tạo ra luôn gồm lại **toàn bộ ảnh trong project** (cũ + mới), không chỉ
   riêng ảnh vừa upload — nên số ảnh trong `train/` sau augmentation sẽ khác 1062 ảnh hiện tại,
   đây là hành vi bình thường.
4. **Export** — vào **Export Dataset**, chọn định dạng **"YOLOv8"** (tương thích cả YOLOv8/YOLOv11)
   → **"download zip to computer"**.
5. **Thay thế `../dataset-downloaded/`** — giải nén, ghi đè đúng cấu trúc hiện có (`train/`,
   `valid/`, `test/`, mỗi thư mục có `images/`+`labels/`, cùng `data.yaml`). Không cần sửa gì
   trong code hay script vì `scripts/train_local_model.py` luôn trỏ cố định tới
   `../dataset-downloaded/data.yaml`.
6. **Train lại** — chạy lại đúng lệnh ở mục "Train" phía trên
   (`.venv\Scripts\python.exe scripts\train_local_model.py`). Script train lại từ đầu (không
   fine-tune tiếp từ weight cũ, nhất quán với cách train lần đầu) trên toàn bộ dataset mới, tự
   backup model cũ và copy weight mới vào `models/plate_detector.pt` như mô tả ở trên.
7. **So sánh trước khi tin dùng** — đối chiếu `precision`/`recall`/`mAP50` script in ra cuối cùng
   với lần train trước đó (lần đầu tiên: precision ~0.97, recall ~0.97, mAP50 ~0.98 trên tập
   valid). Nếu số liệu thấp hơn đáng kể, khả năng nhãn mới có sai sót — nên kiểm tra lại trên
   Roboflow, hoặc khôi phục model cũ bằng file `.pt.bak` (xem mục "Train" phía trên) trong lúc chờ
   sửa nhãn.

Gán nhãn ngoài Roboflow (vd. LabelImg, CVAT) vẫn khả thi nếu không muốn phụ thuộc dịch vụ ngoài —
chỉ cần đúng format `.txt` YOLO (`class_id x_center y_center width height`, chuẩn hoá 0.0–1.0) và
đặt đúng cấu trúc thư mục khớp `data.yaml` hiện tại.
