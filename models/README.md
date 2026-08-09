# Model detect biển số

Mặc định (`DETECTOR_BACKEND=roboflow` trong `.env`) service gọi thẳng model YOLOv11 đã train
trên Roboflow (1.2k ảnh) qua **Roboflow Hosted Inference API** — không cần file weight nào
trong thư mục này. Cần điền `ROBOFLOW_API_KEY` và `ROBOFLOW_MODEL_ID` (dạng
`workspace/project/version`, lấy từ URL project trên dashboard Roboflow) vào `.env`; xem
`.env.example`. Hai giá trị này là thông tin nhạy cảm/riêng tư của project — không commit vào
git hay chia sẻ ra ngoài.

Đánh đổi khi dùng backend này: mỗi request `/api/v1/plate/recognize` cần gọi mạng ra ngoài tới
Roboflow (thêm độ trễ, phụ thuộc kết nối internet và giới hạn gói Roboflow đang dùng). Lỗi gọi
API (sai key, hết quota, mất mạng) sẽ khiến endpoint trả `502` — xem README.md.

## Chuyển sang chạy offline bằng file weight cục bộ

Đặt `DETECTOR_BACKEND=local` trong `.env` để detect hoàn toàn cục bộ (không cần internet lúc
chạy), dùng `ultralytics.YOLO` load thẳng file `.pt` — hỗ trợ sẵn cả checkpoint YOLOv8 lẫn
YOLOv11, không cần sửa code. Cần có file `models/plate_detector.pt` (không commit vào git, xem
`.gitignore`), lấy bằng một trong hai cách:

1. **Model pretrained công khai (để chạy thử nhanh)** — chạy
   `python scripts/download_model.py`. Script tải `best.pt` từ Hugging Face repo
   `Koushim/yolov8-license-plate-detection` (YOLOv8n, 1 class `license_plate`, chưa tối ưu cho
   biển số VN).
2. **File weight thật đã train (khuyến nghị cho production)** — nếu có sẵn file `.pt` (vd. tự
   fine-tune theo hướng dẫn ở [dataset/README.md](../dataset/README.md), hoặc export được từ
   Roboflow nếu gói đang dùng hỗ trợ tải weight), chỉ cần đặt vào thư mục này với tên
   `plate_detector.pt` (hoặc trỏ `MODEL_PATH` trong `.env` tới đường dẫn khác) — không cần sửa
   code, `LocalPlateDetector` (`app/services/detector.py`) dùng chung cho mọi checkpoint
   ultralytics YOLO.
