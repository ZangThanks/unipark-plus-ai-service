# UniPark+ AI Service

Microservice Python/FastAPI nhận diện biển số xe (YOLO detect + PaddleOCR đọc ký tự)
cho hệ thống UniPark+. Service chỉ chịu trách nhiệm: **nhận ảnh xe → trả về chuỗi biển số
+ độ tin cậy**. Việc so khớp biển số vào/ra với CSDL do backend Next.js xử lý.

Bước detect biển số dùng model YOLOv11 tự train (Roboflow), gọi qua **Roboflow Hosted
Inference API** mặc định (`DETECTOR_BACKEND=roboflow`) — xem chi tiết ở
[models/README.md](models/README.md).

## Yêu cầu

Python 3.11+. Đã verify chạy được trên Python 3.13 (xem mục xử lý sự cố bên dưới).
`requirements.txt` không pin cứng version của numpy/paddlepaddle/paddleocr vì các bản cũ chưa có
wheel Windows cho Python bản mới — pip sẽ tự lấy bản mới nhất tương thích.

## Quick start

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Điền `ROBOFLOW_API_KEY` và `ROBOFLOW_MODEL_ID` (dạng `workspace/project/version`, lấy từ URL
project trên dashboard Roboflow) vào `.env` — đây là thông tin nhạy cảm, **không commit**.
`DETECTOR_BACKEND=roboflow` là mặc định nên không cần đổi gì thêm. Nếu muốn chạy detect bằng
file `.pt` cục bộ thay vì gọi Roboflow, xem [models/README.md](models/README.md).

```
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Gọi thẳng `.venv\Scripts\python.exe` thay vì activate venv để né lỗi PowerShell "running scripts
is disabled on this system" (Execution Policy mặc định chặn `Activate.ps1`). Nếu vẫn muốn activate
để gõ `python`/`pip` trực tiếp không cần path đầy đủ, chạy trước:
```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
```
(chỉ nới quyền cho phiên PowerShell hiện tại, tự hết khi đóng terminal, không đổi setting toàn hệ thống).

- Swagger UI: http://localhost:8000/docs
- Health check: `GET /health` → xác nhận `model_loaded: true`

Xem chi tiết về nguồn model ở [models/README.md](models/README.md). Chỉnh `.env` nếu cần đổi
detector backend, ngưỡng confidence, CORS origin, v.v. (xem `.env.example`).

Muốn fine-tune lại model bằng dữ liệu thực tế (vd. biển số VN) để tăng độ chính xác? Xem
[dataset/README.md](dataset/README.md).

## Kiểm tra service hoạt động

Sau khi `uvicorn` đã chạy, mở terminal khác để gọi thử:

```
curl http://localhost:8000/health
```
→ kỳ vọng `{"status":"ok","model_loaded":true}`. Nếu `model_loaded: false`, xem lại `.env`
(`DETECTOR_BACKEND`/`ROBOFLOW_*`/`MODEL_PATH`) và log ở terminal đang chạy uvicorn.

Gọi thử nhận diện biển số bằng ảnh mẫu có sẵn trong `assets/`:

```
curl -X POST http://localhost:8000/api/v1/plate/recognize -F "image=@assets/bien-so-test.jpg"
```

Kết quả mẫu (đã verify thực tế với model hiện tại):

```json
{
  "success": true,
  "plate_text": "54-L19999",
  "confidence": 0.99,
  "detection": { "bbox": [61, 45, 161, 125], "confidence": 0.67 },
  "processing_time_ms": 3215,
  "message": null
}
```

`plate_text`/`bbox`/`confidence` phải ổn định qua các lần gọi (do model quyết định); riêng
`processing_time_ms` dao động khá lớn — request đầu tiên sau khi khởi động thường chậm hơn hẳn
(PaddleOCR "warm up" lần đầu, quan sát thực tế ~13s), các request sau đó nhanh hơn nhiều (~3s).

Cũng có thể test bằng Swagger UI tại http://localhost:8000/docs (mục `POST /api/v1/plate/recognize`
→ "Try it out" → chọn file ảnh).

## Xử lý sự cố / xung đột phiên bản

**`pip install` lỗi khi build `numpy` (thiếu `cl`/`gcc`/`clang`, "Unknown compiler(s)")**
Nguyên nhân: máy dùng Python quá mới (vd. 3.13), bản `numpy`/`paddlepaddle`/`paddleocr` pip chọn
chưa có wheel dựng sẵn cho Python đó nên pip tự build từ source và cần compiler C. Cách xử lý:
`requirements.txt` đã dùng pin dạng `>=` để pip tự chọn bản mới có sẵn wheel (paddlepaddle
đã có wheel cho Python 3.13 từ bản 3.x). Nếu vẫn lỗi, cách chắc ăn nhất là cài thêm Python 3.11
song song (đúng theo stack gốc của project) rồi tạo venv bằng bản đó.

**`app/services/ocr.py` dùng `PaddleOCR().predict()` chứ không phải `.ocr()`**
Đây không phải lỗi — PaddleOCR 3.x đổi API (`.ocr()` cũ đã thay bằng `.predict()`, kết quả trả về
qua `rec_texts`/`rec_scores`/`rec_boxes`). Nếu tra Google/ChatGPT ra code mẫu dùng `.ocr(img, cls=True)`,
đó là code cho PaddleOCR 2.x, không áp dụng được với `paddleocr>=3.0.0` đang dùng ở đây.

**Lỗi `NotImplementedError: ... ConvertPirAttribute2RuntimeAttribute not support` khi OCR chạy**
Bug đã biết của `paddlepaddle` 3.3.x khi bật oneDNN (MKL-DNN) trên CPU. Đã tắt sẵn bằng
`enable_mkldnn=False` trong `PlateOCR.__init__` (`app/services/ocr.py`). Nếu nâng cấp
`paddlepaddle` sau này và gặp lại lỗi này, đây là nguyên nhân — không phải lỗi ở code recognize.

**Cảnh báo symlink của `huggingface_hub` khi chạy `download_model.py`**
(Chỉ áp dụng khi dùng `DETECTOR_BACKEND=local`.) Vô hại — Windows mặc định không cho tạo symlink
nên cache model sẽ tốn thêm dung lượng đĩa thay vì dùng symlink. Có thể bật Windows Developer
Mode để hết cảnh báo, không bắt buộc phải làm.

**`POST /api/v1/plate/recognize` trả `502 Bad Gateway`**
Chỉ xảy ra với `DETECTOR_BACKEND=roboflow` — service gọi Roboflow Hosted Inference API thất bại
(sai `ROBOFLOW_API_KEY`/`ROBOFLOW_MODEL_ID`, hết quota, mất kết nối mạng, Roboflow timeout).
Kiểm tra lại 3 biến `ROBOFLOW_*` trong `.env` và kết nối internet của máy chạy service.

## API contract

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

### `POST /api/v1/plate/recognize`

Request: `multipart/form-data`, field `image` (file ảnh xe).

Response khi phát hiện thành công:

```json
{
  "success": true,
  "plate_text": "51H-123.45",
  "confidence": 0.93,
  "detection": { "bbox": [120, 80, 340, 180], "confidence": 0.97 },
  "processing_time_ms": 120,
  "message": null
}
```

Response khi không phát hiện được biển số (HTTP 200):

```json
{
  "success": false,
  "plate_text": null,
  "confidence": null,
  "detection": null,
  "processing_time_ms": 80,
  "message": "Không phát hiện được biển số"
}
```

- `400`: ảnh không hợp lệ / không giải mã được.
- `502`: gọi Roboflow Hosted Inference API thất bại (chỉ với `DETECTOR_BACKEND=roboflow`).
- `503`: detector chưa sẵn sàng (kiểm tra `DETECTOR_BACKEND`/`ROBOFLOW_*`/`MODEL_PATH`).

## Test

```
.venv\Scripts\python.exe -m pytest
```
