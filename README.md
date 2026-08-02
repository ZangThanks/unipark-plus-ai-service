# UniPark+ AI Service

Microservice Python/FastAPI nhận diện biển số xe (YOLOv8 detect + PaddleOCR đọc ký tự)
cho hệ thống UniPark+. Service chỉ chịu trách nhiệm: **nhận ảnh xe → trả về chuỗi biển số
+ độ tin cậy**. Việc so khớp biển số vào/ra với CSDL do backend Next.js xử lý.

## Yêu cầu

Python 3.11+. Đã verify chạy được trên Python 3.13 (xem mục xử lý sự cố bên dưới).
`requirements.txt` không pin cứng version của numpy/paddlepaddle/paddleocr vì các bản cũ chưa có
wheel Windows cho Python bản mới — pip sẽ tự lấy bản mới nhất tương thích.

## Quick start

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\download_model.py
copy .env.example .env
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
đường dẫn model, ngưỡng confidence, CORS origin, v.v. (xem `.env.example`).

Muốn fine-tune lại model bằng dữ liệu thực tế (vd. biển số VN) để tăng độ chính xác? Xem
[dataset/README.md](dataset/README.md).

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
Vô hại — Windows mặc định không cho tạo symlink nên cache model sẽ tốn thêm dung lượng đĩa thay vì
dùng symlink. Có thể bật Windows Developer Mode để hết cảnh báo, không bắt buộc phải làm.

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
- `503`: model chưa được load (kiểm tra `MODEL_PATH`).

## Test

```
.venv\Scripts\python.exe -m pytest
```
