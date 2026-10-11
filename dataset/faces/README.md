# Ảnh khuôn mặt để hiệu chỉnh ngưỡng (luồng khách vãng lai)

Khách vãng lai không có ảnh từ trước, nên hệ thống **không train theo từng người**. Lúc vào, hệ
thống lưu vector khuôn mặt của khách vào phiên gửi xe. Lúc ra, nó so vector mới với vector đó
(xác minh 1:1).

Model đã được train sẵn (YuNet để phát hiện, ArcFace để trích vector 512 chiều). Việc
cần làm là **chọn ngưỡng cosine** hợp với camera và ánh sáng thật tại cổng.

## 1. Thu ảnh

Mỗi thư mục là một người, mỗi người khoảng 20–30 ảnh chụp từ **chính ESP32-CAM khuôn mặt**:

```
dataset/faces/
  hiep/   hiep_001.jpg ...
  giang/  giang_001.jpg ...
  ...
```

```
.venv\Scripts\python.exe scripts\collect_faces.py --url http://<ip-esp32-cam>/capture --person hiep
```

Script chỉ giữ khung hình đạt chất lượng, theo đúng tiêu chí của luồng thật. Trong lúc chụp,
hãy xoay đầu nhẹ, đổi biểu cảm, đeo hoặc bỏ kính, và thử ở vài lúc ánh sáng khác nhau trong ngày.
Càng nhiều người thì ước lượng tỉ lệ nhận nhầm (FAR) càng chắc; nên có ít nhất 4–5 người.

## 2. Hiệu chỉnh ngưỡng

```
.venv\Scripts\python.exe scripts\calibrate_face_threshold.py --write-env
```

Script tính điểm cho mọi cặp cùng người và khác người, in bảng FAR/FRR theo từng ngưỡng, rồi chọn
ngưỡng có FRR thấp nhất mà vẫn giữ FAR ≤ 0.1% (`--max-far`). Với `--write-env`, ngưỡng được ghi vào
`FACE_MATCH_THRESHOLD` trong `.env`. Khởi động lại AI service để áp dụng.

- **FAR** (nhận nhầm): người khác được mở cổng. Lỗi nguy hiểm, nên giữ thật thấp.
- **FRR** (từ chối nhầm): đúng người nhưng bị từ chối, phải gọi bảo vệ. Lỗi gây phiền.

Ảnh khuôn mặt là dữ liệu cá nhân: thư mục này không được commit (xem `.gitignore`).
