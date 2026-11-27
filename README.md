# Dashcam Frame Extractor

Công cụ có giao diện (Tkinter + OpenCV) để **trích xuất frame từ video dashcam thành ảnh JPG/PNG**,
phục vụ xây dựng dataset huấn luyện **YOLO26n-seg** cho bài toán instance segmentation giao thông.
Ảnh xuất ra sẵn sàng để đưa vào **CVAT** gán nhãn.

> Ảnh đầu ra là **frame gốc** của video: không resize, không crop, không đổi màu, không filter,
> không vẽ bbox/polygon/mask/chữ/watermark. Chương trình **không** chạy object detection và **không** tự gán nhãn.

## Tính năng

- Chọn **một/nhiều video** hoặc **cả thư mục** (MP4, MOV, AVI, MKV, TS, ...), có quét thư mục con.
- Hiển thị **độ phân giải, FPS, thời lượng, tổng frame** và số ảnh ước tính của từng video.
- Trích xuất theo khoảng thời gian **1 / 2 / 3 / 5 / 10 giây/frame** hoặc số tùy chỉnh (vd `0.5`, `1.5`).
- Đặt tên tuần tự `images_000001.jpg`, `images_000002.jpg`, ... — **không bao giờ ghi đè**, chạy lại sẽ đánh số tiếp.
- Bộ lọc bật/tắt và chỉnh ngưỡng được:
  - frame lỗi / một màu / không đọc được,
  - ảnh mờ (**Laplacian Variance**),
  - frame gần trùng lặp (**perceptual hash - pHash**).
- Ảnh bị loại **không bị xóa** mà được chuyển vào `dataset/rejected/<lý do>/`.
- Nút **Start**, **Bỏ qua video này**, **Stop**; thanh tiến trình; đếm frame đã xử lý / đã lưu / bị loại;
  xem trước ảnh vừa lưu. Giao diện **không bị treo** (xử lý trong thread riêng).
- Ghi **log** và **báo cáo CSV** từng frame (để tra ảnh thuộc video nào và tinh chỉnh ngưỡng).
- Có chế độ **dòng lệnh** (không cần giao diện).

---

## 1. Cài đặt trên Windows

### Bước 1 — Cài Python

1. Tải **Python 3.9 trở lên** (khuyến nghị 3.11/3.12) tại https://www.python.org/downloads/windows/
2. Khi cài, tick ô **"Add python.exe to PATH"**.
3. Chọn *Customize installation* và đảm bảo có tick **"tcl/tk and IDLE"** (cần cho giao diện Tkinter).
   Mặc định đã được tick.

Kiểm tra lại bằng PowerShell:

```powershell
python --version
```

### Bước 2 — Tải mã nguồn

**Cách A — dùng Git** (cần cài [Git for Windows](https://git-scm.com/download/win)):

```powershell
git clone https://github.com/dohoanganh2004/dashcam-frame-extractor.git
```

```powershell
cd dashcam-frame-extractor
```

**Cách B — không dùng Git:** trên trang GitHub bấm **Code → Download ZIP**, giải nén, rồi mở thư mục
`dashcam-frame-extractor-main` → nhấp chuột phải vào khoảng trống → **Open in Terminal**.

### Bước 3 — Tạo môi trường ảo (khuyến nghị)

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Nếu báo lỗi *running scripts is disabled on this system*, chạy lệnh sau một lần rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Bước 4 — Cài thư viện

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

Thư viện sử dụng: `opencv-python`, `numpy`, `Pillow` (pHash được cài đặt sẵn trong code bằng OpenCV DCT,
cùng thuật toán với `ImageHash.phash`, nên không cần thêm thư viện).

---

## 2. Chạy chương trình

Nhấp đúp **`run.bat`** (tự dùng `.venv` nếu có), hoặc:

```powershell
python extract_frames.py
```

### Các bước sử dụng

1. **Chọn video...** (một hoặc nhiều file) hoặc **Chọn thư mục video...**
   (tick *Gồm thư mục con* nếu cần). Có thể bỏ video vào thư mục `videos/` cho tiện.
2. **Chọn thư mục lưu ảnh** — mặc định là thư mục `dataset/` của chương trình.
3. Chọn **khoảng thời gian** (giây/frame) hoặc gõ số tùy chỉnh.
   Ví dụ: video 10 phút, 2 giây/frame → khoảng 300 ảnh.
4. **Tiền tố tên ảnh** (mặc định `images`) → `images_000001.jpg`. Để trống nếu muốn đặt theo tên video
   (`video01_000001.jpg`).
5. Chọn định dạng **JPG** (chất lượng 95 mặc định) hoặc **PNG** (không mất dữ liệu).
6. Bật/tắt bộ lọc, chỉnh ngưỡng → bấm **Start**.
7. **Bỏ qua video này**: dừng video hiện tại và chuyển sang video tiếp theo. **Stop**: dừng toàn bộ.
   Ảnh đã lưu được giữ nguyên.

Khi hoàn thành, chương trình hiện bảng tổng kết; ảnh nằm trong `dataset/images/`, sẵn sàng nén ZIP
và tải lên CVAT.

### Chế độ dòng lệnh

```powershell
python extract_frames.py --cli -i videos -o dataset --interval 2
```

Một số tùy chọn: `--format png`, `--quality 98`, `--prefix images`, `--recursive`,
`--blur-threshold 25`, `--phash-threshold 5`, `--force-keep 10`, `--no-blur-filter`,
`--no-duplicate-filter`, `--no-corrupt-filter`. Xem đầy đủ:

```powershell
python extract_frames.py --help
```

---

## 3. Cấu trúc thư mục

```
dashcam-frame-extractor/
├── videos/                 đặt video dashcam vào đây (không đưa lên Git)
├── dataset/
│   ├── images/             ảnh được giữ lại -> đưa vào CVAT
│   │   ├── images_000001.jpg
│   │   └── ...
│   └── rejected/           ảnh bị loại (không xóa), chia theo lý do
│       ├── blur/
│       ├── duplicate/
│       └── corrupt/
├── logs/
│   ├── extract_YYYYmmdd_HHMMSS.log   nhật ký chạy
│   └── report_YYYYmmdd_HHMMSS.csv    từng frame: video, thời điểm, file, giữ/loại, blur_score, khoảng cách pHash
├── extract_frames.py
├── requirements.txt
└── run.bat
```

Nội dung của `videos/`, `dataset/` và `logs/` đã được loại khỏi Git trong `.gitignore`
(dung lượng lớn và có thể chứa biển số xe / khuôn mặt).

---

## 4. Bộ lọc & cách chỉnh ngưỡng

Ngưỡng mặc định được đặt **nhẹ tay** để không mất các tình huống giao thông quan trọng.
Mọi ảnh bị loại nằm trong `dataset/rejected/<lý do>/` với cùng kiểu tên; muốn dùng lại chỉ cần chuyển file về `images/`.

| Bộ lọc | Cách hoạt động | Mặc định |
|---|---|---|
| Frame lỗi | Không đọc được → bỏ qua, ghi log. Frame một màu (đen/xám/xanh do lỗi giải mã) hoặc đổi kích thước → `rejected/corrupt` | bật |
| Ảnh mờ | Laplacian Variance tính trên bản xám thu nhỏ rộng 640 px (chỉ để phân tích). Loại nếu `< ngưỡng` | bật, 30 |
| Gần trùng | pHash 64-bit so với **ảnh giữ lại gần nhất** của cùng video. Loại nếu khoảng cách Hamming `<= ngưỡng` | bật, 4 |
| Luôn giữ sau N giây | Dù trùng, cứ N giây vẫn giữ 1 ảnh (xe dừng đèn đỏ vẫn có người đi bộ, xe máy di chuyển) | 10 s |

Gợi ý:
- Chạy thử một video, mở `logs/report_*.csv` bằng Excel, xem cột `blur_score` của những ảnh bạn thấy mờ/nét
  và đặt ngưỡng ở giữa. Video ban đêm/mưa có `blur_score` thấp → giảm ngưỡng (15–25) hoặc tắt lọc mờ.
- Còn nhiều ảnh gần giống nhau → tăng ngưỡng pHash lên 6–8. Mất ảnh khác nhau → giảm xuống 2–3.
- 1–2 giây/frame thường cân bằng tốt giữa độ đa dạng và số lượng ảnh.

Để dataset đa dạng cho 11 lớp (Car, Bus, Truck, Other vehicle, Motorcycle, Motorcyclist, Bicycle, Cyclist,
Pedestrian, Sign, Traffic light): trộn video nhiều khung giờ (ngày/đêm/mưa) và bối cảnh (phố, ngã tư, cao tốc).

---

## 5. Lưu ý chất lượng ảnh

- **PNG**: không mất dữ liệu so với frame đã giải mã (file lớn).
- **JPG**: có nén; dùng chất lượng 95–100 để gần như không khác biệt.
- Ảnh được ghi trực tiếp từ frame gốc của OpenCV, không chuyển đổi màu. Chỉ ảnh xem trước trên giao diện bị thu nhỏ.

---

## 6. Lỗi thường gặp

| Lỗi | Cách khắc phục |
|---|---|
| `'python' is not recognized` | Cài lại Python, tick *Add python.exe to PATH*; hoặc dùng `py` thay cho `python` |
| `ModuleNotFoundError: No module named 'cv2'` / `PIL` | `python -m pip install -r requirements.txt` (nhớ kích hoạt `.venv` nếu dùng) |
| `No module named '_tkinter'` / `tkinter` | Chạy lại trình cài Python → *Modify* → tick *tcl/tk and IDLE* |
| `Activate.ps1 cannot be loaded ...` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi kích hoạt lại |
| `ImportError: DLL load failed` khi import cv2 | Cài [Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe), hoặc `python -m pip install --force-reinstall opencv-python` |
| Xung đột với `opencv-python-headless` / `opencv-contrib-python` | `python -m pip uninstall -y opencv-python-headless opencv-contrib-python opencv-python` rồi cài lại requirements |
| Video báo "OpenCV không mở được" | Codec lạ (vd HEVC/H.265) hoặc đường dẫn có dấu tiếng Việt. Đổi tên/di chuyển file sang thư mục không dấu, hoặc chuyển mã: `ffmpeg -i in.mov -c:v libx264 -crf 12 out.mp4` |
| FPS hiển thị `?` | Video không có thông tin FPS; chương trình giả định 30 FPS |
| Tên ảnh có ký tự lạ | Tiền tố được chuyển sang ASCII (vd `Đường 1` → `Duong_1_000001.jpg`) để CVAT/YOLO xử lý ổn định |

---

## 7. Kiến trúc mã nguồn

```
extract_frames.py
├── ExtractionConfig        cấu hình (khoảng thời gian, định dạng, tiền tố, ngưỡng lọc) + validate()
├── VideoInfo / probe_video đọc độ phân giải, FPS, tổng frame, thời lượng
├── open_capture            mở video, thử lần lượt backend ANY -> FFMPEG -> MSMF
├── SequentialNamer         đặt tên images_000001.jpg, tiếp nối số lớn nhất đã có (không ghi đè)
├── write_image_exclusive   imencode + open('xb'): hỗ trợ đường dẫn Unicode, không bao giờ ghi đè
├── FrameQualityAnalyzer    frame lỗi/một màu, Laplacian Variance, pHash 64-bit, Hamming
├── FrameExtractor          vòng lặp trích xuất trong worker thread, Stop / Bỏ qua video,
│                           gửi tiến trình qua callback, ghi log + báo cáo CSV
├── run_gui (App - Tkinter) giao diện; nhận tin nhắn từ worker qua queue.Queue + after()
└── run_cli                 chế độ dòng lệnh
```
