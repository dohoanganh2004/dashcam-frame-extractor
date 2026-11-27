# Dashcam Frame Extractor

Công cụ trích xuất frame từ video dashcam thành ảnh JPG/PNG để xây dựng dataset
instance segmentation giao thông (YOLO26n-seg, 11 lớp), gán nhãn sau bằng CVAT.

Ảnh đầu ra là **frame gốc** của video: không resize, không crop, không đổi màu, không filter,
không vẽ bbox/polygon/mask/chữ/watermark. Chương trình **không** chạy object detection và **không** gán nhãn.

## 1. Kiến trúc

```
extract_frames.py
├── ExtractionConfig        cấu hình (khoảng thời gian, định dạng, ngưỡng lọc) + validate()
├── VideoInfo / probe_video đọc độ phân giải, FPS, tổng frame, thời lượng
├── open_capture            mở video, thử lần lượt backend ANY -> FFMPEG -> MSMF
├── SequentialNamer         đặt tên images_000001.jpg, tiếp nối số lớn nhất đã có (không ghi đè)
├── write_image_exclusive   imencode + open('xb'): hỗ trợ đường dẫn Unicode, không bao giờ ghi đè
├── FrameQualityAnalyzer    frame lỗi/một màu, Laplacian Variance, pHash 64-bit, Hamming
├── FrameExtractor          vòng lặp trích xuất (chạy trong worker thread), Stop / Bỏ qua video,
│                           gửi tiến trình qua callback, ghi log + báo cáo CSV
├── run_gui (App - Tkinter) giao diện; nhận tin nhắn từ worker qua queue.Queue + after()
│                           nên giao diện không bị treo
└── run_cli                 chế độ dòng lệnh (tùy chọn)
```

Cấu trúc thư mục:

```
DashcamDataset/
├── videos/                 đặt video dashcam vào đây (không bắt buộc)
├── dataset/
│   ├── images/             ảnh được giữ lại  -> đưa vào CVAT
│   │   ├── images_000001.jpg
│   │   └── ...
│   └── rejected/           ảnh bị loại (không xóa), chia theo lý do
│       ├── blur/
│       ├── duplicate/
│       └── corrupt/
├── logs/
│   ├── extract_YYYYmmdd_HHMMSS.log   nhật ký chạy
│   └── report_YYYYmmdd_HHMMSS.csv    từng frame: thời điểm, file, giữ/loại, blur_score, khoảng cách pHash
├── extract_frames.py
├── requirements.txt
└── run.bat
```

Các thư mục được tự tạo khi chạy lần đầu.

## 2. Cài đặt trên Windows

1. Cài **Python 3.9+** từ https://www.python.org/downloads/ — khi cài, tick **"Add python.exe to PATH"**
   và giữ tùy chọn **"tcl/tk and IDLE"** (cần cho Tkinter).
2. Mở PowerShell trong thư mục `DashcamDataset` (Shift + chuột phải vào thư mục → *Open in Terminal*).
3. (Khuyến nghị) tạo môi trường ảo:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Cài thư viện:

```powershell
python -m pip install -r requirements.txt
```

## 3. Chạy

Giao diện (hoặc nhấp đúp `run.bat`):

```powershell
python extract_frames.py
```

Các bước:
1. **Chọn video...** (một hoặc nhiều file) hoặc **Chọn thư mục video...** (tick *Gồm thư mục con* nếu cần).
   Bảng hiển thị độ phân giải, FPS, thời lượng, tổng frame và số ảnh ước tính.
2. **Chọn thư mục lưu ảnh** (mặc định `DashcamDataset\dataset`).
3. Chọn khoảng thời gian 1 / 2 / 3 / 5 / 10 giây/frame hoặc gõ số tùy chỉnh (vd `1.5`, `0.5`).
   Ví dụ: video 10 phút, 2 giây/frame → khoảng 300 ảnh.
4. **Tiền tố tên ảnh** (mặc định `images`): ảnh có tên `images_000001.jpg`, `images_000002.jpg`, ...
   Số thứ tự nối tiếp qua tất cả video và các lần chạy. Để trống ô này nếu muốn đặt theo tên video (`video01_000001.jpg`).
   Tên gốc của video ứng với từng ảnh được ghi trong `logseport_*.csv` (cột `video`).
5. Bật/tắt bộ lọc, chỉnh ngưỡng → **Start**.
6. **Bỏ qua video này**: dừng video hiện tại, chuyển sang video kế tiếp. **Stop**: dừng toàn bộ.
   Ảnh đã lưu vẫn giữ nguyên; chạy lại sẽ đánh số tiếp, không ghi đè.

Dòng lệnh (không giao diện):

```powershell
python extract_frames.py --cli -i videos -o dataset --interval 2
```

Xem tất cả tùy chọn: `python extract_frames.py --help`.

## 4. Bộ lọc & cách chỉnh ngưỡng

Mặc định ngưỡng được đặt **nhẹ tay** để không mất tình huống giao thông. Mọi ảnh bị loại đều nằm
trong `rejected\<lý do>\` với cùng kiểu tên, muốn dùng lại chỉ cần chuyển file về `images\`.

| Bộ lọc | Cách hoạt động | Mặc định |
|---|---|---|
| Frame lỗi | Không đọc được → bỏ qua và ghi log (không thể lưu). Frame một màu (đen/xám/xanh do lỗi giải mã) hoặc đổi kích thước → `rejected\corrupt` | bật |
| Ảnh mờ | Laplacian Variance trên bản xám thu nhỏ rộng 640 px (chỉ để phân tích). Loại nếu `< ngưỡng` | bật, 30 |
| Gần trùng | pHash 64-bit, so với **ảnh giữ lại gần nhất** của cùng video. Loại nếu Hamming `<= ngưỡng` | bật, 4 |
| Luôn giữ sau N giây | Dù trùng, cứ N giây vẫn giữ 1 ảnh (xe dừng đèn đỏ vẫn có người đi bộ, xe máy chuyển động) | 10 s |

Gợi ý chỉnh:
- Chạy thử 1 video, mở `logs\report_*.csv` (Excel), xem cột `blur_score` của ảnh bạn thấy mờ/nét,
  đặt ngưỡng nằm giữa. Video ban đêm/mưa thường có blur_score thấp → giảm ngưỡng (15–25) hoặc tắt lọc mờ.
- Còn nhiều ảnh gần giống nhau → tăng ngưỡng pHash lên 6–8. Mất ảnh khác nhau → giảm xuống 2–3.
- Khoảng 1–2 giây/frame thường cân bằng tốt giữa đa dạng và số lượng cho dashcam.

Để dataset đa dạng (xe con, bus, xe tải, xe máy, người đi xe máy, xe đạp, người đi bộ, biển báo, đèn giao thông):
trộn video ở nhiều khung giờ (ngày/đêm/mưa), đường phố/ngã tư/cao tốc; lọc trùng giúp giảm frame
đứng yên, còn "luôn giữ sau N giây" giữ lại các cảnh dừng chờ đèn — nơi thường có nhiều người đi bộ và xe máy.

## 5. Lưu ý chất lượng ảnh

- **PNG**: không mất dữ liệu so với frame đã giải mã (file lớn).
- **JPG**: mã hóa lại có nén; dùng chất lượng 95–100 để gần như không khác biệt.
- Ảnh được ghi từ frame BGR gốc OpenCV, không chuyển đổi màu. (Chỉ ảnh xem trước trên giao diện được thu nhỏ.)

## 6. Lỗi thường gặp

| Lỗi | Cách khắc phục |
|---|---|
| `'python' is not recognized` | Cài lại Python và tick *Add python.exe to PATH*, hoặc dùng `py extract_frames.py` |
| `ModuleNotFoundError: No module named 'cv2'` / `PIL` | `python -m pip install -r requirements.txt` (đã kích hoạt `.venv` nếu dùng) |
| `No module named '_tkinter'` / `tkinter` | Chạy lại trình cài Python → *Modify* → tick *tcl/tk and IDLE* |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi kích hoạt lại, hoặc bỏ qua venv |
| `ImportError: DLL load failed` khi import cv2 | Cài [Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe); hoặc `python -m pip install --force-reinstall opencv-python` |
| Lỗi xung đột khi đã có `opencv-python-headless` / `opencv-contrib-python` | `python -m pip uninstall -y opencv-python-headless opencv-contrib-python opencv-python` rồi cài lại requirements |
| Video báo "OpenCV không mở được" | Codec lạ (vd HEVC/H.265 trên một số bản) hoặc đường dẫn có dấu tiếng Việt. Đổi tên/di chuyển file sang thư mục không dấu, hoặc chuyển mã: `ffmpeg -i in.mov -c:v libx264 -crf 12 out.mp4` |
| FPS hiển thị `?` | Video không có thông tin FPS; chương trình giả định 30 FPS |
| Tên ảnh có ký tự lạ | Tiền tố được chuyển sang ASCII (vd `Đường 1` → `Duong_1_000001.jpg`) để CVAT/YOLO xử lý ổn định |
