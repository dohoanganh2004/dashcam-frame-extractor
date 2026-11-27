# -*- coding: utf-8 -*-
"""
extract_frames.py - Trích xuất frame từ video dashcam để xây dựng dataset
huấn luyện YOLO26n-seg (instance segmentation giao thông, 11 lớp, gán nhãn bằng CVAT).

NGUYÊN TẮC: ảnh xuất ra là frame GỐC giải mã từ video
    - không resize, không crop, giữ nguyên độ phân giải và tỷ lệ khung hình
    - không đổi màu, không áp filter
    - không vẽ bbox / polygon / mask / chữ / watermark
    - không object detection, không tự gán nhãn
Các bộ lọc (mờ, trùng lặp, lỗi) chỉ PHÂN TÍCH trên một bản sao thu nhỏ trong bộ nhớ;
ảnh bị loại được LƯU sang thư mục `rejected/<lý do>/` chứ không bị xóa.

Chạy giao diện:  python extract_frames.py
Chạy dòng lệnh:  python extract_frames.py --cli -i videos -o dataset --interval 2
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import queue
import re
import sys
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    import cv2
    import numpy as np
except ImportError as _exc:  # pragma: no cover - chỉ chạy khi thiếu thư viện
    _msg = (
        "Thiếu thư viện OpenCV hoặc NumPy.\n\n"
        "Cài đặt bằng lệnh (mở PowerShell trong thư mục chương trình):\n"
        "    python -m pip install -r requirements.txt\n\n"
        f"Chi tiết lỗi: {_exc}"
    )
    print(_msg, file=sys.stderr)
    try:
        import tkinter as _tk
        from tkinter import messagebox as _mb

        _r = _tk.Tk()
        _r.withdraw()
        _mb.showerror("Thiếu thư viện", _msg)
        _r.destroy()
    except Exception:
        pass
    sys.exit(1)

# --------------------------------------------------------------------------- #
# Hằng số & đường dẫn mặc định
# --------------------------------------------------------------------------- #
APP_NAME = "Dashcam Frame Extractor"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEOS_DIR = APP_DIR / "videos"
DEFAULT_DATASET_DIR = APP_DIR / "dataset"
LOGS_DIR = APP_DIR / "logs"

VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg",
    ".ts", ".mts", ".m2ts", ".3gp", ".webm",
)

IMAGES_SUBDIR = "images"
REJECTED_SUBDIR = "rejected"

# Lý do loại ảnh -> thư mục con trong rejected/
REASON_CORRUPT = "corrupt"
REASON_BLUR = "blur"
REASON_DUPLICATE = "duplicate"

ANALYSIS_WIDTH = 640          # chỉ dùng để phân tích (blur/pHash), KHÔNG ảnh hưởng ảnh lưu
UNIFORM_STD_THRESHOLD = 2.0   # độ lệch chuẩn xám < ngưỡng => frame một màu (đen/xám/xanh lỗi)
MAX_CONSECUTIVE_GRAB_FAILS = 30


# --------------------------------------------------------------------------- #
# Cấu hình & thống kê
# --------------------------------------------------------------------------- #
@dataclass
class ExtractionConfig:
    output_dir: Path = DEFAULT_DATASET_DIR
    name_prefix: str = "images"        # tên ảnh: <prefix>_000001.jpg; để trống = dùng tên video
    interval_sec: float = 2.0
    image_format: str = "jpg"          # "jpg" | "png"
    jpg_quality: int = 95              # 1..100
    png_compression: int = 3           # 0..9 (PNG luôn lossless)
    filter_corrupt: bool = True
    filter_blur: bool = True
    blur_threshold: float = 30.0       # Laplacian variance (tính trên ảnh rộng 640px)
    filter_duplicate: bool = True
    phash_threshold: int = 4           # khoảng cách Hamming <= ngưỡng => gần trùng
    force_keep_sec: float = 10.0       # dù trùng, vẫn giữ 1 ảnh sau mỗi N giây (0 = tắt)

    def validate(self) -> None:
        if not (self.interval_sec > 0):
            raise ValueError("Khoảng thời gian trích xuất phải > 0 giây.")
        if self.image_format not in ("jpg", "png"):
            raise ValueError("Định dạng ảnh phải là jpg hoặc png.")
        if not (1 <= self.jpg_quality <= 100):
            raise ValueError("Chất lượng JPG phải trong khoảng 1-100.")
        if not (0 <= self.png_compression <= 9):
            raise ValueError("Mức nén PNG phải trong khoảng 0-9.")
        if self.blur_threshold < 0:
            raise ValueError("Ngưỡng mờ phải >= 0.")
        if not (0 <= self.phash_threshold <= 64):
            raise ValueError("Ngưỡng pHash phải trong khoảng 0-64.")
        if self.force_keep_sec < 0:
            raise ValueError("Thời gian 'luôn giữ' phải >= 0.")

    @property
    def extension(self) -> str:
        return ".jpg" if self.image_format == "jpg" else ".png"

    @property
    def images_dir(self) -> Path:
        return Path(self.output_dir) / IMAGES_SUBDIR

    @property
    def rejected_dir(self) -> Path:
        return Path(self.output_dir) / REJECTED_SUBDIR


@dataclass
class ExtractionStats:
    frames_read: int = 0        # số frame đã giải mã/đọc qua
    frames_processed: int = 0   # số frame được lấy mẫu theo khoảng thời gian & đánh giá
    saved: int = 0              # ảnh lưu vào images/
    rejected: int = 0           # ảnh chuyển vào rejected/
    rejected_corrupt: int = 0
    rejected_blur: int = 0
    rejected_duplicate: int = 0
    read_errors: int = 0        # frame không đọc được (không thể lưu)
    videos_done: int = 0
    videos_skipped: int = 0
    videos_failed: int = 0


@dataclass
class VideoInfo:
    path: Path
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_sec: float = 0.0
    fps_reliable: bool = True
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}" if self.width > 0 else "?"

    def estimated_images(self, interval_sec: float) -> int:
        if not self.ok or self.duration_sec <= 0 or interval_sec <= 0:
            return 0
        last_t = max(0.0, (self.frame_count - 1) / self.fps) if self.frame_count else self.duration_sec
        return int(last_t / interval_sec + 1e-9) + 1


# --------------------------------------------------------------------------- #
# Tiện ích video / file
# --------------------------------------------------------------------------- #
def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "?"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def open_capture(path: Path) -> Optional["cv2.VideoCapture"]:
    """Mở video, thử lần lượt các backend phổ biến trên Windows."""
    backends = [cv2.CAP_ANY, cv2.CAP_FFMPEG]
    if sys.platform.startswith("win") and hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)
    for backend in backends:
        cap = None
        try:
            cap = cv2.VideoCapture(str(path), backend)
            if cap.isOpened():
                return cap
        except Exception:
            pass
        if cap is not None:
            cap.release()
    return None


def probe_video(path: Path) -> VideoInfo:
    """Đọc thông tin video: độ phân giải, FPS, tổng frame, thời lượng."""
    info = VideoInfo(path=Path(path))
    cap = None
    try:
        if not info.path.is_file():
            info.error = "File không tồn tại"
            return info
        cap = open_capture(info.path)
        if cap is None:
            hint = ""
            if not str(info.path).isascii():
                hint = " (đường dẫn có ký tự Unicode - hãy thử đổi tên/di chuyển sang thư mục chỉ có ký tự không dấu)"
            info.error = "OpenCV không mở được video - codec/định dạng không hỗ trợ" + hint
            return info

        info.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        info.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0 or fps > 1000:
            info.fps = 30.0
            info.fps_reliable = False
        else:
            info.fps = fps

        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info.frame_count = max(count, 0)
        info.duration_sec = info.frame_count / info.fps if info.frame_count else 0.0

        if info.width <= 0 or info.height <= 0:
            ok, frame = cap.read()
            if ok and frame is not None:
                info.height, info.width = frame.shape[:2]
            else:
                info.error = "Không đọc được frame nào từ video"
    except Exception as exc:
        info.error = f"Lỗi khi đọc thông tin video: {exc}"
    finally:
        if cap is not None:
            cap.release()
    return info


def find_videos(folder: Path, recursive: bool = False) -> List[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    videos = [p for p in iterator if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(videos, key=lambda p: str(p).lower())


def sanitize_prefix(name: str) -> str:
    """Tên file video -> tiền tố an toàn, chỉ ASCII (CVAT/YOLO xử lý ổn định hơn)."""
    name = name.replace("đ", "d").replace("Đ", "D")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")
    return name or "video"


def write_image_exclusive(path: Path, frame: "np.ndarray", cfg: ExtractionConfig) -> None:
    """
    Mã hóa & ghi ảnh. Dùng cv2.imencode + open(..., 'xb'):
      - hỗ trợ đường dẫn Unicode trên Windows (cv2.imwrite thì không)
      - chế độ 'x' đảm bảo KHÔNG BAO GIỜ ghi đè file đã tồn tại (raise FileExistsError)
    Frame được ghi nguyên vẹn (BGR gốc từ OpenCV), không chỉnh sửa gì.
    """
    if cfg.image_format == "jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpg_quality)]
    else:
        params = [cv2.IMWRITE_PNG_COMPRESSION, int(cfg.png_compression)]
    ok, buf = cv2.imencode(cfg.extension, frame, params)
    if not ok:
        raise IOError(f"OpenCV không mã hóa được ảnh {path.name}")
    with open(path, "xb") as f:
        f.write(buf.tobytes())


class SequentialNamer:
    """
    Sinh tên tuần tự  <prefix>_000001.jpg.
    Quét sẵn images/ và rejected/ để tiếp tục số thứ tự lớn nhất -> chạy lại nhiều lần
    cũng không trùng/ghi đè ảnh cũ.
    """

    def __init__(self, prefix: str, search_dirs: List[Path], extension: str):
        self.prefix = prefix
        self.extension = extension
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
        max_idx = 0
        for d in search_dirs:
            if not d.exists():
                continue
            for p in d.rglob(f"{prefix}_*"):
                m = pattern.match(p.name)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
        self.next_index = max_idx + 1

    def next_name(self) -> str:
        name = f"{self.prefix}_{self.next_index:06d}{self.extension}"
        self.next_index += 1
        return name


# --------------------------------------------------------------------------- #
# Bộ lọc chất lượng (chỉ phân tích, không sửa ảnh)
# --------------------------------------------------------------------------- #
class FrameQualityAnalyzer:
    @staticmethod
    def analysis_gray(frame: "np.ndarray") -> "np.ndarray":
        """Bản sao xám thu nhỏ về rộng 640px để phân tích; ngưỡng ổn định với mọi độ phân giải."""
        h, w = frame.shape[:2]
        if w > ANALYSIS_WIDTH:
            new_h = max(1, int(round(h * ANALYSIS_WIDTH / w)))
            small = cv2.resize(frame, (ANALYSIS_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        if small.ndim == 3:
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small

    @staticmethod
    def corrupt_reason(frame: Optional["np.ndarray"], gray: Optional["np.ndarray"],
                       expected_shape: Optional[Tuple[int, int]]) -> Optional[str]:
        if frame is None or frame.size == 0:
            return "frame rỗng"
        if frame.ndim not in (2, 3):
            return f"số chiều bất thường ({frame.ndim})"
        if expected_shape is not None and frame.shape[:2] != expected_shape:
            return f"kích thước thay đổi {frame.shape[1]}x{frame.shape[0]}"
        if gray is not None and float(gray.std()) < UNIFORM_STD_THRESHOLD:
            return "frame một màu (đen/xám/lỗi giải mã)"
        return None

    @staticmethod
    def blur_score(gray: "np.ndarray") -> float:
        """Laplacian variance: càng nhỏ càng mờ."""
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def phash(gray: "np.ndarray") -> int:
        """Perceptual hash 64-bit (DCT 32x32 -> 8x8 tần số thấp, so với median) - cùng thuật toán ImageHash.phash."""
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        low = cv2.dct(small)[:8, :8]
        bits = (low > np.median(low)).flatten()
        value = 0
        for b in bits:
            value = (value << 1) | int(b)
        return value

    @staticmethod
    def hamming(a: int, b: int) -> int:
        return bin(a ^ b).count("1")


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOGGER_NAME = "dashcam_extractor"


def setup_logging() -> Tuple[logging.Logger, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"extract_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if sys.stderr is not None:  # pythonw.exe không có console
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    logger.propagate = False
    return logger, log_path


class QueueLogHandler(logging.Handler):
    """Đẩy log sang hàng đợi để GUI hiển thị (thread-safe)."""

    def __init__(self, q: "queue.Queue"):
        super().__init__()
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put(("log", record.levelno, self.format(record)))
        except Exception:
            self.handleError(record)


# --------------------------------------------------------------------------- #
# Bộ trích xuất (chạy trong worker thread)
# --------------------------------------------------------------------------- #
Emit = Callable[[tuple], None]


class FrameExtractor:
    PROGRESS_INTERVAL = 0.15   # giây giữa 2 lần báo tiến trình
    PREVIEW_INTERVAL = 0.8     # giây giữa 2 lần gửi ảnh xem trước

    CSV_HEADER = ["video", "frame_index", "timestamp_sec", "file", "status", "reason",
                  "blur_score", "phash_distance"]

    def __init__(self, videos: List[Path], config: ExtractionConfig, emit: Emit,
                 logger: logging.Logger, want_preview: bool = False):
        self.videos = [Path(v) for v in videos]
        self.cfg = config
        self.emit = emit
        self.log = logger
        self.want_preview = want_preview
        self.stats = ExtractionStats()
        self.stop_event = threading.Event()
        self.skip_event = threading.Event()
        self.analyzer = FrameQualityAnalyzer()
        self.report_path = LOGS_DIR / f"report_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self._last_progress = 0.0
        self._last_preview = 0.0
        self._frames_before = 0
        self._total_frames = 0

    # ---- điều khiển ----
    def request_stop(self) -> None:
        self.stop_event.set()

    def request_skip(self) -> None:
        self.skip_event.set()

    # ---- chạy chính ----
    def run(self) -> ExtractionStats:
        cfg = self.cfg
        cfg.validate()
        cfg.images_dir.mkdir(parents=True, exist_ok=True)
        cfg.rejected_dir.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

        self.log.info("=" * 70)
        self.log.info("BẮT ĐẦU: %d video | %.3g giây/frame | %s | lọc lỗi=%s, mờ=%s (ngưỡng %.1f), "
                      "trùng=%s (Hamming<=%d, luôn giữ sau %.0fs)",
                      len(self.videos), cfg.interval_sec, cfg.image_format.upper(),
                      cfg.filter_corrupt, cfg.filter_blur, cfg.blur_threshold,
                      cfg.filter_duplicate, cfg.phash_threshold, cfg.force_keep_sec)
        self.log.info("Thư mục ảnh: %s", cfg.images_dir)
        self.log.info("Thư mục ảnh loại: %s", cfg.rejected_dir)

        infos = [probe_video(v) for v in self.videos]
        self._total_frames = sum(i.frame_count for i in infos if i.ok)

        with open(self.report_path, "w", newline="", encoding="utf-8-sig") as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow(self.CSV_HEADER)
            for idx, info in enumerate(infos):
                if self.stop_event.is_set():
                    break
                self.skip_event.clear()
                self.emit(("video_start", idx, len(infos), str(info.path)))
                try:
                    status = self._process_video(info, writer)
                except Exception as exc:
                    self.stats.videos_failed += 1
                    self.log.exception("Lỗi khi xử lý %s: %s", info.path.name, exc)
                    status = f"Lỗi: {exc}"
                fcsv.flush()
                self.emit(("video_end", idx, str(info.path), status))
                self._frames_before += info.frame_count if info.ok else 0

        self._send_progress(force=True, video_pct=100.0 if not self.stop_event.is_set() else None)
        self.log.info("KẾT THÚC%s: đã xử lý %d frame, lưu %d ảnh, loại %d (lỗi %d, mờ %d, trùng %d), "
                      "lỗi đọc %d | video xong %d, bỏ qua %d, lỗi %d",
                      " (người dùng dừng)" if self.stop_event.is_set() else "",
                      self.stats.frames_processed, self.stats.saved, self.stats.rejected,
                      self.stats.rejected_corrupt, self.stats.rejected_blur,
                      self.stats.rejected_duplicate, self.stats.read_errors,
                      self.stats.videos_done, self.stats.videos_skipped, self.stats.videos_failed)
        self.log.info("Báo cáo chi tiết từng frame: %s", self.report_path)
        return self.stats

    def _process_video(self, info: VideoInfo, writer: "csv.writer") -> str:
        cfg = self.cfg
        name = info.path.name
        if not info.ok:
            self.stats.videos_failed += 1
            self.log.error("Bỏ qua %s: %s", name, info.error)
            return f"Lỗi: {info.error}"

        self.log.info("--- Video: %s | %s | %.3f FPS%s | %s | %d frame | ước tính ~%d ảnh",
                      name, info.resolution, info.fps,
                      "" if info.fps_reliable else " (FPS không xác định, giả định 30)",
                      format_duration(info.duration_sec), info.frame_count,
                      info.estimated_images(cfg.interval_sec))

        cap = open_capture(info.path)
        if cap is None:
            self.stats.videos_failed += 1
            self.log.error("Không mở được %s", name)
            return "Lỗi: không mở được"

        # Tiền tố chung (mặc định "images") -> số thứ tự nối tiếp qua tất cả video;
        # để trống -> dùng tên file video.
        custom = (cfg.name_prefix or "").strip()
        prefix = sanitize_prefix(custom) if custom else sanitize_prefix(info.path.stem)
        namer = SequentialNamer(prefix, [cfg.images_dir, cfg.rejected_dir], cfg.extension)
        if namer.next_index > 1:
            self.log.info("Đã có ảnh '%s_*' từ trước, tiếp tục đánh số từ %06d (không ghi đè).",
                          prefix, namer.next_index)

        fps = info.fps
        next_t = 0.0
        frame_idx = -1
        consecutive_fails = 0
        expected_shape: Optional[Tuple[int, int]] = None
        last_hash: Optional[int] = None
        last_kept_t = float("-inf")
        saved_here = rejected_here = 0

        try:
            while True:
                if self.stop_event.is_set() or self.skip_event.is_set():
                    break

                if not cap.grab():
                    consecutive_fails += 1
                    # Có thể chỉ là 1 frame hỏng giữa video -> thử đọc tiếp vài lần
                    if (info.frame_count and frame_idx + 2 < info.frame_count
                            and consecutive_fails <= MAX_CONSECUTIVE_GRAB_FAILS):
                        frame_idx += 1
                        self.stats.read_errors += 1
                        continue
                    break
                consecutive_fails = 0
                frame_idx += 1
                self.stats.frames_read += 1
                t = frame_idx / fps

                if t + 1e-9 < next_t:
                    self._send_progress(info=info, frame_idx=frame_idx)
                    continue
                while next_t <= t + 1e-9:
                    next_t += cfg.interval_sec

                ok, frame = cap.retrieve()
                self.stats.frames_processed += 1
                if not ok or frame is None or frame.size == 0:
                    self.stats.read_errors += 1
                    self.log.warning("%s: frame %d (%.2fs) không đọc được - bỏ qua.", name, frame_idx, t)
                    writer.writerow([name, frame_idx, f"{t:.3f}", "", "error", "unreadable", "", ""])
                    continue

                reason, detail, blur, dist, h = self._evaluate(frame, t, expected_shape, last_hash, last_kept_t)
                if expected_shape is None and reason != REASON_CORRUPT:
                    expected_shape = frame.shape[:2]

                target_dir = cfg.images_dir if reason is None else cfg.rejected_dir / reason
                target_dir.mkdir(parents=True, exist_ok=True)
                file_name = self._save(frame, target_dir, namer)

                if reason is None:
                    self.stats.saved += 1
                    saved_here += 1
                    last_hash = h
                    last_kept_t = t
                    self._maybe_preview(frame, file_name)
                else:
                    self.stats.rejected += 1
                    rejected_here += 1
                    setattr(self.stats, f"rejected_{reason}", getattr(self.stats, f"rejected_{reason}") + 1)
                    self.log.info("Loại %s -> rejected/%s (%s)", file_name, reason, detail)

                writer.writerow([name, frame_idx, f"{t:.3f}", file_name,
                                 "kept" if reason is None else "rejected", reason or "",
                                 f"{blur:.2f}" if blur is not None else "",
                                 dist if dist is not None else ""])
                self._send_progress(info=info, frame_idx=frame_idx)
        finally:
            cap.release()

        if self.stop_event.is_set():
            status = f"Đã dừng ({saved_here} ảnh)"
            self.stats.videos_skipped += 1
        elif self.skip_event.is_set():
            status = f"Bỏ qua giữa chừng ({saved_here} ảnh)"
            self.stats.videos_skipped += 1
            self.log.warning("Người dùng bỏ qua phần còn lại của %s.", name)
        else:
            status = f"Xong: {saved_here} ảnh, loại {rejected_here}"
            self.stats.videos_done += 1
        self.log.info("%s -> %s", name, status)
        return status

    def _evaluate(self, frame, t, expected_shape, last_hash, last_kept_t):
        """Trả về (reason|None, mô tả, blur_score, hamming_distance, phash)."""
        cfg = self.cfg
        gray = self.analyzer.analysis_gray(frame)

        if cfg.filter_corrupt:
            bad = self.analyzer.corrupt_reason(frame, gray, expected_shape)
            if bad:
                return REASON_CORRUPT, bad, None, None, None

        blur = self.analyzer.blur_score(gray)
        h = self.analyzer.phash(gray)
        dist = self.analyzer.hamming(h, last_hash) if last_hash is not None else None

        if cfg.filter_blur and blur < cfg.blur_threshold:
            return REASON_BLUR, f"Laplacian var={blur:.1f} < {cfg.blur_threshold:g}", blur, dist, h

        if cfg.filter_duplicate and dist is not None and dist <= cfg.phash_threshold:
            within_window = cfg.force_keep_sec <= 0 or (t - last_kept_t) < cfg.force_keep_sec
            if within_window:
                return REASON_DUPLICATE, f"Hamming={dist} <= {cfg.phash_threshold}", blur, dist, h

        return None, "", blur, dist, h

    def _save(self, frame, target_dir: Path, namer: SequentialNamer) -> str:
        for _ in range(100000):
            file_name = namer.next_name()
            path = target_dir / file_name
            # Tên phải chưa tồn tại ở cả images/ lẫn rejected/ để dễ khôi phục ảnh bị loại
            if path.exists() or (self.cfg.images_dir / file_name).exists():
                continue
            try:
                write_image_exclusive(path, frame, self.cfg)
                return file_name
            except FileExistsError:
                continue
        raise IOError("Không tìm được tên file trống để lưu ảnh")

    # ---- giao tiếp với GUI/CLI ----
    def _send_progress(self, info: Optional[VideoInfo] = None, frame_idx: int = 0,
                       force: bool = False, video_pct: Optional[float] = None) -> None:
        now = time.monotonic()
        if not force and now - self._last_progress < self.PROGRESS_INTERVAL:
            return
        self._last_progress = now
        if info is not None and info.frame_count > 0:
            video_pct = min(100.0, 100.0 * (frame_idx + 1) / info.frame_count)
        overall = None
        if self._total_frames > 0:
            done = self._frames_before + (frame_idx + 1 if info is not None else 0)
            overall = min(100.0, 100.0 * done / self._total_frames)
        self.emit(("progress", video_pct, overall, asdict(self.stats)))

    def _maybe_preview(self, frame, file_name: str) -> None:
        if not self.want_preview:
            return
        now = time.monotonic()
        if now - self._last_preview < self.PREVIEW_INTERVAL:
            return
        self._last_preview = now
        h, w = frame.shape[:2]
        scale = min(360 / w, 203 / h, 1.0)
        thumb = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
        # Chỉ chuyển màu bản thumbnail để hiển thị trên Tkinter (RGB); ảnh lưu không bị ảnh hưởng.
        thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB) if thumb.ndim == 3 else thumb
        self.emit(("preview", thumb, file_name))


# --------------------------------------------------------------------------- #
# Giao diện Tkinter
# --------------------------------------------------------------------------- #
def run_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    try:
        from PIL import Image, ImageTk
        has_pil = True
    except ImportError:
        has_pil = False

    if sys.platform.startswith("win"):
        try:  # chữ sắc nét trên màn hình DPI cao
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    class App(tk.Tk):
        POLL_MS = 100

        def __init__(self):
            super().__init__()
            self.title(APP_NAME)
            self.geometry("1180x860")
            self.minsize(980, 700)

            for d in (DEFAULT_VIDEOS_DIR, DEFAULT_DATASET_DIR / IMAGES_SUBDIR,
                      DEFAULT_DATASET_DIR / REJECTED_SUBDIR, LOGS_DIR):
                d.mkdir(parents=True, exist_ok=True)

            self.q: "queue.Queue" = queue.Queue()
            self.logger, self.log_path = setup_logging()
            self.logger.addHandler(QueueLogHandler(self.q))

            self.videos: Dict[str, VideoInfo] = {}
            self.extractor: Optional[FrameExtractor] = None
            self.worker: Optional[threading.Thread] = None
            self._preview_img = None

            # biến giao diện
            self.output_var = tk.StringVar(value=str(DEFAULT_DATASET_DIR))
            self.prefix_var = tk.StringVar(value="images")
            self.interval_var = tk.StringVar(value="2")
            self.format_var = tk.StringVar(value="jpg")
            self.quality_var = tk.StringVar(value="95")
            self.recursive_var = tk.BooleanVar(value=False)
            self.f_corrupt = tk.BooleanVar(value=True)
            self.f_blur = tk.BooleanVar(value=True)
            self.blur_thr = tk.StringVar(value="30")
            self.f_dup = tk.BooleanVar(value=True)
            self.dup_thr = tk.StringVar(value="4")
            self.force_keep = tk.StringVar(value="10")
            self.status_var = tk.StringVar(value="Sẵn sàng. Hãy chọn video và thư mục lưu ảnh.")
            self.current_var = tk.StringVar(value="-")
            self.stat_vars = {k: tk.StringVar(value="0") for k in
                              ("frames_processed", "saved", "rejected", "read_errors", "detail")}
            self.stat_vars["detail"].set("mờ 0 | trùng 0 | lỗi 0")

            self._build_ui()
            self.interval_var.trace_add("write", lambda *_: self._refresh_estimates())
            self.protocol("WM_DELETE_WINDOW", self._on_close)
            self.after(self.POLL_MS, self._poll_queue)
            self.logger.info("Khởi động %s - OpenCV %s - log: %s", APP_NAME, cv2.__version__, self.log_path)

        # ------------------------------------------------------------------ UI
        def _build_ui(self):
            pad = {"padx": 6, "pady": 4}
            root = ttk.Frame(self, padding=8)
            root.pack(fill="both", expand=True)
            root.columnconfigure(0, weight=1)
            root.rowconfigure(0, weight=1)
            root.rowconfigure(4, weight=1)

            # --- 1. Video đầu vào
            vf = ttk.LabelFrame(root, text="1. Video đầu vào", padding=6)
            vf.grid(row=0, column=0, sticky="nsew", **pad)
            vf.columnconfigure(0, weight=1)
            vf.rowconfigure(1, weight=1)
            bar = ttk.Frame(vf)
            bar.grid(row=0, column=0, sticky="ew")
            self.btn_add_files = ttk.Button(bar, text="Chọn video...", command=self._add_files)
            self.btn_add_files.pack(side="left")
            self.btn_add_folder = ttk.Button(bar, text="Chọn thư mục video...", command=self._add_folder)
            self.btn_add_folder.pack(side="left", padx=4)
            ttk.Checkbutton(bar, text="Gồm thư mục con", variable=self.recursive_var).pack(side="left", padx=4)
            self.btn_remove = ttk.Button(bar, text="Xóa mục chọn", command=self._remove_selected)
            self.btn_remove.pack(side="left", padx=4)
            self.btn_clear = ttk.Button(bar, text="Xóa danh sách", command=self._clear_videos)
            self.btn_clear.pack(side="left")
            self.total_label = ttk.Label(bar, text="")
            self.total_label.pack(side="right")

            cols = ("name", "res", "fps", "dur", "frames", "est", "status")
            heads = ("Tên video", "Độ phân giải", "FPS", "Thời lượng", "Tổng frame", "Ước tính ảnh", "Trạng thái")
            widths = (260, 100, 70, 90, 90, 95, 330)
            tf = ttk.Frame(vf)
            tf.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
            tf.columnconfigure(0, weight=1)
            tf.rowconfigure(0, weight=1)
            self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=7)
            for c, h, w in zip(cols, heads, widths):
                self.tree.heading(c, text=h)
                self.tree.column(c, width=w, anchor="w" if c in ("name", "status") else "center",
                                 stretch=c in ("name", "status"))
            sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscrollcommand=sb.set)
            self.tree.grid(row=0, column=0, sticky="nsew")
            sb.grid(row=0, column=1, sticky="ns")
            self.tree.tag_configure("error", foreground="#b00020")
            self.tree.tag_configure("done", foreground="#1b5e20")
            self.tree.tag_configure("running", foreground="#0d47a1")

            # --- 2. Đầu ra & 3. Trích xuất
            of = ttk.LabelFrame(root, text="2. Đầu ra & khoảng trích xuất", padding=6)
            of.grid(row=1, column=0, sticky="ew", **pad)
            of.columnconfigure(1, weight=1)
            ttk.Label(of, text="Thư mục dataset:").grid(row=0, column=0, sticky="w")
            self.out_entry = ttk.Entry(of, textvariable=self.output_var)
            self.out_entry.grid(row=0, column=1, sticky="ew", padx=4)
            self.btn_out = ttk.Button(of, text="Chọn thư mục lưu ảnh...", command=self._choose_output)
            self.btn_out.grid(row=0, column=2)
            ttk.Button(of, text="Mở thư mục", command=self._open_output).grid(row=0, column=3, padx=4)
            ttk.Label(of, text="(ảnh giữ lại -> images\\, ảnh bị loại -> rejected\\<lý do>\\)",
                      foreground="#555").grid(row=1, column=1, sticky="w", padx=4)

            row2 = ttk.Frame(of)
            row2.grid(row=2, column=0, columnspan=4, sticky="w", pady=(6, 0))
            ttk.Label(row2, text="Khoảng thời gian:").pack(side="left")
            self.interval_box = ttk.Combobox(row2, textvariable=self.interval_var, width=7,
                                             values=("1", "2", "3", "5", "10"))
            self.interval_box.pack(side="left", padx=4)
            ttk.Label(row2, text="giây/frame (chọn hoặc gõ số tùy chỉnh, vd 0.5, 1.5, 4)").pack(side="left")
            ttk.Label(row2, text="     Định dạng:").pack(side="left")
            self.fmt_box = ttk.Combobox(row2, textvariable=self.format_var, width=5,
                                        values=("jpg", "png"), state="readonly")
            self.fmt_box.pack(side="left", padx=4)
            ttk.Label(row2, text="Chất lượng JPG:").pack(side="left", padx=(8, 0))
            self.quality_spin = ttk.Spinbox(row2, from_=70, to=100, textvariable=self.quality_var, width=5)
            self.quality_spin.pack(side="left", padx=4)
            ttk.Label(row2, text="(PNG = không mất dữ liệu)", foreground="#555").pack(side="left")

            row3 = ttk.Frame(of)
            row3.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))
            ttk.Label(row3, text="Tiền tố tên ảnh:").pack(side="left")
            self.prefix_entry = ttk.Entry(row3, textvariable=self.prefix_var, width=20)
            self.prefix_entry.pack(side="left", padx=4)
            ttk.Label(row3, text="-> vd images_000001.jpg (để trống = dùng tên video, vd video01_000001.jpg)",
                      foreground="#555").pack(side="left")

            # --- 3. Bộ lọc
            ff = ttk.LabelFrame(root, text="3. Bộ lọc (ảnh bị loại được chuyển vào rejected\\, không xóa)", padding=6)
            ff.grid(row=2, column=0, sticky="ew", **pad)
            ttk.Checkbutton(ff, text="Loại frame lỗi / một màu / không đọc được",
                            variable=self.f_corrupt).grid(row=0, column=0, sticky="w", columnspan=4)
            ttk.Checkbutton(ff, text="Loại ảnh quá mờ (Laplacian Variance)",
                            variable=self.f_blur).grid(row=1, column=0, sticky="w")
            ttk.Label(ff, text="Ngưỡng: loại nếu <").grid(row=1, column=1, sticky="e", padx=(16, 2))
            ttk.Entry(ff, textvariable=self.blur_thr, width=8).grid(row=1, column=2, sticky="w")
            ttk.Label(ff, text="(mặc định 30; tăng = lọc mạnh hơn. Xem cột blur_score trong logs\\report_*.csv để chỉnh)",
                      foreground="#555").grid(row=1, column=3, sticky="w", padx=6)
            ttk.Checkbutton(ff, text="Loại frame gần trùng lặp (pHash)",
                            variable=self.f_dup).grid(row=2, column=0, sticky="w")
            ttk.Label(ff, text="Hamming <=").grid(row=2, column=1, sticky="e", padx=(16, 2))
            ttk.Entry(ff, textvariable=self.dup_thr, width=8).grid(row=2, column=2, sticky="w")
            kf = ttk.Frame(ff)
            kf.grid(row=2, column=3, sticky="w", padx=6)
            ttk.Label(kf, text="(mặc định 4/64)   Dù trùng vẫn giữ 1 ảnh sau mỗi").pack(side="left")
            ttk.Entry(kf, textvariable=self.force_keep, width=5).pack(side="left", padx=3)
            ttk.Label(kf, text="giây (0 = tắt) - tránh mất tình huống khi xe dừng đèn đỏ").pack(side="left")

            # --- Điều khiển & tiến trình
            cf = ttk.LabelFrame(root, text="4. Điều khiển & tiến trình", padding=6)
            cf.grid(row=3, column=0, sticky="ew", **pad)
            cf.columnconfigure(1, weight=1)
            btns = ttk.Frame(cf)
            btns.grid(row=0, column=0, columnspan=2, sticky="w")
            self.btn_start = ttk.Button(btns, text="▶ Start", command=self._start, width=12)
            self.btn_start.pack(side="left")
            self.btn_skip = ttk.Button(btns, text="⏭ Bỏ qua video này", command=self._skip,
                                       state="disabled", width=20)
            self.btn_skip.pack(side="left", padx=6)
            self.btn_stop = ttk.Button(btns, text="■ Stop", command=self._stop, state="disabled", width=12)
            self.btn_stop.pack(side="left")

            ttk.Label(cf, text="Video hiện tại:").grid(row=1, column=0, sticky="w", pady=(6, 0))
            ttk.Label(cf, textvariable=self.current_var).grid(row=1, column=1, sticky="w", pady=(6, 0))
            ttk.Label(cf, text="Tiến trình video:").grid(row=2, column=0, sticky="w")
            self.pb_video = ttk.Progressbar(cf, maximum=100)
            self.pb_video.grid(row=2, column=1, sticky="ew", pady=2)
            ttk.Label(cf, text="Tổng tiến trình:").grid(row=3, column=0, sticky="w")
            self.pb_total = ttk.Progressbar(cf, maximum=100)
            self.pb_total.grid(row=3, column=1, sticky="ew", pady=2)

            sf = ttk.Frame(cf)
            sf.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
            for label, key in (("Frame đã xử lý:", "frames_processed"), ("Ảnh đã lưu:", "saved"),
                               ("Ảnh bị loại:", "rejected"), ("Lỗi đọc:", "read_errors")):
                ttk.Label(sf, text=label).pack(side="left")
                ttk.Label(sf, textvariable=self.stat_vars[key], width=8,
                          font=("Segoe UI", 10, "bold")).pack(side="left", padx=(2, 14))
            ttk.Label(sf, text="Chi tiết loại:").pack(side="left")
            ttk.Label(sf, textvariable=self.stat_vars["detail"]).pack(side="left", padx=4)

            # --- Log & xem trước
            lf = ttk.LabelFrame(root, text="Nhật ký & xem trước", padding=6)
            lf.grid(row=4, column=0, sticky="nsew", **pad)
            lf.columnconfigure(0, weight=1)
            lf.rowconfigure(0, weight=1)
            self.log_text = ScrolledText(lf, height=8, wrap="word", state="disabled", font=("Consolas", 9))
            self.log_text.grid(row=0, column=0, sticky="nsew")
            self.log_text.tag_configure("WARNING", foreground="#a15c00")
            self.log_text.tag_configure("ERROR", foreground="#b00020")
            pf = ttk.Frame(lf, width=370)
            pf.grid(row=0, column=1, sticky="ns", padx=(8, 0))
            self.preview_label = ttk.Label(pf, text="(xem trước ảnh vừa lưu)" if has_pil
                                           else "(cài Pillow để xem trước ảnh)", anchor="center")
            self.preview_label.pack(fill="both", expand=True)
            self.preview_name = ttk.Label(pf, text="", foreground="#555")
            self.preview_name.pack()

            self.status_label = ttk.Label(root, textvariable=self.status_var, anchor="w", relief="sunken")
            self.status_label.grid(row=5, column=0, sticky="ew", **pad)

        # ------------------------------------------------------ chọn video
        def _add_files(self):
            files = filedialog.askopenfilenames(
                title="Chọn video dashcam",
                initialdir=str(DEFAULT_VIDEOS_DIR),
                filetypes=[("Video", " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)), ("Tất cả", "*.*")],
            )
            if files:
                self._add_paths([Path(f) for f in files])

        def _add_folder(self):
            folder = filedialog.askdirectory(title="Chọn thư mục chứa video", initialdir=str(DEFAULT_VIDEOS_DIR))
            if not folder:
                return
            vids = find_videos(Path(folder), self.recursive_var.get())
            if not vids:
                messagebox.showwarning(APP_NAME, f"Không tìm thấy video nào trong:\n{folder}\n\n"
                                                 f"Định dạng hỗ trợ: {', '.join(VIDEO_EXTENSIONS)}")
                return
            self._add_paths(vids)

        def _add_paths(self, paths: List[Path]):
            new = [p.resolve() for p in paths if str(p.resolve()) not in self.videos]
            if not new:
                return
            for p in new:
                key = str(p)
                self.videos[key] = VideoInfo(path=p, error="")
                self.tree.insert("", "end", iid=key, values=(p.name, "...", "...", "...", "...", "...",
                                                              "Đang đọc thông tin..."))
            self.status_var.set(f"Đang đọc thông tin {len(new)} video...")
            threading.Thread(target=self._probe_worker, args=(new,), daemon=True).start()

        def _probe_worker(self, paths: List[Path]):
            for p in paths:
                self.q.put(("probe", probe_video(p)))
            self.q.put(("probe_done", len(paths)))

        def _update_row(self, info: VideoInfo):
            key = str(info.path)
            if not self.tree.exists(key):
                return
            interval = self._safe_interval()
            if info.ok:
                fps = f"{info.fps:.2f}" + ("" if info.fps_reliable else "?")
                est = info.estimated_images(interval) if interval else "?"
                vals = (info.path.name, info.resolution, fps, format_duration(info.duration_sec),
                        info.frame_count or "?", est, "Sẵn sàng")
                self.tree.item(key, values=vals, tags=())
            else:
                self.tree.item(key, values=(info.path.name, "-", "-", "-", "-", "-", info.error),
                               tags=("error",))

        def _remove_selected(self):
            for iid in self.tree.selection():
                self.tree.delete(iid)
                self.videos.pop(iid, None)
            self._refresh_estimates()

        def _clear_videos(self):
            self.tree.delete(*self.tree.get_children())
            self.videos.clear()
            self._refresh_estimates()

        def _safe_interval(self) -> Optional[float]:
            try:
                v = float(self.interval_var.get().replace(",", "."))
                return v if v > 0 else None
            except ValueError:
                return None

        def _refresh_estimates(self):
            interval = self._safe_interval()
            total_imgs = 0
            total_dur = 0.0
            for key, info in self.videos.items():
                if info.ok and info.width:
                    total_dur += info.duration_sec
                    if interval:
                        total_imgs += info.estimated_images(interval)
                    if self.tree.exists(key):
                        self.tree.set(key, "est", info.estimated_images(interval) if interval else "?")
            n = len(self.videos)
            self.total_label.config(
                text=f"{n} video | tổng {format_duration(total_dur)} | ước tính ~{total_imgs} ảnh" if n else "")

        # ------------------------------------------------------ đầu ra
        def _choose_output(self):
            folder = filedialog.askdirectory(title="Chọn thư mục lưu dataset", initialdir=self.output_var.get())
            if folder:
                self.output_var.set(str(Path(folder)))

        def _open_output(self):
            p = Path(self.output_var.get()) / IMAGES_SUBDIR
            p = p if p.exists() else Path(self.output_var.get())
            try:
                p.mkdir(parents=True, exist_ok=True)
                os.startfile(str(p))  # type: ignore[attr-defined]
            except Exception as exc:
                messagebox.showerror(APP_NAME, f"Không mở được thư mục:\n{exc}")

        # ------------------------------------------------------ chạy
        def _read_config(self) -> ExtractionConfig:
            def num(var: tk.StringVar, label: str, cast=float):
                try:
                    return cast(var.get().strip().replace(",", "."))
                except ValueError:
                    raise ValueError(f"Giá trị '{label}' không hợp lệ: {var.get()!r}")

            out = self.output_var.get().strip()
            if not out:
                raise ValueError("Hãy chọn thư mục lưu ảnh.")
            cfg = ExtractionConfig(
                output_dir=Path(out),
                name_prefix=self.prefix_var.get(),
                interval_sec=num(self.interval_var, "Khoảng thời gian"),
                image_format=self.format_var.get(),
                jpg_quality=int(num(self.quality_var, "Chất lượng JPG")),
                filter_corrupt=self.f_corrupt.get(),
                filter_blur=self.f_blur.get(),
                blur_threshold=num(self.blur_thr, "Ngưỡng mờ"),
                filter_duplicate=self.f_dup.get(),
                phash_threshold=int(num(self.dup_thr, "Ngưỡng pHash")),
                force_keep_sec=num(self.force_keep, "Luôn giữ sau N giây"),
            )
            cfg.validate()
            return cfg

        def _start(self):
            if self.worker and self.worker.is_alive():
                return
            try:
                cfg = self._read_config()
            except ValueError as exc:
                messagebox.showerror(APP_NAME, str(exc))
                return
            videos = [Path(k) for k in self.tree.get_children()
                      if self.videos.get(k) and self.videos[k].ok]
            if not videos:
                messagebox.showwarning(APP_NAME, "Chưa có video hợp lệ nào. Hãy chọn video hoặc thư mục video.")
                return
            try:
                cfg.output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                messagebox.showerror(APP_NAME, f"Không tạo được thư mục đầu ra:\n{exc}")
                return

            for k in self.tree.get_children():
                if self.videos.get(k) and self.videos[k].ok:
                    self.tree.set(k, "status", "Chờ xử lý")
                    self.tree.item(k, tags=())
            for v in self.stat_vars.values():
                v.set("0")
            self.stat_vars["detail"].set("mờ 0 | trùng 0 | lỗi 0")
            self.pb_video["value"] = 0
            self.pb_total["value"] = 0

            self.extractor = FrameExtractor(videos, cfg, self.q.put, self.logger, want_preview=has_pil)
            self.worker = threading.Thread(target=self._worker_main, daemon=True)
            self._set_running(True)
            self.status_var.set("Đang trích xuất...")
            self.worker.start()

        def _worker_main(self):
            try:
                stats = self.extractor.run()
                self.q.put(("done", stats, self.extractor.stop_event.is_set(), str(self.extractor.report_path)))
            except Exception as exc:
                self.logger.exception("Lỗi nghiêm trọng: %s", exc)
                self.q.put(("fatal", str(exc)))

        def _skip(self):
            if self.extractor:
                self.extractor.request_skip()
                self.status_var.set("Đang bỏ qua video hiện tại, chuyển sang video tiếp theo...")

        def _stop(self):
            if self.extractor:
                self.extractor.request_stop()
                self.btn_stop.config(state="disabled")
                self.btn_skip.config(state="disabled")
                self.status_var.set("Đang dừng... (hoàn tất frame hiện tại)")

        def _set_running(self, running: bool):
            normal = "disabled" if running else "normal"
            for w in (self.btn_start, self.btn_add_files, self.btn_add_folder, self.btn_remove,
                      self.btn_clear, self.btn_out, self.out_entry, self.interval_box, self.quality_spin,
                      self.prefix_entry):
                w.config(state=normal)
            self.fmt_box.config(state="disabled" if running else "readonly")
            self.btn_stop.config(state="normal" if running else "disabled")
            self.btn_skip.config(state="normal" if running else "disabled")

        # ------------------------------------------------------ hàng đợi
        def _poll_queue(self):
            last_progress = None
            try:
                for _ in range(500):
                    msg = self.q.get_nowait()
                    if msg[0] == "progress":
                        last_progress = msg   # gộp, chỉ vẽ lần cuối
                    else:
                        self._handle(msg)
            except queue.Empty:
                pass
            if last_progress:
                self._handle(last_progress)
            self.after(self.POLL_MS, self._poll_queue)

        def _handle(self, msg: tuple):
            kind = msg[0]
            if kind == "log":
                _, level, text = msg
                tag = "ERROR" if level >= logging.ERROR else "WARNING" if level >= logging.WARNING else ""
                self.log_text.config(state="normal")
                self.log_text.insert("end", text + "\n", tag)
                lines = int(self.log_text.index("end-1c").split(".")[0])
                if lines > 3000:
                    self.log_text.delete("1.0", f"{lines - 3000}.0")
                self.log_text.see("end")
                self.log_text.config(state="disabled")
            elif kind == "probe":
                info: VideoInfo = msg[1]
                self.videos[str(info.path)] = info
                self._update_row(info)
                if info.ok:
                    self.logger.info("Thêm video %s | %s | %.2f FPS | %s | %d frame",
                                     info.path.name, info.resolution, info.fps,
                                     format_duration(info.duration_sec), info.frame_count)
                else:
                    self.logger.error("Video lỗi %s: %s", info.path.name, info.error)
            elif kind == "probe_done":
                self._refresh_estimates()
                self.status_var.set("Đã đọc thông tin video. Nhấn Start để bắt đầu.")
            elif kind == "video_start":
                _, idx, total, path = msg
                self.current_var.set(f"[{idx + 1}/{total}] {Path(path).name}")
                self.pb_video["value"] = 0
                if self.tree.exists(path):
                    self.tree.set(path, "status", "Đang xử lý...")
                    self.tree.item(path, tags=("running",))
                    self.tree.see(path)
            elif kind == "video_end":
                _, idx, path, status = msg
                if self.tree.exists(path):
                    self.tree.set(path, "status", status)
                    self.tree.item(path, tags=("error",) if status.startswith("Lỗi") else ("done",))
            elif kind == "progress":
                _, vpct, opct, st = msg
                if vpct is not None:
                    self.pb_video["value"] = vpct
                if opct is not None:
                    self.pb_total["value"] = opct
                self.stat_vars["frames_processed"].set(str(st["frames_processed"]))
                self.stat_vars["saved"].set(str(st["saved"]))
                self.stat_vars["rejected"].set(str(st["rejected"]))
                self.stat_vars["read_errors"].set(str(st["read_errors"]))
                self.stat_vars["detail"].set(f"mờ {st['rejected_blur']} | trùng {st['rejected_duplicate']} "
                                             f"| lỗi {st['rejected_corrupt']}")
            elif kind == "preview":
                _, thumb, name = msg
                try:
                    self._preview_img = ImageTk.PhotoImage(Image.fromarray(thumb))
                    self.preview_label.config(image=self._preview_img, text="")
                    self.preview_name.config(text=name)
                except Exception:
                    pass
            elif kind == "done":
                _, st, stopped, report = msg
                self._set_running(False)
                self.current_var.set("-")
                summary = (f"{'ĐÃ DỪNG' if stopped else 'HOÀN THÀNH'}\n\n"
                           f"Frame đã xử lý: {st.frames_processed}\n"
                           f"Ảnh đã lưu (images): {st.saved}\n"
                           f"Ảnh bị loại (rejected): {st.rejected}  "
                           f"[mờ {st.rejected_blur}, trùng {st.rejected_duplicate}, lỗi {st.rejected_corrupt}]\n"
                           f"Frame không đọc được: {st.read_errors}\n"
                           f"Video: xong {st.videos_done}, bỏ qua/dừng {st.videos_skipped}, lỗi {st.videos_failed}\n\n"
                           f"Ảnh: {Path(self.output_var.get()) / IMAGES_SUBDIR}\n"
                           f"Log: {self.log_path}\nBáo cáo CSV: {report}")
                self.status_var.set(summary.splitlines()[0] + f" - lưu {st.saved} ảnh, loại {st.rejected}.")
                if st.videos_failed:
                    messagebox.showwarning(APP_NAME, summary + "\n\nMột số video bị lỗi - xem nhật ký để biết chi tiết.")
                else:
                    messagebox.showinfo(APP_NAME, summary)
            elif kind == "fatal":
                self._set_running(False)
                self.status_var.set(f"LỖI: {msg[1]}")
                messagebox.showerror(APP_NAME, f"Đã xảy ra lỗi:\n{msg[1]}\n\nXem log: {self.log_path}")

        def _on_close(self):
            if self.worker and self.worker.is_alive():
                if not messagebox.askyesno(APP_NAME, "Đang trích xuất. Dừng và thoát?"):
                    return
                self.extractor.request_stop()
                self.worker.join(timeout=5)
            self.destroy()

    app = App()
    app.mainloop()


# --------------------------------------------------------------------------- #
# Chế độ dòng lệnh (không cần GUI)
# --------------------------------------------------------------------------- #
def run_cli(args: argparse.Namespace) -> int:
    logger, log_path = setup_logging()
    videos: List[Path] = []
    for item in args.input:
        p = Path(item)
        if p.is_dir():
            videos.extend(find_videos(p, args.recursive))
        elif p.is_file():
            videos.append(p)
        else:
            logger.error("Không tìm thấy: %s", p)
    if not videos:
        logger.error("Không có video nào để xử lý.")
        return 2

    cfg = ExtractionConfig(
        output_dir=Path(args.output), name_prefix=args.prefix, interval_sec=args.interval, image_format=args.format,
        jpg_quality=args.quality, filter_corrupt=not args.no_corrupt_filter,
        filter_blur=not args.no_blur_filter, blur_threshold=args.blur_threshold,
        filter_duplicate=not args.no_duplicate_filter, phash_threshold=args.phash_threshold,
        force_keep_sec=args.force_keep,
    )
    try:
        cfg.validate()
    except ValueError as exc:
        logger.error(str(exc))
        return 2

    last_print = [0.0]

    def emit(msg: tuple):
        # Log đã in ra console; chỉ in thêm tiến trình tổng mỗi ~3 giây.
        if msg[0] == "progress" and msg[2] is not None and time.monotonic() - last_print[0] > 3:
            last_print[0] = time.monotonic()
            st = msg[3]
            print(f"  ... tổng {msg[2]:5.1f}% | xử lý {st['frames_processed']} | lưu {st['saved']} | "
                  f"loại {st['rejected']}", flush=True)

    extractor = FrameExtractor(videos, cfg, emit, logger)
    result: Dict[str, object] = {}
    t = threading.Thread(target=lambda: result.setdefault("stats", extractor.run()), daemon=True)
    t.start()
    try:
        while t.is_alive():
            t.join(0.2)
    except KeyboardInterrupt:
        print("\nĐang dừng (Ctrl+C)...")
        extractor.request_stop()
        t.join()
    print(f"\nLog: {log_path}\nBáo cáo: {extractor.report_path}")
    return 0 if "stats" in result else 1


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=APP_NAME)
    p.add_argument("--cli", action="store_true", help="chạy không có giao diện")
    p.add_argument("-i", "--input", nargs="+", default=[str(DEFAULT_VIDEOS_DIR)],
                   help="file video hoặc thư mục video (nhiều giá trị được)")
    p.add_argument("-o", "--output", default=str(DEFAULT_DATASET_DIR), help="thư mục dataset đầu ra")
    p.add_argument("--prefix", default="images",
                   help='tiền tố tên ảnh (mặc định "images" -> images_000001.jpg; "" = dùng tên video)')
    p.add_argument("--interval", type=float, default=2.0, help="giây/frame (mặc định 2)")
    p.add_argument("--format", choices=("jpg", "png"), default="jpg")
    p.add_argument("--quality", type=int, default=95, help="chất lượng JPG 1-100")
    p.add_argument("--recursive", action="store_true", help="quét cả thư mục con")
    p.add_argument("--no-corrupt-filter", action="store_true")
    p.add_argument("--no-blur-filter", action="store_true")
    p.add_argument("--blur-threshold", type=float, default=30.0)
    p.add_argument("--no-duplicate-filter", action="store_true")
    p.add_argument("--phash-threshold", type=int, default=4)
    p.add_argument("--force-keep", type=float, default=10.0,
                   help="dù trùng vẫn giữ 1 ảnh sau mỗi N giây (0 = tắt)")
    return p.parse_args(argv)


def _fix_console_encoding() -> None:
    """Console Windows mặc định cp1252/cp437 không in được tiếng Việt -> chuyển sang UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main() -> None:
    _fix_console_encoding()
    args = parse_args()
    if args.cli:
        sys.exit(run_cli(args))
    run_gui()


if __name__ == "__main__":
    main()
