"""
NDL 고전적 OCR 엔진.

RTMDet-S (텍스트 라인 검출) + PARSeq-Tiny (문자 인식) ONNX 파이프라인.
오프라인 동작, GPU 불필요.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import onnxruntime as ort

from .rtmdet import RTMDetDetector
from .parseq import PARSeqRecognizer
from .reading_order import (
    TextBox, remove_duplicate_boxes, determine_orientation,
    xy_cut_order, smooth_reading_order,
)


# ── Data classes ──────────────────────────────────────────────

@dataclass
class CharResult:
    char: str
    confidence: float
    status: str  # 'normal', 'uncertain', 'unreadable'
    original_char: str = ""

    def to_dict(self):
        return {
            "char": self.char,
            "confidence": round(self.confidence, 1),
            "status": self.status,
            "original_char": self.original_char,
        }


@dataclass
class ColumnResult:
    column_index: int
    characters: list[CharResult] = field(default_factory=list)

    @property
    def text(self):
        return "".join(c.char for c in self.characters)

    def to_dict(self):
        return {
            "column_index": self.column_index,
            "text": self.text,
            "characters": [c.to_dict() for c in self.characters],
        }


@dataclass
class PageResult:
    page_number: int
    columns: list[ColumnResult] = field(default_factory=list)

    @property
    def total_chars(self):
        return sum(len(col.characters) for col in self.columns)

    @property
    def text(self):
        return "\n".join(col.text for col in self.columns)

    def to_dict(self):
        return {
            "page_number": self.page_number,
            "total_chars": self.total_chars,
            "columns": [c.to_dict() for c in self.columns],
        }


@dataclass
class OCRResult:
    filename: str
    pages: list[PageResult] = field(default_factory=list)

    @property
    def total_chars(self):
        return sum(p.total_chars for p in self.pages)

    @property
    def total_pages(self):
        return len(self.pages)

    def to_dict(self):
        return {
            "filename": self.filename,
            "total_chars": self.total_chars,
            "total_pages": self.total_pages,
            "pages": [p.to_dict() for p in self.pages],
        }


# ── CJK 문자 분류 ─────────────────────────────────────────────

CJK_RANGES = [
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF), (0x3000, 0x303F), (0xFF00, 0xFFEF),
    (0x3040, 0x309F), (0x30A0, 0x30FF), (0xAC00, 0xD7AF),
]
CJK_PUNCTUATION = '。、，；：！？「」『』（）【】〔〕《》〈〉・…—～'

CONF_HIGH = 60
CONF_LOW = 20


def _is_meaningful(c):
    code = ord(c)
    return any(s <= code <= e for s, e in CJK_RANGES) or c in CJK_PUNCTUATION


def _classify_char(char, conf):
    if not _is_meaningful(char):
        if conf >= CONF_HIGH:
            return CharResult(char=char, confidence=conf, status='normal', original_char=char)
        return CharResult(char='○', confidence=conf, status='unreadable', original_char=char)
    if conf >= CONF_HIGH:
        return CharResult(char=char, confidence=conf, status='normal', original_char=char)
    if conf >= CONF_LOW:
        return CharResult(char=char, confidence=conf, status='uncertain', original_char=char)
    return CharResult(char='○', confidence=conf, status='unreadable', original_char=char)


# ── OCR 엔진 ──────────────────────────────────────────────────

class HanjaOCR:
    """NDL ONNX 기반 고전적 한자 OCR 엔진."""

    SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.pdf'}

    def __init__(self):
        self._detector = None
        self._recognizer = None

    def _get_detector(self):
        if self._detector is None:
            self._detector = RTMDetDetector(score_threshold=0.3)
        return self._detector

    def _get_recognizer(self):
        if self._recognizer is None:
            self._recognizer = PARSeqRecognizer()
        return self._recognizer

    def process_file(self, file_path: str, progress_callback=None) -> OCRResult:
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"지원하지 않는 파일 형식: {ext}")

        images = self._load_images(file_path)
        result = OCRResult(filename=file_path.name)

        for i, img in enumerate(images):
            if progress_callback:
                progress_callback(i + 1, len(images), f"페이지 {i+1}/{len(images)} OCR 처리 중...")
            result.pages.append(self._process_page(img, i + 1))

        return result

    def _load_images(self, file_path: Path) -> list[np.ndarray]:
        ext = file_path.suffix.lower()
        if ext == '.pdf':
            try:
                from pdf2image import convert_from_path
                pil_images = convert_from_path(str(file_path), dpi=300)
                return [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img in pil_images]
            except ImportError:
                raise ImportError("PDF 지원: pip install pdf2image 및 poppler 설치 필요")
        img = cv2.imread(str(file_path))
        if img is None:
            pil_img = Image.open(str(file_path))
            img = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
        return [img]

    def _process_page(self, image: np.ndarray, page_num: int) -> PageResult:
        page = PageResult(page_number=page_num)

        # BGR → RGB
        if image.ndim == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb = image

        # 1. RTMDet: 텍스트 라인 검출
        detector = self._get_detector()
        detections = detector.detect_text_lines(rgb)
        if not detections:
            detections = detector.detect(rgb)
        if not detections:
            return page

        # 2. TextBox 변환 + 중복 제거
        boxes = [
            TextBox(x1=d["bbox"][0], y1=d["bbox"][1],
                    x2=d["bbox"][2], y2=d["bbox"][3],
                    confidence=d["score"] * 100)
            for d in detections
        ]
        boxes = remove_duplicate_boxes(boxes)

        # 3. XY-Cut 읽기 순서 결정
        orientation = determine_orientation(boxes)
        boxes = xy_cut_order(boxes, orientation)
        boxes = smooth_reading_order(boxes)

        # 4. PARSeq: 각 행 문자 인식
        recognizer = self._get_recognizer()
        h, w = rgb.shape[:2]

        for i, tbox in enumerate(boxes):
            x1, y1 = max(0, tbox.x1), max(0, tbox.y1)
            x2, y2 = min(w, tbox.x2), min(h, tbox.y2)
            crop = rgb[y1:y2, x1:x2]

            if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
                continue

            # 세로 텍스트: 좌우 10% 여백 제거
            if tbox.is_vertical:
                cw = crop.shape[1]
                margin = cw // 10
                if margin > 0 and cw - 2 * margin > 5:
                    crop = crop[:, margin:cw - margin]

            text, conf = recognizer.recognize(crop)
            if not text.strip():
                continue

            col = ColumnResult(column_index=i)
            conf_pct = conf * 100
            for ch in text:
                if ch.strip():
                    col.characters.append(_classify_char(ch, conf_pct))
            if col.characters:
                page.columns.append(col)

        return page
