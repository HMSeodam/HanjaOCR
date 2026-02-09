"""
RTMDet-S layout detection for classical text images.

Loads the NDL-trained RTMDet-S ONNX model to detect text lines
in classical CJK document images.

Model: RTMDet-S (1280x1280 input), trained on NDL-DocL dataset
Classes: line_main, line_caption, line_ad, line_note, etc.
Output: Bounding boxes of text line regions with confidence scores

Reference: https://github.com/ndl-lab/ndlkotenocr-lite/blob/main/src/rtmdet.py
"""

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from .model_downloader import get_model_path


# RTMDet preprocessing constants (BGR order, matching MMDetection training)
MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)

# Detection classes from NDL layout model
CLASSES = [
    "text_block",      # 0
    "line_main",       # 1 - main text line
    "line_caption",    # 2
    "line_ad",         # 3
    "line_note",       # 4
    "block_fig",       # 5
    "block_ad",        # 6
    "block_pillar",    # 7
    "block_folio",     # 8
    "block_rubi",      # 9
    "line_handwritten",# 10
    "block_fig_caption",# 11
    "block_chart",     # 12
    "block_table",     # 13
    "line_header",     # 14
    "block_list",      # 15
]

# Classes we care about for text line extraction
TEXT_LINE_CLASSES = {1, 2, 3, 4, 10, 14}  # line_main, caption, ad, note, handwritten, header

INPUT_SIZE = 1024


class RTMDetDetector:
    """
    RTMDet-S text line detector using ONNX Runtime.

    Detects text line regions in classical document images.
    """

    def __init__(self, model_path: str = None, score_threshold: float = 0.3):
        """
        Args:
            model_path: Path to RTMDet ONNX model file
            score_threshold: Minimum confidence score for detections
        """
        if ort is None:
            raise ImportError("onnxruntime이 필요합니다: pip install onnxruntime")

        self.score_threshold = score_threshold
        model_path = model_path or get_model_path("rtmdet-s-1280x1280.onnx")

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def detect(self, image: np.ndarray) -> list[dict]:
        """
        Detect text lines in an image.

        Args:
            image: RGB numpy array (H, W, 3)

        Returns:
            List of detections: [{"bbox": [x1,y1,x2,y2], "score": float, "class": int, "class_name": str}]
        """
        orig_h, orig_w = image.shape[:2]
        input_tensor, scale, pad_h, pad_w = self._preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

        return self._postprocess(outputs, orig_w, orig_h, scale, pad_w, pad_h)

    def detect_text_lines(self, image: np.ndarray) -> list[dict]:
        """
        Detect only text line regions (filtering out blocks, figures, etc.)

        Args:
            image: RGB numpy array

        Returns:
            List of text line detections with bbox and score
        """
        all_detections = self.detect(image)
        return [d for d in all_detections if d["class"] in TEXT_LINE_CLASSES]

    def _preprocess(self, image: np.ndarray):
        """
        Preprocess image for RTMDet inference.

        1. Pad to square
        2. Resize to 1280x1280
        3. Convert RGB to BGR
        4. Normalize with mean/std
        5. Transpose to NCHW
        """
        h, w = image.shape[:2]

        # Pad to square
        max_dim = max(h, w)
        padded = np.full((max_dim, max_dim, 3), 114, dtype=np.uint8)
        padded[:h, :w] = image

        # Resize to input size
        pil_img = Image.fromarray(padded)
        pil_img = pil_img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        resized = np.array(pil_img, dtype=np.float32)

        scale = INPUT_SIZE / max_dim
        pad_h = 0
        pad_w = 0

        # RGB to BGR
        bgr = resized[:, :, ::-1].copy()

        # Normalize
        normalized = (bgr - MEAN) / STD

        # HWC to NCHW
        transposed = normalized.transpose(2, 0, 1)
        batch = np.expand_dims(transposed, axis=0).astype(np.float32)

        return batch, scale, pad_h, pad_w

    def _postprocess(self, outputs, orig_w, orig_h, scale, pad_w, pad_h):
        """
        Postprocess RTMDet outputs.

        Model outputs two tensors:
        - dets: [N, 5] -- x1, y1, x2, y2, score
        - labels: [N] -- class indices
        """
        # RTMDet ONNX outputs: dets shape [1, N, 5], labels shape [1, N]
        if len(outputs) == 2:
            dets = outputs[0]
            labels = outputs[1]
        else:
            return []

        # Remove batch dimension
        if dets.ndim == 3:
            dets = dets[0]
        if labels.ndim == 2:
            labels = labels[0]

        detections = []
        for i in range(len(dets)):
            score = float(dets[i, 4])
            if score < self.score_threshold:
                continue

            cls_id = int(labels[i])

            # Scale back to original image coordinates
            x1 = max(0, dets[i, 0] / scale)
            y1 = max(0, dets[i, 1] / scale)
            x2 = min(orig_w, dets[i, 2] / scale)
            y2 = min(orig_h, dets[i, 3] / scale)

            # Filter tiny boxes
            if (x2 - x1) < 5 or (y2 - y1) < 5:
                continue

            cls_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"class_{cls_id}"

            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "score": score,
                "class": cls_id,
                "class_name": cls_name,
            })

        return detections
