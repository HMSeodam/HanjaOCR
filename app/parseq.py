"""
PARSeq text recognition for classical CJK characters.

Loads the NDL-trained PARSeq-Tiny ONNX model to recognize characters
in cropped text line images. Handles vertical-to-horizontal rotation.

Model: PARSeq-Tiny (32x384 input), trained on NDL crowd-sourced transcriptions
Vocabulary: ~7,400 characters (NDLmoji - classical CJK + kana + symbols)

Reference: https://github.com/ndl-lab/ndlkotenocr-lite/blob/main/src/parseq.py
"""

import os
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import yaml
except ImportError:
    yaml = None

from .model_downloader import get_model_path


# PARSeq input dimensions
PARSEQ_HEIGHT = 32
PARSEQ_WIDTH = 384


def load_charset(config_path: str = None) -> list[str]:
    """
    Load the NDLmoji character set from YAML config.

    Falls back to inline parsing if PyYAML is not available.
    """
    if config_path is None:
        config_path = get_model_path("NDLmoji.yaml")

    if not os.path.exists(config_path):
        return []

    if yaml is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        # NDLmoji.yaml has format: model: { charset_train: "chars...", charset_test: "chars..." }
        charset_str = ""
        if isinstance(data, dict):
            model = data.get("model", data)
            if isinstance(model, dict):
                charset_str = model.get("charset_train", "")
                if not charset_str:
                    charset_str = model.get("charset_test", "")
            if not charset_str and "charset" in data:
                charset_str = data["charset"]
        if not charset_str:
            # Try to find any long string value
            charset_str = _find_charset_in_dict(data)
        return list(charset_str)

    # Fallback: simple line-based parsing without PyYAML
    return _parse_charset_simple(config_path)


def _find_charset_in_dict(d, min_len=100):
    """Recursively find a long string in a dict (likely the charset)."""
    if isinstance(d, str) and len(d) >= min_len:
        return d
    if isinstance(d, dict):
        for v in d.values():
            result = _find_charset_in_dict(v, min_len)
            if result:
                return result
    if isinstance(d, list):
        for v in d:
            result = _find_charset_in_dict(v, min_len)
            if result:
                return result
    return ""


def _parse_charset_simple(path: str) -> list[str]:
    """Parse charset from YAML without PyYAML (simple key: value parsing)."""
    charset_str = ""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "charset_train" in line or "charset_test" in line or "charset:" in line:
                # Extract the string value after the key
                parts = line.split(":", 1)
                if len(parts) == 2:
                    val = parts[1].strip().strip("'\"")
                    if len(val) > 100:
                        charset_str = val
                        break
    # Also try multiline: collect all characters from subsequent quoted lines
    if not charset_str:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        # Find the longest quoted string
        import re
        matches = re.findall(r"['\"](.{100,}?)['\"]", content, re.DOTALL)
        if matches:
            charset_str = max(matches, key=len)

    return list(charset_str)


class PARSeqRecognizer:
    """
    PARSeq-Tiny text recognizer using ONNX Runtime.

    Recognizes classical CJK characters in cropped text line images.
    Handles vertical text by rotating 90° CCW before recognition.
    """

    def __init__(self, model_path: str = None, charset_path: str = None):
        """
        Args:
            model_path: Path to PARSeq ONNX model file
            charset_path: Path to NDLmoji character vocabulary YAML
        """
        if ort is None:
            raise ImportError("onnxruntime이 필요합니다: pip install onnxruntime")

        model_path = model_path or get_model_path("parseq-ndl-32x384-tiny-10.onnx")
        charset_path = charset_path or get_model_path("NDLmoji.yaml")

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Load character vocabulary
        self.charlist = load_charset(charset_path)
        if not self.charlist:
            raise RuntimeError(
                f"문자 어휘 로딩 실패: {charset_path}\n"
                "NDLmoji.yaml 파일이 필요합니다. python -m app.model_downloader 를 실행하세요."
            )

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        """
        Recognize text in a cropped text line image.

        Automatically handles vertical text (height > width) by rotating 90° CCW.

        Args:
            image: RGB or grayscale numpy array of a cropped text line

        Returns:
            (recognized_text, confidence_score)
            confidence_score is 0.0 to 1.0
        """
        input_tensor = self._preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

        text, confidence = self._decode(outputs[0])
        return text, confidence

    def recognize_lines(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        """
        Recognize text in multiple cropped text line images.

        Args:
            images: List of RGB/grayscale numpy arrays

        Returns:
            List of (text, confidence) tuples
        """
        results = []
        for img in images:
            results.append(self.recognize(img))
        return results

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for PARSeq inference.

        1. Convert to PIL Image
        2. If vertical (height > width), rotate 90° CCW
        3. Resize to 384x32 (width x height)
        4. Normalize to [-1, 1]: (pixel/255 - 0.5) * 2.0
        5. Transpose to NCHW format
        """
        # Convert to PIL
        if image.ndim == 2:
            pil_img = Image.fromarray(image).convert("RGB")
        elif image.shape[2] == 4:
            pil_img = Image.fromarray(image[:, :, :3])
        else:
            pil_img = Image.fromarray(image)

        # NDL approach: rotate vertical text
        if pil_img.height > pil_img.width:
            pil_img = pil_img.transpose(Image.ROTATE_90)

        # Resize to model input size
        pil_img = pil_img.resize((PARSEQ_WIDTH, PARSEQ_HEIGHT), Image.BILINEAR)

        # Convert to float array and normalize to [-1, 1]
        arr = np.array(pil_img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = (arr / 255.0 - 0.5) * 2.0

        # HWC to NCHW
        arr = arr.transpose(2, 0, 1)
        batch = np.expand_dims(arr, axis=0).astype(np.float32)

        return batch

    def _decode(self, logits: np.ndarray) -> tuple[str, float]:
        """
        Greedy decode PARSeq output logits.

        Args:
            logits: Model output [1, seq_len, vocab_size]

        Returns:
            (decoded_text, average_confidence)
        """
        # logits shape: [1, seq_len, vocab_size]
        probs = self._softmax(logits[0])  # [seq_len, vocab_size]
        indices = np.argmax(probs, axis=1)  # [seq_len]
        max_probs = np.max(probs, axis=1)   # [seq_len]

        text = ""
        confidences = []

        for i, idx in enumerate(indices):
            # Index 0 = EOS/blank token
            if idx == 0:
                break
            # Map to character (index is 1-based relative to charlist)
            char_idx = idx - 1
            if 0 <= char_idx < len(self.charlist):
                text += self.charlist[char_idx]
                confidences.append(float(max_probs[i]))

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return text, avg_conf

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Compute softmax along last axis."""
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)
