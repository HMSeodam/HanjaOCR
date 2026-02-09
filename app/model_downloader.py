"""
Download NDL Koten OCR ONNX models for offline classical text recognition.

Models from: https://github.com/ndl-lab/ndlkotenocr-lite
License: CC BY 4.0 (National Diet Library of Japan)

Downloads:
  - RTMDet-S layout detection model (39MB)
  - PARSeq-Tiny text recognition model (37MB)
  - NDLmoji character vocabulary (7,400+ characters)
"""

import os
import sys
import hashlib
import urllib.request
import time

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "config")

MODELS = {
    "rtmdet-s-1280x1280.onnx": {
        "url": "https://github.com/ndl-lab/ndlkotenocr-lite/raw/master/src/model/rtmdet-s-1280x1280.onnx",
        "path": os.path.join(MODEL_DIR, "rtmdet-s-1280x1280.onnx"),
        "size_mb": 39,
    },
    "parseq-ndl-32x384-tiny-10.onnx": {
        "url": "https://github.com/ndl-lab/ndlkotenocr-lite/raw/master/src/model/parseq-ndl-32x384-tiny-10.onnx",
        "path": os.path.join(MODEL_DIR, "parseq-ndl-32x384-tiny-10.onnx"),
        "size_mb": 37,
    },
    "NDLmoji.yaml": {
        "url": "https://github.com/ndl-lab/ndlkotenocr-lite/raw/master/src/config/NDLmoji.yaml",
        "path": os.path.join(CONFIG_DIR, "NDLmoji.yaml"),
        "size_mb": 1,
    },
}


def get_model_path(name: str) -> str:
    """Get path for a model file."""
    if name in MODELS:
        return MODELS[name]["path"]
    return os.path.join(MODEL_DIR, name)


def models_exist() -> bool:
    """Check if all required models are downloaded."""
    return all(os.path.exists(m["path"]) for m in MODELS.values())


def download_file(url: str, dest: str, desc: str = "", retries: int = 3):
    """Download a file with progress display and retry logic."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    for attempt in range(retries):
        try:
            print(f"  다운로드 중: {desc or os.path.basename(dest)}...")
            req = urllib.request.Request(url)
            req.add_header("User-Agent", "HanjaOCR/1.0")

            with urllib.request.urlopen(req, timeout=60) as response:
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                chunk_size = 1024 * 256  # 256KB

                with open(dest + ".tmp", "wb") as f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                        if total > 0:
                            pct = downloaded * 100 // total
                            mb = downloaded / (1024 * 1024)
                            total_mb = total / (1024 * 1024)
                            print(f"\r    {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", flush=True)

                print()  # newline

            # Rename temp file to final name
            if os.path.exists(dest):
                os.remove(dest)
            os.rename(dest + ".tmp", dest)
            return True

        except Exception as e:
            if os.path.exists(dest + ".tmp"):
                os.remove(dest + ".tmp")

            if attempt < retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    실패 ({e}), {wait}초 후 재시도...")
                time.sleep(wait)
            else:
                print(f"    다운로드 실패: {e}")
                return False

    return False


def download_all_models(force: bool = False) -> bool:
    """
    Download all required NDL ONNX models.

    Args:
        force: Re-download even if files exist

    Returns:
        True if all models are available
    """
    print("=" * 50)
    print("  NDL 고전적 OCR 모델 다운로드")
    print("  (National Diet Library of Japan)")
    print("=" * 50)
    print()

    all_ok = True
    for name, info in MODELS.items():
        if os.path.exists(info["path"]) and not force:
            print(f"  [OK] {name} (이미 존재)")
            continue

        desc = f"{name} ({info['size_mb']}MB)"
        if not download_file(info["url"], info["path"], desc):
            all_ok = False
            print(f"  [FAIL] {name}")
        else:
            print(f"  [OK] {name}")

    print()
    if all_ok:
        print("모든 모델 준비 완료!")
    else:
        print("일부 모델 다운로드 실패. 인터넷 연결을 확인하세요.")

    return all_ok


if __name__ == "__main__":
    force = "--force" in sys.argv
    success = download_all_models(force=force)
    sys.exit(0 if success else 1)
