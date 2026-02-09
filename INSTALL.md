# 漢字 OCR 설치 가이드

## Windows EXE 빌드 (가장 쉬운 방법)

1. Python 설치: https://www.python.org/downloads/ ("Add Python to PATH" 체크!)
2. 이 저장소를 zip 다운로드 후 압축 해제
3. **`BUILD_WINDOWS.bat` 더블클릭** → 자동으로 패키지 설치 + 모델 다운로드 + EXE 빌드
4. 완료되면 `dist\HanjaOCR\HanjaOCR.exe` 실행

빌드된 EXE는 인터넷 연결 없이 독립 실행됩니다.

## 개발 환경 실행

```bash
pip install -r requirements.txt
python -m app.model_downloader
python run_desktop.py
```

## 파일 구조

```
BUILD_WINDOWS.bat ← 더블클릭으로 EXE 빌드 (Windows)
app/
  models/          ← RTMDet + PARSeq ONNX 모델 (빌드 시 번들됨)
  config/          ← NDLmoji 문자 어휘 (7,400자+)
  ocr_engine.py    ← OCR 파이프라인 (검출 → 정렬 → 인식)
  rtmdet.py        ← RTMDet-S 텍스트 라인 검출
  parseq.py        ← PARSeq-Tiny 문자 인식
  reading_order.py ← XY-Cut 읽기 순서 결정
  exporter.py      ← HTML/TXT/JSON 내보내기
  desktop_app.py   ← tkinter GUI
```
