# 漢字 OCR

고전 한문(漢文) 문서 이미지에서 한자를 자동으로 인식하는 OCR 프로그램입니다.
중국·일본·한국의 역사 문헌, 고서, 목판본 등의 세로쓰기 텍스트를 지원합니다.

## 기능

- 세로쓰기 텍스트 자동 인식 (우→좌, 위→아래 읽기 순서)
- 인식 결과를 TXT / HTML / JSON 형식으로 저장
- 불확실한 글자는 노란색으로 표시
- 판독 불가 글자는 ○로 표시
- 총 글자수 자동 집계
- 지원 이미지: JPG, PNG, BMP, TIFF, PDF

## 사용 방법

### 준비물
- Windows 10/11 (64bit)
- Python 3.10 이상 (https://www.python.org/downloads/)
  ※ 설치 시 "Add Python to PATH" 반드시 체크

### 실행 파일 만들기
1. 이 저장소를 zip으로 다운로드하여 압축 해제
2. BUILD_WINDOWS.bat 더블클릭
3. 자동으로 진행됩니다:
   - 필요한 패키지 설치
   - OCR 모델 다운로드 (~77MB, 최초 1회)
   - EXE 빌드
4. 완료되면 dist\HanjaOCR 폴더가 열립니다
5. HanjaOCR.exe 실행

빌드 후에는 dist\HanjaOCR 폴더만 있으면 됩니다.
Python이나 인터넷 연결 없이 독립 실행됩니다.

### 개발 환경에서 직접 실행
pip install -r requirements.txt
python -m app.model_downloader
python run_desktop.py

## OCR 엔진

일본 국립국회도서관(NDL)의 고전적 OCR 모델을 사용합니다.
- RTMDet-S: 텍스트 영역 검출
- PARSeq-Tiny: 문자 인식 (7,400자+ 어휘)
- 모델 출처: https://github.com/ndl-lab/ndlkotenocr-lite
