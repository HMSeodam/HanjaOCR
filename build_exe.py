#!/usr/bin/env python3
"""
漢字 OCR EXE 빌드 스크립트.

사용법:
    python build_exe.py

모델이 app/models/ 와 app/config/ 에 있어야 합니다.
없으면: python -m app.model_downloader
"""

import os
import sys
import subprocess


def build():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    entry_script = os.path.join(base_dir, 'run_desktop.py')
    app_dir = os.path.join(base_dir, 'app')
    models_dir = os.path.join(app_dir, 'models')
    config_dir = os.path.join(app_dir, 'config')

    # 모델 존재 확인
    if not os.path.isdir(models_dir) or not os.path.isdir(config_dir):
        print("오류: NDL ONNX 모델이 없습니다.")
        print("  python -m app.model_downloader")
        sys.exit(1)

    args = [
        sys.executable, '-m', 'PyInstaller',
        '--name', 'HanjaOCR',
        '--noconfirm',
        '--clean',
        # 모델 + 설정 번들
        '--add-data', f'{models_dir}{os.pathsep}app/models',
        '--add-data', f'{config_dir}{os.pathsep}app/config',
        # 전체 패키지 수집 (네이티브 DLL 포함)
        '--collect-all', 'onnxruntime',
        '--collect-all', 'cv2',
        '--collect-all', 'numpy',
        '--collect-all', 'PIL',
        '--collect-all', 'yaml',
        # App 모듈
        '--hidden-import', 'app',
        '--hidden-import', 'app.ocr_engine',
        '--hidden-import', 'app.rtmdet',
        '--hidden-import', 'app.parseq',
        '--hidden-import', 'app.model_downloader',
        '--hidden-import', 'app.reading_order',
        '--hidden-import', 'app.exporter',
        '--hidden-import', 'app.desktop_app',
        '--windowed',
        entry_script,
    ]

    print("PyInstaller 빌드 시작...")
    result = subprocess.run(args, cwd=base_dir)

    if result.returncode == 0:
        dist_dir = os.path.join(base_dir, 'dist', 'HanjaOCR')
        print()
        print("빌드 성공!")
        print(f"출력 디렉토리: {dist_dir}")
        print("HanjaOCR.exe를 실행하면 됩니다. 인터넷 연결 불필요.")
    else:
        print("빌드 실패!", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    build()
