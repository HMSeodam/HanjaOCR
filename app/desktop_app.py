"""
漢字 OCR 데스크톱 GUI (NDL-lite 스타일).

tkinter 기반 GUI. 이미지/폴더 선택 → OCR → 결과 미리보기 + 내보내기.
"""

import os
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

from PIL import Image, ImageTk

from .ocr_engine import HanjaOCR, OCRResult
from .exporter import Exporter


class HanjaOCRApp:
    SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.pdf'}

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("漢字 OCR")
        self.root.geometry("1100x750")
        self.root.minsize(900, 600)

        self.engine = None
        self.input_files: list[Path] = []
        self.output_dir: Path = None
        self.results: list[OCRResult] = []
        self.current_idx = 0
        self._preview_photo = None

        self._build_ui()
        self._init_engine()

    # ── UI 구성 ──────────────────────────────────────────────

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)

        pad = {'padx': 8, 'pady': 4}

        # Row 0: 상단 안내
        lbl = ttk.Label(self.root, text="처리할 이미지와 출력처를 선택하고 「OCR」 버튼을 누르세요.",
                         font=("", 10))
        lbl.grid(row=0, column=0, sticky="w", **pad)

        # Row 1: 입력 파일/폴더 선택
        frm_input = ttk.Frame(self.root)
        frm_input.grid(row=1, column=0, sticky="ew", **pad)
        ttk.Button(frm_input, text="이미지 파일 처리", command=self._select_files).pack(side="left")
        ttk.Button(frm_input, text="폴더 내 이미지 처리", command=self._select_folder).pack(side="left", padx=(8, 0))
        self.lbl_input = ttk.Label(frm_input, text="  선택된 파일 없음", foreground="gray")
        self.lbl_input.pack(side="left", padx=(12, 0))

        # Row 2: 출력처 + OCR 버튼 + 출력 형식
        frm_ctrl = ttk.Frame(self.root)
        frm_ctrl.grid(row=2, column=0, sticky="ew", **pad)
        ttk.Button(frm_ctrl, text="출력처 선택", command=self._select_output).pack(side="left")
        self.lbl_output = ttk.Label(frm_ctrl, text="  출력처 미선택 (입력 폴더와 동일)", foreground="gray")
        self.lbl_output.pack(side="left", padx=(8, 0))

        # Spacer
        ttk.Label(frm_ctrl, text="").pack(side="left", expand=True, fill="x")

        # 출력 형식
        ttk.Label(frm_ctrl, text="출력 형식:").pack(side="left", padx=(0, 4))
        self.export_fmt = tk.StringVar(value="txt")
        for fmt in ["txt", "html", "json"]:
            ttk.Radiobutton(frm_ctrl, text=fmt.upper(), variable=self.export_fmt, value=fmt).pack(side="left")

        # OCR 버튼
        self.btn_ocr = ttk.Button(frm_ctrl, text="  OCR  ", command=self._run_ocr)
        self.btn_ocr.pack(side="left", padx=(16, 0))

        # Row 3: 진행 상태
        frm_prog = ttk.Frame(self.root)
        frm_prog.grid(row=3, column=0, sticky="ew", **pad)
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(frm_prog, variable=self.progress_var,
                                             maximum=100, length=400)
        self.progress_bar.pack(side="left", fill="x", expand=True)
        self.lbl_status = ttk.Label(frm_prog, text="준비 중...", width=50)
        self.lbl_status.pack(side="left", padx=(12, 0))

        # Row 4: 결과 표시 (이미지 + 텍스트)
        frm_result = ttk.Frame(self.root)
        frm_result.grid(row=4, column=0, sticky="nsew", **pad)
        frm_result.columnconfigure(0, weight=1)
        frm_result.columnconfigure(1, weight=1)
        frm_result.rowconfigure(1, weight=1)

        # 결과 헤더 (네비게이션)
        frm_nav = ttk.Frame(frm_result)
        frm_nav.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Label(frm_nav, text="처리 결과 프리뷰", font=("", 10, "bold")).pack(side="left")
        self.btn_prev = ttk.Button(frm_nav, text="< 이전 이미지", command=self._prev_image, state="disabled")
        self.btn_prev.pack(side="left", padx=(16, 0))
        self.btn_next = ttk.Button(frm_nav, text="다음 이미지 >", command=self._next_image, state="disabled")
        self.btn_next.pack(side="left", padx=(4, 0))
        self.lbl_page = ttk.Label(frm_nav, text="")
        self.lbl_page.pack(side="left", padx=(8, 0))

        # 이미지 프리뷰 (왼쪽)
        self.canvas_preview = tk.Canvas(frm_result, bg="#e0e0e0", highlightthickness=0)
        self.canvas_preview.grid(row=1, column=0, sticky="nsew", padx=(0, 4), pady=(4, 0))

        # OCR 텍스트 결과 (오른쪽)
        frm_text = ttk.Frame(frm_result)
        frm_text.grid(row=1, column=1, sticky="nsew", padx=(4, 0), pady=(4, 0))
        frm_text.rowconfigure(0, weight=1)
        frm_text.columnconfigure(0, weight=1)

        self.txt_result = tk.Text(frm_text, wrap="word",
                                   font=("Batang", 12), bg="#fafafa", spacing3=4)
        scroll = ttk.Scrollbar(frm_text, orient="vertical", command=self.txt_result.yview)
        self.txt_result.configure(yscrollcommand=scroll.set)
        self.txt_result.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        # 텍스트 태그 설정
        self.txt_result.tag_configure("normal", foreground="#222")
        self.txt_result.tag_configure("uncertain", background="#fff176", foreground="#222")
        self.txt_result.tag_configure("unreadable", foreground="#e53935")
        self.txt_result.tag_configure("line_label", foreground="#999", font=("", 9))

    # ── 엔진 초기화 ──────────────────────────────────────────

    def _init_engine(self):
        def init():
            try:
                self.engine = HanjaOCR()
                self.engine._get_detector()
                self.engine._get_recognizer()
                self.root.after(0, lambda: self.lbl_status.configure(
                    text="NDL OCR 엔진 준비 완료 (오프라인 모드)", foreground="green"))
            except Exception as e:
                self.root.after(0, lambda: self.lbl_status.configure(
                    text=f"엔진 로딩 실패: {e}", foreground="red"))
        threading.Thread(target=init, daemon=True).start()

    # ── 파일/폴더 선택 ────────────────────────────────────────

    def _select_files(self):
        files = filedialog.askopenfilenames(
            title="이미지 파일 선택",
            filetypes=[
                ("이미지/PDF", "*.jpg *.jpeg *.png *.tiff *.tif *.bmp *.pdf"),
                ("모든 파일", "*.*"),
            ])
        if files:
            self.input_files = [Path(f) for f in files]
            if len(self.input_files) == 1:
                self.lbl_input.configure(text=f"  처리 대상: {self.input_files[0].name}", foreground="black")
            else:
                self.lbl_input.configure(text=f"  처리 대상: {len(self.input_files)}개 파일", foreground="black")

    def _select_folder(self):
        folder = filedialog.askdirectory(title="이미지 폴더 선택")
        if folder:
            folder_path = Path(folder)
            files = sorted([
                f for f in folder_path.iterdir()
                if f.suffix.lower() in self.SUPPORTED_EXT
            ])
            if not files:
                messagebox.showwarning("경고", "선택한 폴더에 지원되는 이미지 파일이 없습니다.")
                return
            self.input_files = files
            self.lbl_input.configure(
                text=f"  처리 대상: {folder_path.name}/ ({len(files)}개 파일)", foreground="black")

    def _select_output(self):
        folder = filedialog.askdirectory(title="출력처 선택")
        if folder:
            self.output_dir = Path(folder)
            self.lbl_output.configure(text=f"  출력처: {self.output_dir}", foreground="black")

    # ── OCR 실행 ──────────────────────────────────────────────

    def _run_ocr(self):
        if not self.input_files:
            messagebox.showwarning("경고", "처리할 파일을 먼저 선택하세요.")
            return
        if self.engine is None:
            messagebox.showerror("오류", "OCR 엔진이 아직 로딩되지 않았습니다.")
            return

        self.btn_ocr.configure(state="disabled")
        self.results = []
        self.current_idx = 0

        def worker():
            total = len(self.input_files)
            start_time = time.time()

            for idx, fpath in enumerate(self.input_files):
                self.root.after(0, lambda i=idx, n=fpath.name: (
                    self.progress_var.set((i / total) * 100),
                    self.lbl_status.configure(text=f"[{i+1}/{total}] {n} OCR 처리 중...", foreground="blue"),
                ))

                try:
                    result = self.engine.process_file(str(fpath))
                    self.results.append(result)

                    # 결과 파일 저장
                    out_dir = self.output_dir or fpath.parent
                    fmt = self.export_fmt.get()
                    self._save_result(result, out_dir, fpath.stem, fmt)

                    # 마지막 결과 프리뷰 업데이트
                    self.current_idx = len(self.results) - 1
                    self.root.after(0, lambda r=result, p=str(fpath): self._show_result(r, p))

                except Exception as e:
                    self.results.append(None)
                    self.root.after(0, lambda n=fpath.name, err=str(e):
                        self.lbl_status.configure(text=f"오류 ({n}): {err}", foreground="red"))

            elapsed = time.time() - start_time
            done_count = sum(1 for r in self.results if r is not None)
            self.root.after(0, lambda: (
                self.progress_var.set(100),
                self.lbl_status.configure(
                    text=f"{done_count}개 이미지 OCR 완료 / 소요 시간 {elapsed:.1f}초",
                    foreground="green"),
                self.btn_ocr.configure(state="normal"),
                self._update_nav_buttons(),
            ))

        threading.Thread(target=worker, daemon=True).start()

    def _save_result(self, result: OCRResult, out_dir: Path, stem: str, fmt: str):
        os.makedirs(out_dir, exist_ok=True)
        if fmt == "html":
            content = Exporter.to_html(result)
            ext = ".html"
        elif fmt == "json":
            content = Exporter.to_json(result)
            ext = ".json"
        else:
            content = Exporter.to_txt(result)
            ext = ".txt"
        out_path = out_dir / f"{stem}_ocr{ext}"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

    # ── 결과 표시 ─────────────────────────────────────────────

    def _show_result(self, result: OCRResult, image_path: str):
        # 이미지 프리뷰
        try:
            img = Image.open(image_path)
            self.canvas_preview.update_idletasks()
            cw = max(self.canvas_preview.winfo_width(), 200)
            ch = max(self.canvas_preview.winfo_height(), 200)
            ratio = min(cw / img.width, ch / img.height, 1.0)
            new_w, new_h = max(1, int(img.width * ratio)), max(1, int(img.height * ratio))
            img_resized = img.resize((new_w, new_h), Image.LANCZOS)
            self._preview_photo = ImageTk.PhotoImage(img_resized)
            self.canvas_preview.delete("all")
            self.canvas_preview.create_image(cw // 2, ch // 2, image=self._preview_photo)
        except Exception:
            pass

        # OCR 텍스트
        self.txt_result.configure(state="normal")
        self.txt_result.delete("1.0", "end")

        for page in result.pages:
            for col in page.columns:
                self.txt_result.insert("end", f"[행 {col.column_index + 1}] ", "line_label")
                for cr in col.characters:
                    self.txt_result.insert("end", cr.char, cr.status)
                self.txt_result.insert("end", "\n")

        if result.total_chars == 0:
            self.txt_result.insert("end", "(인식된 문자 없음)", "line_label")

        self.txt_result.configure(state="disabled")
        self._update_nav_buttons()

    def _update_nav_buttons(self):
        has_many = len(self.results) > 1
        self.btn_prev.configure(state="normal" if has_many and self.current_idx > 0 else "disabled")
        self.btn_next.configure(state="normal" if has_many and self.current_idx < len(self.results) - 1 else "disabled")
        if self.results:
            self.lbl_page.configure(text=f"({self.current_idx + 1}/{len(self.results)})")

    def _prev_image(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            r = self.results[self.current_idx]
            if r:
                self._show_result(r, str(self.input_files[self.current_idx]))

    def _next_image(self):
        if self.current_idx < len(self.results) - 1:
            self.current_idx += 1
            r = self.results[self.current_idx]
            if r:
                self._show_result(r, str(self.input_files[self.current_idx]))

    # ── 실행 ──────────────────────────────────────────────────

    def run(self):
        self.root.mainloop()


def main():
    app = HanjaOCRApp()
    app.run()


if __name__ == '__main__':
    main()
