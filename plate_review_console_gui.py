#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List

# Locale/Tk encoding hiccup fixer (the "iconv can't find en" / locale warning)
os.environ.setdefault("LANG", "en_US.UTF-8")
os.environ.setdefault("LC_ALL", "en_US.UTF-8")

import tkinter as tk
from tkinter import filedialog, ttk, messagebox

from PIL import Image, ImageTk

import plate_pipeline as pipe


TYPE_FA = {
    "normal": "سواری",
    "gov": "دولتی",
    "taxi": "تاکسی",
    "public": "عمومی",
    "yellow": "زرد (نامشخص)",
    "police": "پلیس",
    "diplomat": "دیپلمات/سیاسی",
    "army": "ارتش",
    "temporary": "گذر موقت",
    "unknown": "نامشخص",
}

def default_allowed(plate_type: str) -> bool:
    # پیش‌فرض قابل تغییر از داخل UI
    return plate_type in {"normal", "taxi", "public"}

@dataclass
class PlateRecord:
    idx: int
    image_path: str
    run_dir: str
    plate_type: str
    type_conf: float
    final_compact_lat: str
    final_lat: str
    allowed: bool

    plate_detection_path: Optional[str] = None
    plate_crop_path: Optional[str] = None
    char_detection_path: Optional[str] = None

class PlateReviewConsole(tk.Tk):
    def __init__(self, best: Path, chars: Path, yolov5_dir: Path, device: str, conf: float, runs_dir: Path, assets_dir: Path):
        super().__init__()
        self.title("Plate Review Console")
        self.geometry("1180x760")

        self.best = best
        self.chars = chars
        self.yolov5_dir = yolov5_dir
        self.device = device
        self.conf = conf
        self.runs_dir = runs_dir
        self.assets_dir = assets_dir

        self.history_path = (self.runs_dir / "history.json").resolve()
        self.records: List[PlateRecord] = []
        self._selected_run_dir: Optional[str] = None

        self._car_imgtk = None
        self._plate_imgtk = None

        self._build_ui()
        self._load_history()

    # ---------------- UI ----------------
    def _build_ui(self):
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        top = ttk.Frame(self, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="انتخاب تصویر خودرو…", command=self.pick_image).pack(side=tk.LEFT)
        ttk.Button(top, text="حذف رکورد", command=self.delete_selected).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="ویرایش دستی", command=self.edit_selected).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="تغییر وضعیت مجاز/غیرمجاز", command=self.toggle_allowed).pack(side=tk.LEFT, padx=6)

        self.status_var = tk.StringVar(value="آماده")
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=14)

        mid = ttk.Frame(self, padding=10)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Left: previews
        left = ttk.Frame(mid)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        lf_car = ttk.LabelFrame(left, text="تصویر خودرو", padding=8)
        lf_car.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.car_label = ttk.Label(lf_car)
        self.car_label.pack(fill=tk.BOTH, expand=True)

        lf_plate = ttk.LabelFrame(left, text="تصویر پلاک", padding=8)
        lf_plate.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(10, 0))
        self.plate_label = ttk.Label(lf_plate)
        self.plate_label.pack(fill=tk.BOTH, expand=True)

        # Right: list + details
        right = ttk.Frame(mid)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        cols = ("idx", "plate", "type", "status")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=22)
        self.tree.heading("idx", text="#")
        self.tree.heading("plate", text="Plate (latin)")
        self.tree.heading("type", text="نوع")
        self.tree.heading("status", text="وضعیت")

        self.tree.column("idx", width=42, anchor=tk.CENTER)
        self.tree.column("plate", width=240, anchor=tk.W)
        self.tree.column("type", width=120, anchor=tk.W)
        self.tree.column("status", width=110, anchor=tk.CENTER)

        self.tree.tag_configure("allowed", foreground="#1a7f37")
        self.tree.tag_configure("blocked", foreground="#c1121f")

        self.tree.pack(side=tk.TOP, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        self.detail_var = tk.StringVar(value="متن: -   |   نوع: -")
        ttk.Label(right, textvariable=self.detail_var, padding=(0, 10, 0, 0)).pack(side=tk.TOP, fill=tk.X)

    # ---------------- Persistence ----------------
    def _load_history(self):
        if not self.history_path.is_file():
            return
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            for item in data:
                rec = PlateRecord(**item)
                self.records.append(rec)
            self._refresh_tree()
        except Exception:
            # ignore malformed history
            pass

    def _save_history(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(r) for r in self.records]
        self.history_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Actions ----------------
    def pick_image(self):
        initdir = str((self.assets_dir / "test-images").resolve()) if self.assets_dir.exists() else str(Path.cwd())
        fp = filedialog.askopenfilename(
            title="انتخاب تصویر خودرو",
            initialdir=initdir,
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")],
        )
        if not fp:
            return
        self.status_var.set("در حال پردازش…")
        th = threading.Thread(target=self._run_pipeline, args=(Path(fp),), daemon=True)
        th.start()

    def _run_pipeline(self, image_path: Path):
        try:
            out = pipe.process_image(
                image_path=image_path,
                best_path=self.best,
                chars_path=self.chars,
                yolov5_dir=self.yolov5_dir,
                device=self.device,
                char_conf=self.conf,
                save=True,
                runs_dir=self.runs_dir,
                no_show=True,
            )
        except Exception as e:
            self.after(0, lambda: self._show_error(f"خطا در اجرا:\n{e}"))
            return

        plate_type = out.get("plate_type", "unknown")
        allowed = default_allowed(plate_type)

        rec = PlateRecord(
            idx=len(self.records) + 1,
            image_path=out.get("image_path", str(image_path)),
            run_dir=out.get("run_dir", ""),
            plate_type=plate_type,
            type_conf=float(out.get("type_conf", 0.0)),
            final_compact_lat=out.get("final_compact_lat", ""),
            final_lat=out.get("final_lat", ""),
            allowed=allowed,
            plate_detection_path=out.get("plate_detection_path"),
            plate_crop_path=out.get("plate_crop_path"),
            char_detection_path=out.get("char_detection_path"),
        )

        self.records.append(rec)
        self.after(0, lambda: self._on_new_record(rec))

    def _on_new_record(self, rec: PlateRecord):
        self._add_tree_row(rec)
        self._save_history()
        self.status_var.set("آماده")
        # auto-select new item
        iid = str(rec.idx)
        self.tree.selection_set(iid)
        self.tree.see(iid)
        self._show_record(rec)

    # ---------------- Tree helpers ----------------
    def _refresh_tree(self):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for rec in self.records:
            self._add_tree_row(rec)

    def _add_tree_row(self, rec: PlateRecord):
        tfa = TYPE_FA.get(rec.plate_type, rec.plate_type)
        status = "مجاز" if rec.allowed else "غیرمجاز"
        tag = "allowed" if rec.allowed else "blocked"
        self.tree.insert("", tk.END, iid=str(rec.idx), values=(rec.idx, rec.final_compact_lat, tfa, status), tags=(tag,))

    def on_select(self, _evt=None):
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        rec = self._get_record_by_iid(iid)
        if rec:
            self._show_record(rec)

    def _get_record_by_iid(self, iid: str) -> Optional[PlateRecord]:
        try:
            idx = int(iid)
        except Exception:
            return None
        for r in self.records:
            if r.idx == idx:
                return r
        return None

    # ---------------- Preview ----------------
    def _show_record(self, rec: PlateRecord):
        tfa = TYPE_FA.get(rec.plate_type, rec.plate_type)
        self.detail_var.set(f"متن: {rec.final_compact_lat}   |   نوع: {tfa} (conf={rec.type_conf:.2f})")
        # show images
        self._set_image(self.car_label, rec.plate_detection_path)
        self._set_image(self.plate_label, rec.plate_crop_path)

    def _set_image(self, label: ttk.Label, path: Optional[str]):
        if not path or not Path(path).is_file():
            label.configure(image="", text="(تصویر موجود نیست)")
            return
        try:
            img = Image.open(path).convert("RGB")
            # fit to label area
            max_w = 640
            max_h = 300
            w, h = img.size
            scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
            img = img.resize((int(w * scale), int(h * scale)))
            imgtk = ImageTk.PhotoImage(img)
            label.configure(image=imgtk, text="")
            # hold references
            if label is self.car_label:
                self._car_imgtk = imgtk
            else:
                self._plate_imgtk = imgtk
        except Exception:
            label.configure(image="", text="(خطا در بارگذاری تصویر)")

    # ---------------- Edit/Delete/Toggle ----------------
    def delete_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        rec = self._get_record_by_iid(iid)
        if not rec:
            return
        if not messagebox.askyesno("حذف", f"رکورد #{rec.idx} حذف شود؟ (فایل‌ها در runs_local باقی می‌مانند)"):
            return
        # remove
        self.records = [r for r in self.records if r.idx != rec.idx]
        # reindex
        for i, r in enumerate(self.records, start=1):
            r.idx = i
        self._refresh_tree()
        self._save_history()

    def toggle_allowed(self):
        rec = self._selected_record()
        if not rec:
            return
        rec.allowed = not rec.allowed
        self._refresh_tree()
        self._save_history()
        self._show_record(rec)

    def edit_selected(self):
        rec = self._selected_record()
        if not rec:
            return

        win = tk.Toplevel(self)
        win.title("ویرایش دستی")
        win.geometry("420x240")

        ttk.Label(win, text="متن (compact latin):").pack(anchor=tk.W, padx=10, pady=(10, 0))
        text_var = tk.StringVar(value=rec.final_compact_lat)
        ttk.Entry(win, textvariable=text_var).pack(fill=tk.X, padx=10)

        ttk.Label(win, text="نوع پلاک:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        type_var = tk.StringVar(value=rec.plate_type)
        combo = ttk.Combobox(win, textvariable=type_var, values=list(TYPE_FA.keys()), state="readonly")
        combo.pack(fill=tk.X, padx=10)

        allowed_var = tk.BooleanVar(value=rec.allowed)
        ttk.Checkbutton(win, text="مجاز", variable=allowed_var).pack(anchor=tk.W, padx=10, pady=(10, 0))

        def apply():
            rec.final_compact_lat = text_var.get().strip()
            rec.plate_type = type_var.get().strip()
            rec.allowed = bool(allowed_var.get())
            self._refresh_tree()
            self._save_history()
            self._show_record(rec)
            win.destroy()

        ttk.Button(win, text="ثبت", command=apply).pack(side=tk.RIGHT, padx=10, pady=12)
        ttk.Button(win, text="انصراف", command=win.destroy).pack(side=tk.RIGHT, pady=12)

    def _selected_record(self) -> Optional[PlateRecord]:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._get_record_by_iid(sel[0])

    # ---------------- Misc ----------------
    def _show_error(self, msg: str):
        self.status_var.set("آماده")
        messagebox.showerror("خطا", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", type=str, default=str(Path("models") / "best.pt"))
    ap.add_argument("--chars", type=str, default=str(Path("models") / "CharsYolo.pt"))
    ap.add_argument("--yolov5-dir", type=str, default="yolov5")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--runs-dir", type=str, default="runs_local")
    ap.add_argument("--assets-dir", type=str, default="assets")

    args = ap.parse_args()

    app = PlateReviewConsole(
        best=Path(args.best),
        chars=Path(args.chars),
        yolov5_dir=Path(args.yolov5_dir),
        device=args.device,
        conf=float(args.conf),
        runs_dir=Path(args.runs_dir),
        assets_dir=Path(args.assets_dir),
    )
    app.mainloop()

if __name__ == "__main__":
    main()
