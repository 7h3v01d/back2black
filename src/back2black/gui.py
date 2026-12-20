"""Tkinter GUI: dark industrial editor with zoom/pan, touch-up brush and batch mode."""
import math
import queue
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .engine import (
    IMG_EXT,
    bg_tag,
    compose,
    detect_mask,
    list_images,
    load_image,
    process,
    process_folder,
    refine_alpha,
    rembg_available,
)
from .snap import prepare_snap, sample_ref, snap_region

try:
    import tkinter as tk
    from tkinter import colorchooser, filedialog, messagebox

    from PIL import ImageTk
    HAVE_TK = True
except Exception:  # headless box: CLI still works
    HAVE_TK = False

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAVE_DND = True
except Exception:
    HAVE_DND = False

BG, PANEL, EDGE = "#101112", "#1a1c1e", "#2c2f33"
FG, DIM, ACCENT = "#d8dadc", "#7d8288", "#ff7a00"
MONO = ("Consolas", 10)

if HAVE_TK:
    _Base = TkinterDnD.Tk if HAVE_DND else tk.Tk

    class App(_Base):
        def __init__(self):
            super().__init__()
            self.title("back2Black")
            self.geometry("1180x800")
            self.minsize(940, 780)
            self.configure(bg=BG)

            self.src = None          # PIL source image (RGB, full-res)
            self.mask = None         # full-res uint8 mask (editable)
            self.path = None
            self.busy = False
            self.show_orig = False
            self.undo = []
            self.q = queue.Queue()

            self._view = (0, 0, 1.0)   # x0, y0, scale of the drawn preview
            self._tk = None
            self._small = None
            self._small_key = None
            self.fit = True            # auto-fit view
            self.vscale = 1.0          # screen px per image px
            self.vcx = self.vcy = 0.0  # image point at canvas centre
            self._pan = None
            self.custom_color = "#ff7a00"
            self.bg_image = None
            self._checker_cache = {}
            self._last = None
            self._render_pending = False
            self._rel_job = None

            self.bg_var = tk.StringVar(value="black")
            self.engine_var = tk.StringVar(value="ai" if rembg_available() else "auto")
            self.feather = tk.DoubleVar(value=1.2)
            self.shift = tk.IntVar(value=0)
            self.tool = tk.StringVar(value="keep")
            self.brush = tk.IntVar(value=24)
            self.snap = tk.BooleanVar(value=True)
            self.tol = tk.IntVar(value=22)
            self._snap_key = None
            self._snap_lab = self._snap_edges = None
            self._snap_ref = None

            self._build()
            self._bind_events()
            self.after(60, self._poll)

        # ---------- layout ----------
        def _build(self):
            side = tk.Frame(self, bg=PANEL, width=280, highlightthickness=1,
                            highlightbackground=EDGE)
            side.pack(side="left", fill="y")
            side.pack_propagate(False)

            tk.Label(side, text="BACK2BLACK", bg=PANEL, fg=ACCENT,
                     font=("Consolas", 20, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
            tk.Label(side, text="EDGE-AWARE BACKGROUND SWAP", bg=PANEL, fg=DIM,
                     font=("Consolas", 8)).pack(anchor="w", padx=16)
            tk.Frame(side, bg=ACCENT, height=2).pack(fill="x", padx=16, pady=(8, 8))

            row = tk.Frame(side, bg=PANEL)
            row.pack(fill="x", padx=16)
            self._btn(row, "[ OPEN ]", self.open_image, side="left", pad=(0, 3))
            self._btn(row, "[ BATCH ]", self.batch, side="left", pad=(3, 0))

            self._section(side, "BACKGROUND")
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            for val, label in (("black", "BLACK"), ("white", "WHITE"), ("transparent", "ALPHA")):
                self._radio(r, label, self.bg_var, val, self._render, side="left")
            r2 = tk.Frame(side, bg=PANEL)
            r2.pack(fill="x", padx=10, pady=(2, 0))
            self._radio(r2, "COLOR", self.bg_var, "color", self._render, side="left")
            self.swatch = tk.Button(r2, bg=self.custom_color, activebackground=self.custom_color,
                                    width=2, relief="flat", bd=0, cursor="hand2",
                                    takefocus=0, command=self.pick_color)
            self.swatch.pack(side="left", padx=(0, 10))
            self._radio(r2, "IMAGE", self.bg_var, "image", self._image_radio, side="left")
            tk.Button(r2, text="...", bg=EDGE, fg=FG, relief="flat", bd=0, width=3,
                      cursor="hand2", takefocus=0, command=self.pick_bg_image
                      ).pack(side="left")

            self._section(side, "ENGINE")
            self._radio(side, "AUTO  (OpenCV GrabCut)", self.engine_var, "auto", self._redetect)
            ai_txt = "AI    (rembg U2-Net)" if rembg_available() else "AI    (pip install rembg)"
            self._radio(side, ai_txt, self.engine_var, "ai", self._redetect,
                        enabled=rembg_available())

            self._section(side, "EDGE")
            self._slider(side, "FEATHER px", self.feather, 0, 8, 0.1)
            self._slider(side, "GROW / SHRINK px", self.shift, -10, 10, 1)

            self._section(side, "TOUCH-UP BRUSH")
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            self._radio(r, "KEEP", self.tool, "keep", None, side="left")
            self._radio(r, "ERASE", self.tool, "erase", None, side="left")
            self._slider(side, "BRUSH SIZE px", self.brush, 4, 80, 1, live=False)
            tk.Checkbutton(side, text="SNAP TO EDGES  [S]", variable=self.snap,
                           bg=PANEL, fg=FG, selectcolor=BG, activebackground=PANEL,
                           activeforeground=ACCENT, font=MONO, anchor="w", bd=0,
                           highlightthickness=0, takefocus=0).pack(fill="x", padx=14)
            self._slider(side, "SNAP TOLERANCE", self.tol, 4, 60, 1, live=False)
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=16)
            self._btn(r, "UNDO", self.undo_last, small=True, side="left", pad=(0, 3))
            self._btn(r, "RE-DETECT", self._redetect, small=True, side="left", pad=(3, 0))

            cmp_btn = self._btn(side, "HOLD: ORIGINAL  [SPACE]", None, small=True)
            cmp_btn.bind("<ButtonPress-1>", lambda e: self._set_orig(True))
            cmp_btn.bind("<ButtonRelease-1>", lambda e: self._set_orig(False))
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=16)
            self._btn(r, "FIT [0]", self.fit_view, small=True, side="left", pad=(0, 3))
            self._btn(r, "100% [1]", self.zoom100, small=True, side="left", pad=(3, 0))

            tk.Frame(side, bg=PANEL).pack(fill="y", expand=True)
            self._btn(side, "[ SAVE PNG ]", self.save, accent=True)
            self.status = tk.Label(side, text="READY", bg=PANEL, fg=DIM, font=MONO,
                                   anchor="w", wraplength=250, justify="left")
            self.status.pack(fill="x", padx=16, pady=(8, 12))

            right = tk.Frame(self, bg=BG)
            right.pack(side="left", fill="both", expand=True)
            hint = ("LMB KEEP | RMB ERASE | WHEEL ZOOM | SHIFT-DRAG PAN | "
                    "SPACE ORIGINAL | S SNAP | CTRL+Z UNDO")
            tk.Label(right, text=hint, bg=BG, fg=DIM, font=("Consolas", 9)
                     ).pack(side="bottom", fill="x", pady=(0, 6))
            self.canvas = tk.Canvas(right, bg=BG, highlightthickness=0, cursor="none")
            self.canvas.pack(fill="both", expand=True)

        def _section(self, parent, text):
            tk.Label(parent, text=text, bg=PANEL, fg=DIM, font=("Consolas", 9, "bold")
                     ).pack(anchor="w", padx=16, pady=(12, 2))

        def _btn(self, parent, text, cmd, accent=False, small=False, side=None, pad=(0, 0)):
            b = tk.Button(parent, text=text, command=cmd, relief="flat", bd=0,
                          bg=ACCENT if accent else EDGE, fg="#000" if accent else FG,
                          activebackground="#ffa040" if accent else "#3a3e43",
                          activeforeground="#000" if accent else FG,
                          font=("Consolas", 9 if small else 11, "bold"),
                          cursor="hand2", pady=5 if small else 8, takefocus=0)
            if side:
                b.pack(side=side, fill="x", expand=True, padx=pad)
            else:
                b.pack(fill="x", padx=16, pady=(8, 0))
            return b

        def _radio(self, parent, text, var, val, cmd, enabled=True, side=None):
            w = tk.Radiobutton(parent, text=text, variable=var, value=val, command=cmd,
                               bg=PANEL, fg=FG if enabled else DIM, selectcolor=BG,
                               activebackground=PANEL, activeforeground=ACCENT,
                               font=MONO, anchor="w", bd=0, highlightthickness=0,
                               takefocus=0, state="normal" if enabled else "disabled")
            if side:
                w.pack(side=side, padx=4)
            else:
                w.pack(fill="x", padx=14)

        def _slider(self, parent, text, var, lo, hi, res, live=True):
            tk.Label(parent, text=text, bg=PANEL, fg=FG, font=("Consolas", 9)
                     ).pack(anchor="w", padx=16)
            tk.Scale(parent, variable=var, from_=lo, to=hi, resolution=res,
                     orient="horizontal", bg=EDGE, fg=FG, troughcolor=BG,
                     highlightthickness=0, bd=0, activebackground=ACCENT,
                     font=("Consolas", 8), sliderrelief="flat", sliderlength=16,
                     width=12, takefocus=0,
                     command=(lambda v: self._schedule_render()) if live else None
                     ).pack(fill="x", padx=14)

        def _bind_events(self):
            c = self.canvas
            c.bind("<Configure>", lambda e: self._schedule_render())
            mac = sys.platform == "darwin"
            for btn in ((1, 2, 3) if mac else (1, 3)):   # mac: button 2 is the right button
                right = btn != 1
                c.bind(f"<ButtonPress-{btn}>", lambda e, r=right: self._paint_start(e, r))
                c.bind(f"<B{btn}-Motion>", lambda e, r=right: self._paint_move(e, r))
                c.bind(f"<ButtonRelease-{btn}>", lambda e: self._paint_end())
            c.bind("<Motion>", self._cursor)
            c.bind("<MouseWheel>", self._wheel)
            c.bind("<Button-4>", self._wheel)
            c.bind("<Button-5>", self._wheel)
            if not mac:                    # middle button pans
                c.bind("<ButtonPress-2>", self._pan_start)
                c.bind("<B2-Motion>", self._pan_move)
                c.bind("<ButtonRelease-2>", lambda e: self._paint_end())
            c.bind("<Leave>", lambda e: c.delete("cur"))
            self.bind_all("<KeyPress-space>", self._space_down)
            self.bind_all("<KeyRelease-space>", self._space_up)
            self.bind_all("<Key-0>", lambda e: self.fit_view())
            self.bind_all("<Key-s>", lambda e: self._toggle_snap())
            self.bind_all("<Key-1>", lambda e: self.zoom100())
            for seq in ("<Control-z>", "<Control-Z>", "<Command-z>"):
                try:
                    self.bind_all(seq, lambda e: self.undo_last())
                except tk.TclError:
                    pass
            if HAVE_DND:
                c.drop_target_register(DND_FILES)
                c.dnd_bind("<<Drop>>", self._on_drop)

        # ---------- helpers ----------
        def _bg_spec(self):
            v = self.bg_var.get()
            if v == "color":
                return self.custom_color
            if v == "image":
                return str(self.bg_image) if self.bg_image else "black"
            return v

        def pick_color(self):
            c = colorchooser.askcolor(color=self.custom_color, title="Background colour")
            if c and c[1]:
                self.custom_color = c[1]
                self.swatch.config(bg=c[1], activebackground=c[1])
                self.bg_var.set("color")
                self._render()

        def pick_bg_image(self):
            p = filedialog.askopenfilename(
                title="Background image",
                filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
            if not p:
                return
            try:
                load_image(p)
            except Exception as e:
                messagebox.showerror("back2Black", f"Cannot open image:\n{e}")
                return
            self.bg_image = Path(p)
            self.bg_var.set("image")
            self._render()

        def _image_radio(self):
            if self.bg_image is None:
                self.pick_bg_image()
            if self.bg_image is None:          # cancelled
                self.bg_var.set("black")
            self._render()

        def set_status(self, msg):
            self.status.config(text=msg.upper())

        def _poll(self):
            try:
                while True:
                    self.q.get_nowait()()
            except queue.Empty:
                pass
            self.after(60, self._poll)

        # ---------- loading / detection ----------
        def open_image(self):
            p = filedialog.askopenfilename(
                filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
            if p:
                self.load_path(p)

        def load_path(self, p):
            try:
                img = load_image(p)
            except Exception as e:
                messagebox.showerror("back2Black", f"Cannot open image:\n{e}")
                return
            self.src, self.path, self.mask = img, Path(p), None
            self.fit = True
            self._snap_key = None
            self._snap_lab = self._snap_edges = None
            self.undo.clear()
            self._small_key = None
            self._render()
            self._redetect()

        def _on_drop(self, event):
            items = [Path(x) for x in self.tk.splitlist(event.data)]
            if not items:
                return
            if items[0].is_dir():
                self.batch(folder=items[0])
            elif items[0].suffix.lower() in IMG_EXT:
                self.load_path(items[0])

        def _redetect(self):
            if self.src is None or self.busy:
                return
            if self.mask is not None:
                self._push_undo()
            self.busy = True
            self.set_status("DETECTING EDGES...")
            src, engine = self.src, self.engine_var.get()

            def work():
                try:
                    m = detect_mask(src, engine)
                    self.q.put(lambda: self._done_detect(m))
                except Exception as exc:
                    self.q.put(lambda err=exc: self._fail(err))

            threading.Thread(target=work, daemon=True).start()

        def _done_detect(self, m):
            self.busy = False
            self.mask = np.ascontiguousarray(m)
            self.set_status(f"OK  {self.src.width}x{self.src.height}")
            self._render()

        def _fail(self, e):
            self.busy = False
            self.set_status("FAILED")
            messagebox.showerror("back2Black", str(e))

        # ---------- batch ----------
        def batch(self, folder=None):
            if self.busy:
                return
            if folder is None:
                folder = filedialog.askdirectory(title="Folder of images to process")
            if not folder:
                return
            folder = Path(folder)
            if not list_images(folder):
                messagebox.showinfo("back2Black", "No images found in that folder.")
                return
            self.busy = True
            cfg = dict(bg=self._bg_spec(), engine=self.engine_var.get(),
                       feather=self.feather.get(), shift=self.shift.get())

            def prog(i, n, name):
                self.q.put(lambda: self.set_status(f"BATCH {i}/{n}  {name}"))

            def work():
                done, fails, outdir = process_folder(folder, progress=prog, **cfg)

                def finish():
                    self.busy = False
                    self.set_status(f"BATCH DONE {done} OK, {len(fails)} FAILED")
                    msg = f"{done} image(s) saved to:\n{outdir}"
                    if fails:
                        msg += "\n\nFailed:\n" + "\n".join(f"{n}: {e}" for n, e in fails[:8])
                    messagebox.showinfo("back2Black", msg)

                self.q.put(finish)

            threading.Thread(target=work, daemon=True).start()

        # ---------- brush ----------
        def _push_undo(self):
            if self.mask is None:
                return
            self.undo.append(self.mask.copy())
            del self.undo[:-15]

        def undo_last(self):
            if self.undo:
                self.mask = self.undo.pop()
                self.set_status("UNDO")
                self._render()

        def _to_img(self, ev):
            x0, y0, s = self._view
            return (ev.x - x0) / s, (ev.y - y0) / s, s

        def _paint_start(self, ev, right):
            if ev.state & 0x1 and not right:       # Shift + drag = pan
                self._pan_start(ev)
                return
            if self.mask is None:
                return
            self._push_undo()
            self._last = None
            self._snap_ref = None
            self._paint(ev, right)

        def _paint_move(self, ev, right):
            if self._pan:
                self._pan_move(ev)
                return
            if self.mask is not None:
                self._paint(ev, right)
            self._cursor(ev)

        def _paint_end(self):
            self._last = None
            self._snap_ref = None
            self._pan = None

        def _paint(self, ev, right):
            ix, iy, s = self._to_img(ev)
            erase = (self.tool.get() == "erase") != right
            val = 0 if erase else 255
            r = max(1, int(self.brush.get() / s))
            pt = (int(ix), int(iy))
            if self.snap.get():
                self._paint_snap(pt, r, val)
                return
            if self._last is not None:
                cv2.line(self.mask, self._last, pt, val, thickness=2 * r)
            cv2.circle(self.mask, pt, r, val, -1)
            self._last = pt
            self._schedule_render()

        def _toggle_snap(self):
            self.snap.set(not self.snap.get())
            self.set_status("SNAP ON" if self.snap.get() else "SNAP OFF")

        def _snap_data(self):
            if self._snap_key != id(self.src):
                self.set_status("PREPARING EDGES...")
                self.update_idletasks()
                self._snap_lab, self._snap_edges = prepare_snap(self.src)
                self._snap_key = id(self.src)
                self.set_status("SNAP READY")
            return self._snap_lab, self._snap_edges

        def _paint_snap(self, pt, r, val):
            lab, edges = self._snap_data()
            if self._snap_ref is None:
                self._snap_ref = sample_ref(lab, edges, pt[0], pt[1], r)
                if self._snap_ref is None:          # started outside the image
                    return
            pts = [pt]
            if self._last is not None:              # fill gaps between mouse events
                dx, dy = pt[0] - self._last[0], pt[1] - self._last[1]
                n = min(24, int(max(abs(dx), abs(dy)) / max(1, r // 2)))
                pts = [(self._last[0] + dx * i // (n + 1), self._last[1] + dy * i // (n + 1))
                       for i in range(1, n + 1)] + [pt]
            for px, py in pts:
                res = snap_region(lab, edges, px, py, r, self._snap_ref, self.tol.get())
                if res is None:
                    continue
                x0, y0, reg, mean = res
                h, w = reg.shape
                self.mask[y0:y0 + h, x0:x0 + w][reg] = val
                self._snap_ref = 0.85 * self._snap_ref + 0.15 * mean
            self._last = pt
            self._schedule_render()

        def _cursor(self, ev):
            self.canvas.delete("cur")
            if self.src is None:
                return
            r = self.brush.get()
            col = "#ff3b30" if self.tool.get() == "erase" else "#34c759"
            self.canvas.create_oval(ev.x - r, ev.y - r, ev.x + r, ev.y + r,
                                    outline=col, width=1, tags="cur",
                                    dash=(4, 3) if self.snap.get() else ())
            self.canvas.create_line(ev.x - 3, ev.y, ev.x + 3, ev.y, fill=col, tags="cur")
            self.canvas.create_line(ev.x, ev.y - 3, ev.x, ev.y + 3, fill=col, tags="cur")

        # ---------- compare ----------
        def _set_orig(self, on):
            if self.show_orig != on:
                self.show_orig = on
                self._render()

        def _space_down(self, e):
            if self._rel_job:
                self.after_cancel(self._rel_job)
                self._rel_job = None
            self._set_orig(True)

        def _space_up(self, e):
            self._rel_job = self.after(50, self._space_off)

        def _space_off(self):
            self._rel_job = None
            self._set_orig(False)

        # ---------- preview ----------
        def _checker(self, size, cell=12):
            if size not in self._checker_cache:
                self._checker_cache.clear()
                w, h = size
                yy, xx = np.mgrid[0:h, 0:w]
                c = (((xx // cell) + (yy // cell)) % 2) * 22 + 38
                self._checker_cache[size] = Image.fromarray(
                    np.dstack([c, c, c]).astype(np.uint8))
            return self._checker_cache[size]

        def _schedule_render(self):
            if not self._render_pending:
                self._render_pending = True
                self.after_idle(self._render)

        def _canvas_size(self):
            return max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)

        def _fit_scale(self):
            W, H = self.src.size
            cw, ch = self._canvas_size()
            return min((cw - 40) / W, (ch - 40) / H, 1.0)

        def _clamp(self):
            W, H = self.src.size
            self.vcx = min(max(self.vcx, 0), W)
            self.vcy = min(max(self.vcy, 0), H)

        def fit_view(self):
            self.fit = True
            self._schedule_render()

        def zoom100(self):
            if self.src is not None:
                self.fit = False
                self.vscale = 1.0
                self._schedule_render()

        def _wheel(self, ev):
            if self.src is None:
                return
            up = getattr(ev, "delta", 0) > 0 or getattr(ev, "num", 0) == 4
            x0, y0, s = self._view
            ix, iy = (ev.x - x0) / s, (ev.y - y0) / s
            ns = s * (1.2 if up else 1 / 1.2)
            if ns <= self._fit_scale():
                self.fit = True
            else:
                ns = min(ns, 40.0)
                cw, ch = self._canvas_size()
                self.fit = False
                self.vscale = ns
                self.vcx = ix - (ev.x - cw / 2) / ns
                self.vcy = iy - (ev.y - ch / 2) / ns
                self._clamp()
            self._schedule_render()

        def _pan_start(self, ev):
            if self.src is not None:
                self.fit = False
                self._pan = (ev.x, ev.y, self.vcx, self.vcy)

        def _pan_move(self, ev):
            if self._pan:
                sx, sy, cx, cy = self._pan
                s = self.vscale
                self.vcx = cx - (ev.x - sx) / s
                self.vcy = cy - (ev.y - sy) / s
                self._clamp()
                self._schedule_render()

        def _render(self):
            self._render_pending = False
            c = self.canvas
            c.delete("img")
            cw, ch = self._canvas_size()
            if self.src is None:
                c.create_text(cw // 2, ch // 2, tags="img", fill=DIM, justify="center",
                              font=("Consolas", 14),
                              text="OPEN AN IMAGE TO BEGIN." +
                                   ("\nOR DROP A FILE / FOLDER HERE." if HAVE_DND else ""))
                return
            W, H = self.src.size
            if self.fit:
                self.vscale = self._fit_scale()
                self.vcx, self.vcy = W / 2, H / 2
            s = self.vscale
            left, top = self.vcx - cw / (2 * s), self.vcy - ch / (2 * s)
            x0, y0 = -left * s, -top * s
            self._view = (x0, y0, s)
            c.create_rectangle(x0 - 1, y0 - 1, x0 + W * s + 1, y0 + H * s + 1,
                               outline=ACCENT, tags="img")

            il, it = max(0, math.floor(left)), max(0, math.floor(top))
            ir, ib = min(W, math.ceil(left + cw / s)), min(H, math.ceil(top + ch / s))
            if ir > il and ib > it:
                box = (il, it, ir, ib)
                size = (max(1, round((ir - il) * s)), max(1, round((ib - it) * s)))
                if self._small_key != (box, size):
                    res = Image.NEAREST if s >= 4 else (Image.LANCZOS if s < 1 else Image.BILINEAR)
                    self._small = self.src.resize(size, res, box=box)
                    self._small_key = (box, size)
                if self.show_orig or self.mask is None:
                    img = self._small
                else:
                    m = cv2.resize(self.mask[it:ib, il:ir], size,
                                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                    a = refine_alpha(m, self.feather.get() * s, int(round(self.shift.get() * s)))
                    img = compose(self._small, a, self._bg_spec())
                if img.mode == "RGBA":
                    img = Image.alpha_composite(
                        self._checker(size).convert("RGBA"), img).convert("RGB")
                self._tk = ImageTk.PhotoImage(img)
                c.create_image(round(il * s + x0), round(it * s + y0), image=self._tk,
                               anchor="nw", tags="img")
            c.create_text(10, 8, anchor="nw", text=f"{s * 100:.0f}%", fill=DIM,
                          font=("Consolas", 9), tags="img")
            c.tag_lower("img")

        # ---------- save ----------
        def save(self):
            if self.src is None or self.mask is None:
                messagebox.showinfo("back2Black", "Nothing to save yet.")
                return
            bg = self._bg_spec()
            p = filedialog.asksaveasfilename(
                defaultextension=".png", initialdir=str(self.path.parent),
                initialfile=f"{self.path.stem}_{bg_tag(bg)}.png", filetypes=[("PNG", "*.png")])
            if p:
                out = process(self.src, bg, mask=self.mask,
                              feather=self.feather.get(), shift=self.shift.get())
                out.save(p, "PNG")
                self.set_status(f"SAVED {Path(p).name}")


def run_gui():
    if not HAVE_TK:
        sys.exit("tkinter is not available. On Linux: sudo apt install python3-tk")
    App().mainloop()
