"""Tkinter GUI: dark industrial editor with zoom/pan, touch-up brush and batch mode."""
import math
import os
import queue
import sys
import threading
import traceback
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import settings as prefs
from .detect import (
    AI_MODELS,
    DEFAULT_MODEL,
    refine_with_hints,
)
from .engine import (
    IMG_EXT,
    MAX_SIDES,
    bg_tag,
    detect_mask_info,
    list_images,
    load_image,
    load_image_alpha,
    process,
    process_folder,
    rembg_available,
    render_view,
    save_png,
    soft_edges_available,
)
from .icon import make_icon
from .matting import warm_up_soft_edges
from .snap import (
    edge_glow_overlay,
    prepare_snap,
    region_overlay,
    sample_ref,
    scaled_edges,
    snap_region,
    wand_region,
)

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

    class _Snap:
        """One undo step kept compressed (used when a picture is too large to keep raw copies)."""

        def __init__(self, mask, hints):
            self.shape = mask.shape
            self._m = zlib.compress(mask.tobytes(), 1)
            self._h = zlib.compress(hints.tobytes(), 1)
            self.nbytes = len(self._m) + len(self._h)

        def unpack(self):
            m = np.frombuffer(zlib.decompress(self._m), np.uint8).reshape(self.shape).copy()
            h = np.frombuffer(zlib.decompress(self._h), np.uint8).reshape(self.shape).copy()
            return m, h

    class App(_Base):
        def __init__(self):
            super().__init__()
            self.title("back2Black")
            self.geometry("1180x800")
            self.minsize(940, 760)
            self.configure(bg=BG)
            try:                      # window / taskbar icon; cosmetic only
                self._icon = ImageTk.PhotoImage(make_icon(64))
                self.iconphoto(True, self._icon)
            except Exception:
                self._icon = None

            self.src = None          # PIL source image (RGB, full-res)
            self.mask = None         # full-res uint8 mask (editable)
            self.path = None
            self.src_alpha = None    # the file's own transparency (L image) or None
            self.busy = False
            self.doc_id = 0          # bumped whenever another image is opened
            self._job = None         # token of the running background job
            self._job_kind = None    # "detect" | "refine" (cancellable) | "save" | "batch"
            self._job_seq = 0
            self._work_lock = threading.Lock()   # at most one heavy computation at a time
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
            self.engine_var = tk.StringVar(value="auto")
            self.model_var = tk.StringVar(value=DEFAULT_MODEL)
            self.clean = tk.BooleanVar(value=True)     # remove old-background halo
            self.soft = tk.BooleanVar(value=False)     # hair / fur matting (on save)
            self._soft_state = None                    # None | 'warming' | 'ready'
            self.glow = tk.BooleanVar(value=True)      # glowing edge flashlight
            self.shadow = tk.IntVar(value=0)           # drop shadow strength, percent
            self.trim = tk.BooleanVar(value=False)     # crop to subject on save
            self.square = tk.BooleanVar(value=False)   # pad to square on save
            self.max_side = tk.StringVar(value="OFF")
            self.hints = None                          # 1 = marked subject, 2 = marked background
            self._box = None                           # rubber-band rectangle (image coords)
            self._hover = None
            self._ovl_job = None
            self._ovl_refs = []
            self._vis_box = None
            self._wand_cache = None
            self.feather = tk.DoubleVar(value=1.2)
            self.shift = tk.IntVar(value=0)
            self.tool = tk.StringVar(value="keep")
            self.brush = tk.IntVar(value=24)
            self.snap = tk.BooleanVar(value=True)
            self.tol = tk.IntVar(value=22)
            self._snap_key = None
            self._snap_lab = self._snap_edges = None
            self._snap_ref = None

            self.last_dir = ""
            self._apply_settings(prefs.load())
            self._build()
            self._bind_events()
            self.protocol("WM_DELETE_WINDOW", self._on_close)
            if self.soft.get():
                self.after(800, self._soft_changed)
            self._poll_id = self.after(60, self._poll)

        _SIZE_LABELS = tuple("OFF" if v == 0 else str(v) for v in MAX_SIDES)

        def _export_fx(self):
            """Shadow / trim / square / size options for the final file."""
            lab = self.max_side.get()
            return dict(shadow=self.shadow.get() / 100.0, trim=self.trim.get(),
                        square=self.square.get(), max_side=0 if lab == "OFF" else int(lab))

        # ---------- remembered settings ----------
        def _apply_settings(self, d):
            self.bg_var.set(d["bg"])
            self.custom_color = d["custom_color"]
            if d["bg_image"] and Path(d["bg_image"]).is_file():
                self.bg_image = Path(d["bg_image"])
            if self.bg_var.get() == "image" and self.bg_image is None:
                self.bg_var.set("black")
            self.engine_var.set(d["engine"])
            self.model_var.set(d["model"])
            self.feather.set(d["feather"])
            self.shift.set(d["shift"])
            self.clean.set(d["clean"])
            self.soft.set(d["soft"] and soft_edges_available())
            self.brush.set(d["brush"])
            self.tol.set(d["tol"])
            self.snap.set(d["snap"])
            self.glow.set(d["glow"])
            self.shadow.set(d["shadow"])
            self.trim.set(d["trim"])
            self.square.set(d["square"])
            self.max_side.set("OFF" if d["max_side"] == 0 else str(d["max_side"]))
            self.tool.set(d["tool"])
            if d["last_dir"] and Path(d["last_dir"]).is_dir():
                self.last_dir = d["last_dir"]

        def _current_settings(self):
            return {
                "bg": self.bg_var.get(), "custom_color": self.custom_color,
                "bg_image": str(self.bg_image) if self.bg_image else "",
                "engine": self.engine_var.get(), "model": self.model_var.get(),
                "feather": self.feather.get(), "shift": self.shift.get(),
                "clean": self.clean.get(), "soft": self.soft.get(),
                "brush": self.brush.get(), "tol": self.tol.get(),
                "snap": self.snap.get(), "glow": self.glow.get(),
                "shadow": self.shadow.get(), "trim": self.trim.get(),
                "square": self.square.get(),
                "max_side": self._export_fx()["max_side"],
                "tool": self.tool.get(), "last_dir": self.last_dir,
            }

        def _on_close(self):
            if self.busy and self._job_kind in ("save", "batch"):
                what = "A save" if self._job_kind == "save" else "A batch"
                if not messagebox.askyesno(
                        "back2Black",
                        f"{what} is still running. Quit anyway?\n"
                        "Files already finished are kept; the one in progress is discarded."):
                    return
            try:
                prefs.save(self._current_settings())
            except Exception:           # never block closing the window
                pass
            try:
                self.after_cancel(self._poll_id)
            except Exception:
                pass
            self.destroy()

        def _remember_dir(self, p):
            p = Path(p)
            d = p if p.is_dir() else p.parent
            if d.is_dir():
                self.last_dir = str(d)

        def _dialog_dir(self):
            return self.last_dir or None

        # ---------- layout ----------
        def _build(self):
            side = tk.Frame(self, bg=PANEL, width=280, highlightthickness=1,
                            highlightbackground=EDGE)
            side.pack(side="left", fill="y")
            side.pack_propagate(False)

            tk.Label(side, text="BACK2BLACK", bg=PANEL, fg=ACCENT,
                     font=("Consolas", 20, "bold")).pack(anchor="w", padx=16, pady=(12, 0))
            tk.Label(side, text="EDGE-AWARE BACKGROUND SWAP", bg=PANEL, fg=DIM,
                     font=("Consolas", 8)).pack(anchor="w", padx=16)
            tk.Frame(side, bg=ACCENT, height=2).pack(fill="x", padx=16, pady=(6, 6))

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
            self._check(side, "REMOVE EDGE HALO", self.clean, self._render)

            self._section(side, "ENGINE")
            have_ai = rembg_available()
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            self._radio(r, "AUTO", self.engine_var, "auto", self._redetect, side="left")
            self._radio(r, "AI", self.engine_var, "ai", self._redetect, enabled=have_ai,
                        side="left")
            self._radio(r, "CLASSIC", self.engine_var, "classic", self._redetect, side="left")
            if have_ai:
                r = tk.Frame(side, bg=PANEL)
                r.pack(fill="x", padx=16, pady=(2, 0))
                tk.Label(r, text="MODEL", bg=PANEL, fg=FG, font=("Consolas", 9), width=12,
                         anchor="w").pack(side="left")
                om = tk.OptionMenu(r, self.model_var, *AI_MODELS,
                                   command=lambda _v: self._redetect())
                om.config(bg=EDGE, fg=FG, activebackground="#3a3e43", activeforeground=FG,
                          highlightthickness=0, bd=0, relief="flat", font=("Consolas", 9),
                          takefocus=0)
                om["menu"].config(bg=EDGE, fg=FG, font=("Consolas", 9))
                om.pack(side="left", fill="x", expand=True)
            else:
                tk.Label(side, text=('AI: get the "-ai" download' if getattr(sys, "frozen", False)
                                    else 'AI: pip install "back2black[ai]"'), bg=PANEL, fg=DIM,
                         font=("Consolas", 8)).pack(anchor="w", padx=16)

            self._section(side, "EDGE")
            self._slider(side, "FEATHER", self.feather, 0, 8, 0.1)
            self._slider(side, "GROW/SHRINK", self.shift, -10, 10, 1)
            self._check(side, "SOFT EDGES: HAIR/FUR (ON SAVE)", self.soft, self._soft_changed,
                        enabled=soft_edges_available())

            self._section(side, "OUTPUT")
            self._slider(side, "DROP SHADOW", self.shadow, 0, 100, 5)
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            self._check(r, "TRIM", self.trim, None, side="left")
            self._check(r, "SQUARE", self.square, None, side="left")
            tk.Label(r, text="MAX", bg=PANEL, fg=FG, font=("Consolas", 9)
                     ).pack(side="left", padx=(8, 2))
            om = tk.OptionMenu(r, self.max_side, *self._SIZE_LABELS)
            om.config(bg=EDGE, fg=FG, activebackground="#3a3e43", activeforeground=FG,
                      highlightthickness=0, bd=0, relief="flat", font=("Consolas", 8),
                      takefocus=0)
            om["menu"].config(bg=EDGE, fg=FG, font=("Consolas", 8))
            om.pack(side="left")

            self._section(side, "TOOLS")
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            for val, label in (("keep", "KEEP"), ("erase", "ERASE"), ("wand", "WAND"),
                               ("box", "BOX")):
                self._radio(r, label, self.tool, val, self._tool_changed, side="left")
            self._slider(side, "BRUSH SIZE", self.brush, 4, 80, 1, live=False)
            self._slider(side, "TOLERANCE", self.tol, 4, 60, 1, live=False)
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=10)
            self._check(r, "SNAP [S]", self.snap, self._glow_changed, side="left")
            self._check(r, "EDGE GLOW [E]", self.glow, self._glow_changed, side="left")
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=16, pady=(4, 0))
            self._btn(r, "UNDO", self.undo_last, small=True, side="left", pad=(0, 2))
            self._btn(r, "REFINE", self.refine, small=True, side="left", pad=(2, 2))
            self._btn(r, "RE-DETECT", self._redetect, small=True, side="left", pad=(2, 0))
            r = tk.Frame(side, bg=PANEL)
            r.pack(fill="x", padx=16, pady=(4, 0))
            cmp_btn = self._btn(r, "ORIGINAL", None, small=True, side="left", pad=(0, 2))
            cmp_btn.bind("<ButtonPress-1>", lambda e: self._set_orig(True))
            cmp_btn.bind("<ButtonRelease-1>", lambda e: self._set_orig(False))
            self._btn(r, "FIT", self.fit_view, small=True, side="left", pad=(2, 2))
            self._btn(r, "100%", self.zoom100, small=True, side="left", pad=(2, 0))

            tk.Frame(side, bg=PANEL).pack(fill="y", expand=True)
            self._btn(side, "[ SAVE PNG ]", self.save, accent=True)
            self.status = tk.Label(side, text="READY", bg=PANEL, fg=DIM, font=MONO,
                                   anchor="w", wraplength=250, justify="left")
            self.status.pack(fill="x", padx=16, pady=(6, 10))

            right = tk.Frame(self, bg=BG)
            right.pack(side="left", fill="both", expand=True)
            hint = ("LMB ADD | RMB REMOVE | WHEEL ZOOM | SHIFT-DRAG PAN | SPACE ORIGINAL | "
                    "K X W B TOOLS | S SNAP | E GLOW | CTRL+Z UNDO")
            tk.Label(right, text=hint, bg=BG, fg=DIM, font=("Consolas", 9)
                     ).pack(side="bottom", fill="x", pady=(0, 6))
            self.canvas = tk.Canvas(right, bg=BG, highlightthickness=0, cursor="none")
            self.canvas.pack(fill="both", expand=True)

        def _section(self, parent, text):
            tk.Label(parent, text=text, bg=PANEL, fg=DIM, font=("Consolas", 9, "bold")
                     ).pack(anchor="w", padx=16, pady=(8, 1))

        def _btn(self, parent, text, cmd, accent=False, small=False, side=None, pad=(0, 0)):
            b = tk.Button(parent, text=text, command=cmd, relief="flat", bd=0,
                          bg=ACCENT if accent else EDGE, fg="#000" if accent else FG,
                          activebackground="#ffa040" if accent else "#3a3e43",
                          activeforeground="#000" if accent else FG,
                          font=("Consolas", 9 if small else 11, "bold"),
                          cursor="hand2", pady=4 if small else 7, takefocus=0)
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
                w.pack(side=side, padx=3)
            else:
                w.pack(fill="x", padx=14)

        def _check(self, parent, text, var, cmd, side=None, enabled=True):
            w = tk.Checkbutton(parent, text=text, variable=var, command=cmd, bg=PANEL,
                               fg=FG if enabled else DIM, selectcolor=BG,
                               activebackground=PANEL, activeforeground=ACCENT,
                               font=MONO, anchor="w", bd=0, highlightthickness=0, takefocus=0,
                               state="normal" if enabled else "disabled")
            if side:
                w.pack(side=side, padx=3)
            else:
                w.pack(fill="x", padx=14)

        def _slider(self, parent, text, var, lo, hi, res, live=True):
            f = tk.Frame(parent, bg=PANEL)
            f.pack(fill="x", padx=16)
            tk.Label(f, text=text, bg=PANEL, fg=FG, font=("Consolas", 9), width=12,
                     anchor="w").pack(side="left")
            tk.Scale(f, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     bg=EDGE, fg=FG, troughcolor=BG, highlightthickness=0, bd=0,
                     activebackground=ACCENT, font=("Consolas", 8), sliderrelief="flat",
                     sliderlength=14, width=10, takefocus=0,
                     command=(lambda v: self._schedule_render()) if live else None
                     ).pack(side="left", fill="x", expand=True)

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
            c.bind("<Enter>", lambda e: c.focus_set())
            if not mac:                    # middle button pans
                c.bind("<ButtonPress-2>", self._pan_start)
                c.bind("<B2-Motion>", self._pan_move)
                c.bind("<ButtonRelease-2>", lambda e: self._paint_end())
            c.bind("<Leave>", self._leave)
            # keys go to this window only (not to file dialogs)
            self.bind("<KeyPress-space>", self._space_down)
            self.bind("<KeyRelease-space>", self._space_up)
            self.bind("<Key-0>", lambda e: self.fit_view())
            self.bind("<Key-1>", lambda e: self.zoom100())
            self.bind("<Key-s>", lambda e: self._toggle_snap())
            self.bind("<Key-e>", lambda e: self._toggle_glow())
            for key, tool in (("k", "keep"), ("x", "erase"), ("w", "wand"), ("b", "box")):
                self.bind(f"<Key-{key}>", lambda e, t=tool: self._set_tool(t))
            for seq in ("<Control-z>", "<Control-Z>", "<Command-z>"):
                try:
                    self.bind(seq, lambda e: self.undo_last())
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
                title="Background image", initialdir=self._dialog_dir(),
                filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
            if not p:
                return
            try:
                load_image(p)
            except Exception as e:
                messagebox.showerror("back2Black", f"Cannot open image:\n{e}")
                return
            self.bg_image = Path(p)
            self._remember_dir(p)
            self.bg_var.set("image")
            self._render()

        def _image_radio(self):
            if self.bg_image is None:
                self.pick_bg_image()
            if self.bg_image is None:          # cancelled
                self.bg_var.set("black")
            self._render()

        def _soft_changed(self):
            if not self.soft.get():
                return
            if self._soft_state == "ready":
                self.set_status("SOFT EDGES: SOLVED WHEN YOU SAVE")
                return
            if self._soft_state == "warming":
                return
            self._soft_state = "warming"
            self.set_status("PREPARING SOFT EDGES (FIRST TIME ONLY, UP TO 30 S)...")

            def ok():
                self._soft_state = "ready"
                if not self.busy:
                    self.set_status("SOFT EDGES READY: SOLVED WHEN YOU SAVE")

            def failed(err):
                self._soft_state = None             # try again next time it is ticked
                if not self.busy:
                    self.set_status(f"SOFT EDGES UNAVAILABLE: {type(err).__name__}")

            def work():
                try:
                    warm_up_soft_edges()
                    self.q.put(ok)
                except Exception as exc:
                    self.q.put(lambda err=exc: failed(err))

            threading.Thread(target=work, daemon=True).start()

        def set_status(self, msg):
            self.status.config(text=msg.upper())

        def _poll(self):
            """Run callbacks queued by worker threads. One failing callback must not stop
            the loop, so the next tick is always scheduled."""
            try:
                while True:
                    try:
                        cb = self.q.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        cb()
                    except Exception as exc:        # visible, but the app keeps running
                        traceback.print_exc()       # job bookkeeping is left alone: a running
                        self.set_status(f"INTERNAL ERROR: {type(exc).__name__}")  # save goes on
            finally:
                try:
                    self._poll_id = self.after(60, self._poll)
                except tk.TclError:                 # window already destroyed
                    pass

        # ---------- background jobs ----------
        def _start_job(self, kind, status, work, done, doc_bound=True):
            """Run `work()` in a thread and hand its result to `done(result)` on the UI thread.

            Exactly one job runs at a time. A job tied to the open document (detect, refine)
            is dropped if another image has been opened meanwhile; failures always reset the
            busy state and are shown to the user."""
            self._job_seq += 1
            token = self._job_seq
            self._job, self._job_kind, self.busy = token, kind, True
            doc = self.doc_id if doc_bound else None
            self.set_status(status)

            def run():
                try:
                    with self._work_lock:       # a cancelled job may still be running: wait
                        if token != self._job:  # superseded while waiting: skip the work
                            return
                        result = work()
                except Exception as exc:
                    self.q.put(lambda err=exc: self._job_failed(token, err))
                    return
                self.q.put(lambda: self._job_done(token, doc, done, result))

            threading.Thread(target=run, daemon=True).start()

        def _job_done(self, token, doc, done, result):
            if token != self._job:              # cancelled: another image was opened
                return
            self.busy, self._job, self._job_kind = False, None, None
            if doc is not None and doc != self.doc_id:
                return
            try:
                done(result)
            except Exception as exc:
                self._fail(exc)

        def _job_failed(self, token, err):
            if token != self._job:
                return
            self.busy, self._job, self._job_kind = False, None, None
            self._fail(err)

        def _cancel_doc_job(self):
            """Forget a running detect/refine (its result would belong to the old image)."""
            self.busy, self._job, self._job_kind = False, None, None

        # ---------- loading / detection ----------
        def open_image(self):
            p = filedialog.askopenfilename(
                initialdir=self._dialog_dir(),
                filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
            if p:
                self.load_path(p)

        def load_path(self, p):
            if self.busy and self._job_kind in ("save", "batch"):
                self.set_status("BUSY: WAIT FOR THE SAVE / BATCH TO FINISH")
                return
            try:                      # decode first: a bad file must not disturb the open image
                img, alpha = load_image_alpha(p)
            except Exception as e:
                messagebox.showerror("back2Black", f"Cannot open image:\n{e}")
                return
            if self.busy:             # a detect / refine of the old image: drop its result
                self._cancel_doc_job()
            self.doc_id += 1
            self.src, self.src_alpha, self.path, self.mask = img, alpha, Path(p), None
            self._remember_dir(p)
            self.hints = np.zeros((img.height, img.width), np.uint8)
            self._wand_cache = None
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
            src, engine, model = self.src, self.engine_var.get(), self.model_var.get()

            def work():
                return detect_mask_info(src, engine, model)

            def done(res):
                m, info = res
                label = info["engine"] + (f" - {info['note']}" if info["note"] else "")
                self._done_detect(m, label=label)

            self._start_job("detect", "DETECTING EDGES...", work, done)

        def _done_detect(self, m, reset_hints=True, label=""):
            if m.shape != (self.src.height, self.src.width):
                raise ValueError("result does not match the open image")
            self.mask = np.ascontiguousarray(m)
            if reset_hints:
                self.hints = np.zeros(self.mask.shape, np.uint8)
            tag = f"  [{label}]" if label else ""
            share = float((self.mask > 127).mean())
            verdict = "OK"
            if share < 0.005:
                verdict = "NOTHING FOUND - try the Box or Wand tool"
            elif share > 0.995:
                verdict = "WHOLE IMAGE SELECTED - try Erase, Box or another engine"
            self.set_status(f"{verdict}  {self.src.width}x{self.src.height}{tag}")
            self._render()

        def _fail(self, e):
            self.busy, self._job, self._job_kind = False, None, None
            self.set_status("FAILED")
            messagebox.showerror("back2Black", str(e))

        # ---------- batch ----------
        def batch(self, folder=None):
            if self.busy:
                return
            if folder is None:
                folder = filedialog.askdirectory(
                    title="Folder of images to process", initialdir=self._dialog_dir())
            if not folder:
                return
            folder = Path(folder)
            self._remember_dir(folder)
            if not list_images(folder):
                messagebox.showinfo("back2Black", "No images found in that folder.")
                return
            cfg = dict(bg=self._bg_spec(), engine=self.engine_var.get(),
                       feather=self.feather.get(), shift=self.shift.get(),
                       model=self.model_var.get(), clean=self.clean.get(),
                       soft=self.soft.get() and soft_edges_available(), fx=self._export_fx())

            def prog(i, n, name):
                self.q.put(lambda: self.set_status(f"BATCH {i}/{n}  {name}"))

            def work():
                notes = []
                return process_folder(folder, progress=prog, warnings=notes, **cfg), notes

            def done(res):
                (n_ok, fails, outdir), notes = res
                self.set_status(f"BATCH DONE {n_ok} OK, {len(fails)} FAILED"
                                + (f", {len(notes)} USED FALLBACK" if notes else ""))
                msg = f"{n_ok} image(s) saved to:\n{outdir}"
                if notes:
                    msg += (f"\n\n{len(notes)} image(s) used the classic engine because the AI "
                            "model could not run:\n" + ", ".join(n for n, _ in notes[:8])
                            + (" ..." if len(notes) > 8 else ""))
                if fails:
                    msg += "\n\nFailed:\n" + "\n".join(f"{n}: {e}" for n, e in fails[:8])
                messagebox.showinfo("back2Black", msg)

            self._start_job("batch", "BATCH STARTING...", work, done, doc_bound=False)

        # ---------- tools: brush, wand, box, refine ----------
        UNDO_BYTES = 160 * 1024 * 1024          # hard limit for the whole undo history

        @staticmethod
        def _step_bytes(e):
            return e.nbytes if isinstance(e, _Snap) else e[0].nbytes + e[1].nbytes

        def _push_undo(self):
            if self.mask is None:
                return
            raw = self.mask.nbytes + self.hints.nbytes
            # large pictures: keep the step compressed (masks compress very well)
            entry = (self.mask.copy(), self.hints.copy()) if raw * 2 <= self.UNDO_BYTES \
                else _Snap(self.mask, self.hints)
            self.undo.append(entry)
            del self.undo[:-10]
            while self.undo and sum(map(self._step_bytes, self.undo)) > self.UNDO_BYTES:
                del self.undo[0]            # oldest first; even the newest goes if it alone
                                            # cannot fit, so the limit always holds

        def undo_last(self):
            if self.busy:
                self.set_status("BUSY: UNDO AFTER THE CURRENT OPERATION")
                return
            if self.undo:
                e = self.undo.pop()
                self.mask, self.hints = e.unpack() if isinstance(e, _Snap) else e
                self.set_status("UNDO")
                self._render()

        def _to_img(self, ev):
            x0, y0, s = self._view
            return (ev.x - x0) / s, (ev.y - y0) / s, s

        def _set_tool(self, name):
            self.tool.set(name)
            self._tool_changed()

        def _tool_changed(self):
            self._snap_ref = None
            self.set_status(f"TOOL {self.tool.get().upper()}")
            self._schedule_overlay()

        def _glow_changed(self):
            self._schedule_overlay()

        def _toggle_snap(self):
            self.snap.set(not self.snap.get())
            self.set_status("SNAP ON" if self.snap.get() else "SNAP OFF")
            self._schedule_overlay()

        def _toggle_glow(self):
            self.glow.set(not self.glow.get())
            self.set_status("EDGE GLOW ON" if self.glow.get() else "EDGE GLOW OFF")
            self._schedule_overlay()

        def _paint_start(self, ev, right):
            if ev.state & 0x1 and not right:       # Shift + drag = pan
                self._pan_start(ev)
                return
            if self.mask is None or self.busy:
                return
            tool = self.tool.get()
            if tool == "wand":
                self._wand_click(ev, right)
                return
            if tool == "box":
                if not right:
                    self._box_start(ev)
                return
            self._push_undo()
            self._last = None
            self._snap_ref = None
            self._paint(ev, right)

        def _paint_move(self, ev, right):
            if self._pan:
                self._pan_move(ev)
                return
            if self._box:
                self._box_move(ev)
            elif (self.mask is not None and not self.busy
                  and self.tool.get() in ("keep", "erase")):
                self._paint(ev, right)
            self._cursor(ev)

        def _paint_end(self):
            self._last = None
            self._snap_ref = None
            self._pan = None
            if self._box:
                self._box_finish()

        def _paint(self, ev, right):
            ix, iy, s = self._to_img(ev)
            erase = (self.tool.get() == "erase") != right
            val = 0 if erase else 255
            hv = 2 if erase else 1
            r = max(1, int(self.brush.get() / s))
            pt = (int(ix), int(iy))
            if self.snap.get():
                self._paint_snap(pt, r, val, hv)
                return
            core = max(1, r // 3)                  # only the middle of a stroke is a firm hint
            if self._last is not None:
                cv2.line(self.mask, self._last, pt, val, thickness=2 * r)
                cv2.line(self.hints, self._last, pt, hv, thickness=2 * core)
            cv2.circle(self.mask, pt, r, val, -1)
            cv2.circle(self.hints, pt, core, hv, -1)
            self._last = pt
            self._schedule_render()

        def _snap_data(self):
            if self._snap_key != id(self.src):
                self.set_status("PREPARING EDGES...")
                self.update_idletasks()
                self._snap_lab, self._snap_edges = prepare_snap(self.src)
                self._snap_key = id(self.src)
                self.set_status("SNAP READY")
            return self._snap_lab, self._snap_edges

        def _paint_snap(self, pt, r, val, hv):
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
                self.hints[y0:y0 + h, x0:x0 + w][reg] = hv
                self._snap_ref = 0.85 * self._snap_ref + 0.15 * mean
            self._last = pt
            self._schedule_render()

        # -- magic wand --
        def _wand_at(self, ix, iy):
            lab, edges = self._snap_data()
            key = (id(self.src), int(ix), int(iy), self.tol.get())
            if self._wand_cache and self._wand_cache[0] == key:
                return self._wand_cache[1]
            reg = wand_region(lab, edges, int(ix), int(iy), self.tol.get())
            self._wand_cache = (key, reg)
            return reg

        def _wand_click(self, ev, right):
            ix, iy, _ = self._to_img(ev)
            reg = self._wand_at(ix, iy)
            if reg is None:
                self.set_status("WAND: CLICK INSIDE THE IMAGE")
                return
            sel = reg > 0
            self._push_undo()
            self.mask[sel] = 0 if right else 255
            self.hints[sel] = 2 if right else 1
            self.set_status(f"WAND {'REMOVED' if right else 'ADDED'} {sel.mean() * 100:.1f}%")
            self._wand_cache = None
            self._schedule_render()

        # -- box select --
        def _box_start(self, ev):
            ix, iy, _ = self._to_img(ev)
            self._box = [ix, iy, ix, iy]

        def _box_move(self, ev):
            ix, iy, _ = self._to_img(ev)
            self._box[2:] = [ix, iy]
            x0, y0, s = self._view
            self.canvas.delete("box")
            self.canvas.create_rectangle(self._box[0] * s + x0, self._box[1] * s + y0,
                                         self._box[2] * s + x0, self._box[3] * s + y0,
                                         outline=ACCENT, width=2, dash=(6, 3), tags="box")

        def _box_finish(self):
            b, self._box = self._box, None
            self.canvas.delete("box")
            if b is None or self.src is None:
                return
            W, H = self.src.size
            s = self._view[2]
            x0, x1 = sorted((max(0, b[0]), min(W, b[2])))
            y0, y1 = sorted((max(0, b[1]), min(H, b[3])))
            if (x1 - x0) * s < 12 or (y1 - y0) * s < 12:
                self.set_status("BOX TOO SMALL")
                return
            self._run_refine(rect=(int(x0), int(y0), int(x1), int(y1)), use_mask=False)

        # -- GrabCut refinement from everything the user marked --
        def refine(self):
            if self.mask is None:
                return
            if not (self.hints > 0).any():
                self.set_status("MARK AREAS FIRST: KEEP / ERASE / WAND")
                return
            self._run_refine()

        def _run_refine(self, rect=None, use_mask=True):
            if self.src is None or self.mask is None or self.busy:
                return
            self._push_undo()
            src, hints = self.src, self.hints.copy()
            mask = self.mask.copy() if use_mask else None

            def work():
                return refine_with_hints(src, mask, hints, rect=rect)

            self._start_job("refine", "REFINING...", work,
                            lambda m: self._done_detect(m, reset_hints=False, label="refined"))

        # -- cursor and glowing overlays --
        def _leave(self, _e):
            self._hover = None
            self.canvas.delete("cur")
            self.canvas.delete("ovl")

        def _cursor(self, ev):
            self._hover = (ev.x, ev.y)
            c = self.canvas
            c.delete("cur")
            if self.src is None:
                return
            tool = self.tool.get()
            if tool in ("keep", "erase"):
                r = self.brush.get()
                col = "#ff3b30" if tool == "erase" else "#34c759"
                c.create_oval(ev.x - r, ev.y - r, ev.x + r, ev.y + r, outline=col, width=1,
                              tags="cur", dash=(4, 3) if self.snap.get() else ())
                c.create_line(ev.x - 3, ev.y, ev.x + 3, ev.y, fill=col, tags="cur")
                c.create_line(ev.x, ev.y - 3, ev.x, ev.y + 3, fill=col, tags="cur")
            else:
                col = "#00e1ff" if tool == "wand" else ACCENT
                c.create_line(ev.x - 10, ev.y, ev.x + 10, ev.y, fill=col, tags="cur")
                c.create_line(ev.x, ev.y - 10, ev.x, ev.y + 10, fill=col, tags="cur")
                c.create_oval(ev.x - 4, ev.y - 4, ev.x + 4, ev.y + 4, outline=col, tags="cur")
            self._schedule_overlay()

        def _schedule_overlay(self):
            if self._ovl_job is None:
                self._ovl_job = self.after(30, self._update_overlay)

        def _put_overlay(self, rgba, px, py):
            img = ImageTk.PhotoImage(Image.fromarray(rgba))
            self._ovl_refs.append(img)
            self.canvas.create_image(px, py, image=img, anchor="nw", tags="ovl")

        def _show_region(self, patch, rx, ry, color):
            """Draw a glowing region preview; `patch` sits at image pixel (rx, ry)."""
            if self._vis_box is None:
                return
            x0, y0, s = self._view
            il, it, ir, ib = self._vis_box
            h, w = patch.shape
            ax0, ay0 = max(rx, il), max(ry, it)
            ax1, ay1 = min(rx + w, ir), min(ry + h, ib)
            if ax1 <= ax0 or ay1 <= ay0:
                return
            sub = patch[ay0 - ry:ay1 - ry, ax0 - rx:ax1 - rx]
            size = (max(1, round((ax1 - ax0) * s)), max(1, round((ay1 - ay0) * s)))
            disp = cv2.resize(sub, size, interpolation=cv2.INTER_NEAREST)
            self._put_overlay(region_overlay(disp, color), round(ax0 * s + x0),
                              round(ay0 * s + y0))

        def _update_overlay(self):
            self._ovl_job = None
            c = self.canvas
            c.delete("ovl")
            self._ovl_refs = []
            if (self.src is None or self.mask is None or self._hover is None or self.busy
                    or self.show_orig or self._pan or self._box):
                return
            hx, hy = self._hover
            x0, y0, s = self._view
            ix, iy = (hx - x0) / s, (hy - y0) / s
            W, H = self.src.size
            if not (0 <= ix < W and 0 <= iy < H):
                return
            tool = self.tool.get()
            lab, edges = self._snap_data()

            # what the next click / stroke would select
            if tool == "wand":
                reg = self._wand_at(ix, iy)
                if reg is not None:
                    bx, by, bw, bh = cv2.boundingRect(reg)
                    if bw and bh:
                        self._show_region(reg[by:by + bh, bx:bx + bw], bx, by, (140, 255, 90))
            elif tool in ("keep", "erase") and self.snap.get():
                r = max(1, int(self.brush.get() / s))
                ref = self._snap_ref
                if ref is None:
                    ref = sample_ref(lab, edges, int(ix), int(iy), r)
                res = None if ref is None else snap_region(
                    lab, edges, int(ix), int(iy), r, ref, self.tol.get())
                if res is not None:
                    rx, ry, reg, _ = res
                    col = (255, 59, 48) if tool == "erase" else (52, 199, 89)
                    self._show_region(reg.astype(np.uint8) * 255, rx, ry, col)

            # glowing flashlight over the detected edges
            if self.glow.get():
                radius = max(70, int(self.brush.get() * 3))
                bx0, by0 = max(0, math.floor((hx - radius - x0) / s)), max(
                    0, math.floor((hy - radius - y0) / s))
                bx1, by1 = min(W, math.ceil((hx + radius - x0) / s)), min(
                    H, math.ceil((hy + radius - y0) / s))
                if bx1 > bx0 and by1 > by0:
                    size = (max(1, round((bx1 - bx0) * s)), max(1, round((by1 - by0) * s)))
                    ed = scaled_edges(edges, (bx0, by0, bx1, by1), size, s)
                    px, py = round(bx0 * s + x0), round(by0 * s + y0)
                    self._put_overlay(edge_glow_overlay(ed, hx - px, hy - py, radius), px, py)
            c.tag_raise("cur")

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
            c.delete("ovl")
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
            self._vis_box = (il, it, ir, ib)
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
                    img = render_view(
                        self.src, self.mask, box, size, self._bg_spec(),
                        feather=self.feather.get(), shift=self.shift.get(),
                        clean=self.clean.get(), shadow=self.shadow.get() / 100.0,
                        src_alpha=self.src_alpha)
                if img.mode == "RGBA":
                    img = Image.alpha_composite(
                        self._checker(size).convert("RGBA"), img).convert("RGB")
                self._tk = ImageTk.PhotoImage(img)
                c.create_image(round(il * s + x0), round(it * s + y0), image=self._tk,
                               anchor="nw", tags="img")
            c.create_text(10, 8, anchor="nw", text=f"{s * 100:.0f}%", fill=DIM,
                          font=("Consolas", 9), tags="img")
            c.tag_lower("img")
            self._schedule_overlay()

        # ---------- save ----------
        def save(self):
            if self.busy:
                self.set_status("BUSY: TRY AGAIN IN A MOMENT")
                return
            if self.src is None or self.mask is None:
                messagebox.showinfo("back2Black", "Nothing to save yet.")
                return
            bg = self._bg_spec()
            p = filedialog.asksaveasfilename(
                defaultextension=".png", initialdir=self._save_dir(),
                initialfile=f"{self.path.stem}_{bg_tag(bg)}.png", filetypes=[("PNG", "*.png")])
            if not p:
                return
            try:
                if Path(p).exists() and os.path.samefile(p, self.path):
                    messagebox.showwarning(
                        "back2Black", "That would replace the original image.\n"
                                      "Choose a different file name.")
                    return
            except OSError:
                pass
            src, mask, alpha = self.src, self.mask.copy(), self.src_alpha
            opts = dict(feather=self.feather.get(), shift=self.shift.get(),
                        clean=self.clean.get(), soft=self.soft.get() and soft_edges_available(),
                        fx=self._export_fx(), src_alpha=alpha)

            def work():
                save_png(process(src, bg, mask=mask, **opts), p)
                return p

            self._start_job("save", "SAVING...", work, self._saved, doc_bound=False)

        def _save_dir(self):
            return self.last_dir or str(self.path.parent)

        def _saved(self, path):
            self._remember_dir(path)
            self.set_status(f"SAVED {Path(path).name}")


def run_gui():
    if not HAVE_TK:
        sys.exit("tkinter is not available. On Linux: sudo apt install python3-tk")
    App().mainloop()
