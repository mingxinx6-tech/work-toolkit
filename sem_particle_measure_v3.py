"""
SEM 颗粒粒径测量工具  v3.0
============================
新增：图像自动分析模式（CLAHE + 双边滤波 + Watershed 分水岭）
保留：手动画线测量 + 比例尺校准 + 区间汇总报告

操作流程：
  1. 打开图像
  2. 比例尺校准（拖拽标尺 → 输入真实长度 µm）
  3. 选择测量方式：
     a) 自动分析：点击「自动分析」，调节参数后一键检测
     b) 手动测量：拖拽直径线段（与 v2 相同）
  4. 结果可手动删除误检，或补充手动测量
  5. 生成 PDF 报告（含区间汇总）

依赖：pip install pillow matplotlib scipy opencv-python
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import math, os, datetime, threading
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from scipy import stats

# ── 中文字体 ────────────────────────────────────────────────────────
def _find_cn_font():
    cands = ["Microsoft YaHei","SimHei","STHeiti","PingFang SC",
             "WenQuanYi Micro Hei","Noto Sans CJK SC"]
    avail = {f.name for f in fm.fontManager.ttflist}
    for c in cands:
        if c in avail:
            return c
    for f in fm.fontManager.ttflist:
        if any(k in f.name.lower() for k in ("hei","song","noto","hans")):
            return f.name
    return None

_CN = _find_cn_font()
if _CN:
    plt.rcParams["font.family"] = _CN
plt.rcParams["axes.unicode_minus"] = False

# ── 颜色常量 ────────────────────────────────────────────────────────
C_BG     = "#0d1b2a"
C_PANEL  = "#162536"
C_TEAL   = "#17a589"
C_ORANGE = "#e67e22"
C_YELLOW = "#f1c40f"
C_WHITE  = "#ffffff"
C_GRAY   = "#8da9c4"
C_DARK   = "#0a1520"
C_GREEN  = "#27ae60"
C_RED    = "#e74c3c"

INTERVAL_COLORS = [
    "#17a589","#2980b9","#8e44ad","#e67e22",
    "#e74c3c","#27ae60","#f39c12","#16a085",
    "#2c3e50","#d35400","#7f8c8d","#c0392b",
]


# ════════════════════════════════════════════════════════════════════
#  图像分析核心（纯算法，与 GUI 解耦）
# ════════════════════════════════════════════════════════════════════
def auto_detect_particles(pil_img, roi=None,
                           clahe_clip=2.5,
                           dist_thresh_pct=0.45,
                           min_area=150, max_area=12000,
                           min_circularity=0.50):
    """
    输入：PIL RGB 图像，可选 ROI=(x,y,w,h)
    返回：list of dict(cx,cy,eq_diam,major,minor,area,circularity,contour)
    """
    img_np = np.array(pil_img.convert("L"))
    if roi:
        x, y, w, h = roi
        img_np = img_np[y:y+h, x:x+w]
        offset = (x, y)
    else:
        offset = (0, 0)

    # 1. CLAHE 增强
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8,8))
    enh = clahe.apply(img_np)

    # 2. 双边滤波（保边）
    bil = cv2.bilateralFilter(enh, d=7, sigmaColor=40, sigmaSpace=7)

    # 3. 高斯模糊 + Otsu
    blur = cv2.GaussianBlur(bil, (5,5), 1.2)
    _, otsu = cv2.threshold(blur, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. 形态学清理
    k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    k_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    cleaned = cv2.morphologyEx(otsu, cv2.MORPH_OPEN,  k_s, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_s, iterations=1)

    # 5. 距离变换
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, sure_fg = cv2.threshold(dist_norm, int(dist_thresh_pct*255), 255,
                               cv2.THRESH_BINARY)
    sure_bg = cv2.dilate(cleaned, k_m, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 6. Watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
    markers_out = cv2.watershed(img_bgr, markers)

    # 7. 提取属性
    results = []
    for label in range(2, markers_out.max() + 1):
        mask = (markers_out == label).astype(np.uint8)
        area = int(mask.sum())
        if area < min_area or area > max_area:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        if len(c) < 5:
            continue
        perim = cv2.arcLength(c, True)
        circularity = 4 * math.pi * area / (perim**2 + 1e-6)
        if circularity < min_circularity:
            continue
        ellipse = cv2.fitEllipse(c)
        (cx, cy), (ma, mi), angle = ellipse
        eq_diam = 2 * math.sqrt(area / math.pi)
        results.append(dict(
            cx=cx + offset[0],
            cy=cy + offset[1],
            eq_diam=eq_diam,
            major=ma, minor=mi,
            area=area,
            circularity=circularity,
            contour=c + np.array([[[offset[0], offset[1]]]]),
            source="auto"
        ))

    # 同时返回中间图用于调试显示
    debug = dict(
        enhanced=enh, otsu=otsu, cleaned=cleaned,
        dist=dist, sure_fg=sure_fg, markers=markers_out
    )
    return results, debug


# ════════════════════════════════════════════════════════════════════
#  主应用
# ════════════════════════════════════════════════════════════════════
class SEMTool(tk.Tk):
    MODE_SCALE   = "scale"
    MODE_MEASURE = "measure"

    def __init__(self):
        super().__init__()
        self.title("SEM 颗粒粒径测量工具  v3.0")
        self.geometry("1480x860")
        self.configure(bg=C_BG)
        self.minsize(900, 600)

        # 核心数据
        self.image_path  = None
        self.pil_orig    = None
        self.scale_ratio = None   # px / µm
        self.mode        = self.MODE_SCALE

        # 记录：每条 = dict(id, px, um, cx,cy, eq_diam/major/minor,
        #                   source, x0,y0,x1,y1 [仅手动])
        self.records   = []
        self._next_id  = 1

        # 画布状态
        self.zoom    = 1.0
        self.off_x   = 0.0
        self.off_y   = 0.0
        self._pan    = None
        self._dstart = None
        self._rubber = None
        self._tkimg  = None

        self._build_ui()

    # ════════════════════════════════════════════════════
    #  UI 构建
    # ════════════════════════════════════════════════════
    def _build_ui(self):
        # ── 顶部工具栏 ──────────────────────────────────
        bar = tk.Frame(self, bg=C_DARK, pady=5)
        bar.pack(fill="x")

        def B(parent, text, cmd, bg="#1b4f72"):
            return tk.Button(parent, text=text, command=cmd,
                             bg=bg, fg=C_WHITE, relief="flat",
                             font=("Microsoft YaHei",9),
                             padx=9, pady=4, cursor="hand2",
                             activebackground="#2980b9",
                             activeforeground="white")

        B(bar, "📂 打开图像", self._open_image).pack(side="left", padx=(10,4))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=5)

        self.btn_sc = B(bar, "📏 比例尺校准", self._mode_scale, C_TEAL)
        self.btn_sc.pack(side="left", padx=3)
        self.btn_ms = B(bar, "✏️ 手动测量",   self._mode_measure)
        self.btn_ms.pack(side="left", padx=3)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=5)

        # 自动分析按钮（醒目）
        self.btn_auto = B(bar, "🔬 自动分析", self._open_auto_dialog, bg="#6c3483")
        self.btn_auto.pack(side="left", padx=3)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=5)

        B(bar, "🗑 清除全部",  self._clear_all,       bg="#6e2e1a").pack(side="left", padx=3)
        B(bar, "📄 生成报告",  self._generate_report, bg="#1a3a6e").pack(side="left", padx=3)

        self.lbl_scale = tk.Label(bar, text="  比例尺：未校准",
            bg=C_DARK, fg=C_YELLOW, font=("Microsoft YaHei",9,"bold"))
        self.lbl_scale.pack(side="left", padx=10)

        self.lbl_mode = tk.Label(bar, text="模式：比例尺校准",
            bg=C_DARK, fg=C_TEAL, font=("Microsoft YaHei",9,"bold"))
        self.lbl_mode.pack(side="right", padx=12)

        # ── 主体：画布 + 右侧面板 ──────────────────────
        body = tk.PanedWindow(self, orient="horizontal", bg=C_BG,
                              sashwidth=4, sashrelief="flat")
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg=C_DARK)
        body.add(left, minsize=600, stretch="always")

        self.canvas = tk.Canvas(left, bg="#111111", cursor="crosshair",
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>",  self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>",   self._pan_start)
        self.canvas.bind("<B3-Motion>",        self._pan_move)
        self.canvas.bind("<ButtonPress-2>",   self._pan_start)
        self.canvas.bind("<B2-Motion>",        self._pan_move)
        self.canvas.bind("<MouseWheel>",      self._zoom_evt)
        self.canvas.bind("<Button-4>",        self._zoom_evt)
        self.canvas.bind("<Button-5>",        self._zoom_evt)
        self.canvas.bind("<Configure>",       lambda e: self._full_redraw())

        self.canvas.create_text(400, 300,
            text="点击【打开图像】加载 SEM 图",
            fill="#4a6a8a", font=("Microsoft YaHei",14))

        # 右侧面板
        right = tk.Frame(body, bg=C_PANEL, width=320)
        body.add(right, minsize=280, stretch="never")

        tk.Label(right, text="📊 测量记录", bg=C_PANEL, fg=C_WHITE,
                 font=("Microsoft YaHei",11,"bold"), pady=6).pack(fill="x")

        self.lbl_count = tk.Label(right, text="已测：0 颗",
            bg=C_PANEL, fg=C_TEAL, font=("Microsoft YaHei",10,"bold"))
        self.lbl_count.pack()

        # 图例：自动/手动
        leg = tk.Frame(right, bg=C_PANEL)
        leg.pack(pady=2)
        tk.Label(leg, text="● 自动", bg=C_PANEL, fg=C_GREEN,
                 font=("Microsoft YaHei",8)).pack(side="left", padx=6)
        tk.Label(leg, text="● 手动", bg=C_PANEL, fg=C_ORANGE,
                 font=("Microsoft YaHei",8)).pack(side="left", padx=6)

        cols = ("编号","来源","直径 µm","圆度")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=20)
        cw = [44, 46, 72, 60]
        for c, w in zip(cols, cw):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="center", stretch=False)

        sty = ttk.Style(); sty.theme_use("clam")
        sty.configure("Treeview",
            background=C_PANEL, foreground="#c8d8e8",
            fieldbackground=C_PANEL, rowheight=21,
            font=("Consolas",8))
        sty.configure("Treeview.Heading",
            background=C_DARK, foreground=C_TEAL,
            font=("Microsoft YaHei",8,"bold"))
        sty.map("Treeview",
            background=[("selected",C_TEAL)],
            foreground=[("selected","white")])

        vsb = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscroll=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True, padx=(6,0), pady=4)
        vsb.pack(side="left", fill="y", pady=4, padx=(0,4))

        self.tree.bind("<Delete>",    lambda e: self._delete_selected())
        self.tree.bind("<BackSpace>", lambda e: self._delete_selected())
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.lbl_stats = tk.Label(right, text="",
            bg=C_PANEL, fg=C_GRAY, font=("Consolas",8),
            justify="left", anchor="w", padx=8)
        self.lbl_stats.pack(fill="x", pady=(2,0))

        tk.Label(right,
            text="选中行按 Delete 删除\n右键/中键拖拽平移，滚轮缩放",
            bg=C_PANEL, fg="#4a6a8a",
            font=("Microsoft YaHei",8), justify="center").pack(pady=4)

        self.status = tk.Label(self, text="就绪", bg=C_DARK, fg=C_GRAY,
            font=("Consolas",8), anchor="w", padx=8, pady=2)
        self.status.pack(fill="x", side="bottom")

    # ════════════════════════════════════════════════════
    #  图像加载
    # ════════════════════════════════════════════════════
    def _open_image(self):
        path = filedialog.askopenfilename(
            title="选择 SEM 图像",
            filetypes=[("图像","*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("所有","*.*")])
        if not path:
            return
        self.image_path = path
        self.pil_orig   = Image.open(path).convert("RGB")
        self.zoom = 1.0
        self.after(60, self._fit_canvas)
        self._clear_all(confirm=False)
        self.status.config(
            text=f"已加载：{os.path.basename(path)}  "
                 f"({self.pil_orig.width}×{self.pil_orig.height} px)")

    def _fit_canvas(self):
        if not self.pil_orig:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2:
            return
        zx = cw / self.pil_orig.width
        zy = ch / self.pil_orig.height
        self.zoom  = min(zx, zy, 1.0)
        self.off_x = (cw - self.pil_orig.width  * self.zoom) / 2
        self.off_y = (ch - self.pil_orig.height * self.zoom) / 2
        self._full_redraw()

    # ════════════════════════════════════════════════════
    #  画布渲染
    # ════════════════════════════════════════════════════
    def _full_redraw(self):
        self.canvas.delete("all")
        if not self.pil_orig:
            self.canvas.create_text(400, 300,
                text="点击【打开图像】加载 SEM 图",
                fill="#4a6a8a", font=("Microsoft YaHei",14))
            return
        w = max(1, int(self.pil_orig.width  * self.zoom))
        h = max(1, int(self.pil_orig.height * self.zoom))
        resized = self.pil_orig.resize((w, h), Image.LANCZOS)
        self._tkimg = ImageTk.PhotoImage(resized)
        self.canvas.create_image(self.off_x, self.off_y, anchor="nw",
                                  image=self._tkimg, tags="bg")
        for rec in self.records:
            self._draw_one(rec)

    def _draw_one(self, rec):
        num   = rec["id"]
        tag   = f"r{num}"
        color = C_GREEN if rec.get("source") == "auto" else C_ORANGE
        self.canvas.delete(tag)

        if rec.get("source") == "auto":
            # 圆形标注
            cx, cy = rec["cx"], rec["cy"]
            r = rec["eq_diam"] / 2
            scx, scy = self._i2c(cx, cy)
            sr  = r * self.zoom
            self.canvas.create_oval(
                scx-sr, scy-sr, scx+sr, scy+sr,
                outline=color, width=1.5, tags=tag)
            self.canvas.create_oval(scx-2, scy-2, scx+2, scy+2,
                fill=color, outline="", tags=tag)
        else:
            # 线段标注（手动）
            cx0, cy0 = self._i2c(rec["x0"], rec["y0"])
            cx1, cy1 = self._i2c(rec["x1"], rec["y1"])
            self.canvas.create_line(cx0, cy0, cx1, cy1,
                fill=color, width=2, tags=tag)
            for sx, sy in [(cx0,cy0),(cx1,cy1)]:
                self.canvas.create_oval(sx-3,sy-3,sx+3,sy+3,
                    fill=color, outline="white", width=1, tags=tag)

        # 编号标签
        if rec.get("source") == "auto":
            lx, ly = self._i2c(rec["cx"], rec["cy"])
        else:
            lx = (self._i2c(rec["x0"],rec["y0"])[0] +
                  self._i2c(rec["x1"],rec["y1"])[0]) / 2
            ly = (self._i2c(rec["x0"],rec["y0"])[1] +
                  self._i2c(rec["x1"],rec["y1"])[1]) / 2
        lbl = f"#{num}"
        if rec.get("um") is not None:
            lbl += f" {rec['um']:.1f}"
        for ddx, ddy in [(-1,-1),(1,-1),(-1,1),(1,1)]:
            self.canvas.create_text(lx+ddx, ly-9+ddy, text=lbl,
                fill="black", font=("Consolas",7,"bold"), tags=tag)
        self.canvas.create_text(lx, ly-9, text=lbl,
            fill=color, font=("Consolas",7,"bold"), tags=tag)

    def _i2c(self, ix, iy):
        return ix*self.zoom + self.off_x, iy*self.zoom + self.off_y

    def _c2i(self, cx, cy):
        return (cx-self.off_x)/self.zoom, (cy-self.off_y)/self.zoom

    # ════════════════════════════════════════════════════
    #  鼠标事件
    # ════════════════════════════════════════════════════
    def _on_press(self, event):
        if not self.pil_orig:
            return
        self._dstart = (event.x, event.y)

    def _on_drag(self, event):
        if not self._dstart:
            return
        x0, y0 = self._dstart
        if self._rubber:
            self.canvas.delete(self._rubber)
        color = C_ORANGE if self.mode == self.MODE_SCALE else C_TEAL
        self._rubber = self.canvas.create_line(
            x0, y0, event.x, event.y,
            fill=color, width=2, dash=(5,3))
        px = math.hypot(event.x-x0, event.y-y0) / self.zoom
        um = f"  ≈ {px/self.scale_ratio:.2f} µm" if self.scale_ratio else ""
        self.status.config(text=f"绘制中：{px:.1f} px{um}")

    def _on_release(self, event):
        if not self._dstart:
            return
        if self._rubber:
            self.canvas.delete(self._rubber)
            self._rubber = None
        x0c, y0c = self._dstart
        x1c, y1c = event.x, event.y
        self._dstart = None
        if math.hypot(x1c-x0c, y1c-y0c) < 6:
            return
        x0i, y0i = self._c2i(x0c, y0c)
        x1i, y1i = self._c2i(x1c, y1c)
        px = math.hypot(x1i-x0i, y1i-y0i)
        if self.mode == self.MODE_SCALE:
            self._finish_calib(px)
        else:
            self._add_manual(px, x0i, y0i, x1i, y1i)

    def _pan_start(self, event):
        self._pan = (event.x, event.y, self.off_x, self.off_y)

    def _pan_move(self, event):
        if not self._pan:
            return
        sx, sy, ox, oy = self._pan
        self.off_x = ox + (event.x - sx)
        self.off_y = oy + (event.y - sy)
        self._full_redraw()

    def _zoom_evt(self, event):
        if not self.pil_orig:
            return
        f = 1.0
        if hasattr(event,"delta"):
            f = 1.12 if event.delta > 0 else 0.89
        elif event.num == 4:
            f = 1.12
        elif event.num == 5:
            f = 0.89
        mx, my = event.x, event.y
        ix = (mx - self.off_x) / self.zoom
        iy = (my - self.off_y) / self.zoom
        self.zoom = max(0.05, min(self.zoom * f, 30.0))
        self.off_x = mx - ix * self.zoom
        self.off_y = my - iy * self.zoom
        self._full_redraw()

    # ════════════════════════════════════════════════════
    #  比例尺校准
    # ════════════════════════════════════════════════════
    def _mode_scale(self):
        self.mode = self.MODE_SCALE
        self.lbl_mode.config(text="模式：比例尺校准")
        self.btn_sc.config(bg=C_TEAL)
        self.btn_ms.config(bg="#1b4f72")
        self.status.config(text="沿图像标尺拖拽线段，然后输入真实长度 (µm)")

    def _finish_calib(self, px):
        real = simpledialog.askfloat(
            "比例尺校准",
            f"线段长度：{px:.1f} px\n对应真实长度（µm）：",
            minvalue=0.01, maxvalue=1e6, parent=self)
        if real is None:
            return
        self.scale_ratio = px / real
        self.lbl_scale.config(
            text=f"  比例尺：{self.scale_ratio:.3f} px/µm  "
                 f"({real:.1f} µm = {px:.0f} px)")
        # 更新已有记录的 µm 值
        for rec in self.records:
            px_val = rec.get("px") or rec.get("eq_diam")
            rec["um"] = px_val / self.scale_ratio if px_val else None
        self._rebuild_tree()
        self._refresh_stats()
        messagebox.showinfo("校准成功",
            f"{px:.0f} px = {real:.1f} µm\n({self.scale_ratio:.3f} px/µm)",
            parent=self)
        self._mode_measure()

    # ════════════════════════════════════════════════════
    #  手动测量
    # ════════════════════════════════════════════════════
    def _mode_measure(self):
        self.mode = self.MODE_MEASURE
        self.lbl_mode.config(text="模式：手动测量")
        self.btn_ms.config(bg=C_TEAL)
        self.btn_sc.config(bg="#1b4f72")
        self.status.config(text="拖拽画直径线段；Delete 删除选中")

    def _add_manual(self, px, x0, y0, x1, y1):
        um = px / self.scale_ratio if self.scale_ratio else None
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        rec = dict(id=self._next_id, px=px, um=um,
                   eq_diam=px, cx=cx, cy=cy,
                   circularity=None,
                   x0=x0, y0=y0, x1=x1, y1=y1,
                   source="manual")
        self._next_id += 1
        self.records.append(rec)
        self._draw_one(rec)
        um_str = f"{um:.3f}" if um is not None else "—"
        self.tree.insert("", "end", iid=str(rec["id"]),
            values=(rec["id"], "手动", um_str, "—"))
        self.tree.see(str(rec["id"]))
        self._refresh_stats()
        self.status.config(
            text=f"✅ #{rec['id']} 手动  {px:.1f}px"
                 + (f" = {um:.3f}µm" if um else ""))

    # ════════════════════════════════════════════════════
    #  自动分析对话框
    # ════════════════════════════════════════════════════
    def _open_auto_dialog(self):
        if not self.pil_orig:
            messagebox.showwarning("请先打开图像", parent=self)
            return
        AutoDialog(self, self.pil_orig, self._apply_auto_results)

    def _apply_auto_results(self, particle_list):
        """回调：接收自动检测结果，加入记录"""
        added = 0
        for p in particle_list:
            px_d = p["eq_diam"]
            um = px_d / self.scale_ratio if self.scale_ratio else None
            rec = dict(
                id=self._next_id,
                px=px_d, um=um,
                eq_diam=px_d,
                cx=p["cx"], cy=p["cy"],
                circularity=p["circularity"],
                source="auto"
            )
            self._next_id += 1
            self.records.append(rec)
            added += 1
        self._rebuild_tree()
        self._full_redraw()
        self._refresh_stats()
        self.status.config(text=f"✅ 自动检测完成：{added} 颗颗粒")

    # ════════════════════════════════════════════════════
    #  记录管理
    # ════════════════════════════════════════════════════
    def _delete_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        rec_id = int(sel[0])
        self.records = [r for r in self.records if r["id"] != rec_id]
        self.canvas.delete(f"r{rec_id}")
        self.tree.delete(str(rec_id))
        self._refresh_stats()

    def _on_tree_select(self, event):
        sel = self.tree.selection()
        if not sel:
            return
        rec_id = int(sel[0])
        for rec in self.records:
            if rec["id"] == rec_id:
                if rec.get("source") == "auto":
                    sx, sy = self._i2c(rec["cx"], rec["cy"])
                else:
                    sx = (self._i2c(rec["x0"],rec["y0"])[0] +
                          self._i2c(rec["x1"],rec["y1"])[0]) / 2
                    sy = (self._i2c(rec["x0"],rec["y0"])[1] +
                          self._i2c(rec["x1"],rec["y1"])[1]) / 2
                tag = "hl"
                self.canvas.delete(tag)
                r = (rec.get("eq_diam", 20)/2) * self.zoom + 4
                self.canvas.create_oval(sx-r, sy-r, sx+r, sy+r,
                    outline="white", width=3, tags=tag)
                self.after(500, lambda: self.canvas.delete("hl"))
                break

    def _rebuild_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for rec in self.records:
            src = "自动" if rec.get("source")=="auto" else "手动"
            um_str = f"{rec['um']:.3f}" if rec.get("um") is not None else "—"
            circ = f"{rec['circularity']:.2f}" if rec.get("circularity") else "—"
            self.tree.insert("", "end", iid=str(rec["id"]),
                values=(rec["id"], src, um_str, circ))

    def _clear_all(self, confirm=True):
        if confirm and self.records:
            if not messagebox.askyesno("确认", "清除所有测量数据？", parent=self):
                return
        self.records.clear()
        self._next_id = 1
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._refresh_stats()
        self._full_redraw()

    def _refresh_stats(self):
        n = len(self.records)
        self.lbl_count.config(text=f"已测：{n} 颗")
        ums = [r["um"] for r in self.records if r.get("um") is not None]
        if not ums:
            self.lbl_stats.config(text="")
            return
        arr = np.array(ums)
        self.lbl_stats.config(text=(
            f"N={n}  均值={arr.mean():.2f}µm\n"
            f"D10={np.percentile(arr,10):.2f}  "
            f"D50={np.percentile(arr,50):.2f}  "
            f"D90={np.percentile(arr,90):.2f}"
        ))

    # ════════════════════════════════════════════════════
    #  报告生成
    # ════════════════════════════════════════════════════
    def _generate_report(self):
        if not self.records:
            messagebox.showwarning("无数据", parent=self)
            return
        ums = [r["um"] for r in self.records if r.get("um") is not None]
        pxs = [r.get("eq_diam", r.get("px",0)) for r in self.records]
        use_um = bool(ums)
        arr  = np.array(ums if use_um else pxs)
        unit = "µm" if use_um else "px"
        n    = len(arr)

        dlg = IntervalDialog(self, arr.min(), arr.max(), unit)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        edges = dlg.result

        d10 = np.percentile(arr, 10)
        d50 = np.percentile(arr, 50)
        d90 = np.percentile(arr, 90)
        mu  = arr.mean(); sd = arr.std()
        cv  = sd/mu*100 if mu else 0
        span = (d90-d10)/d50 if d50 else 0

        intervals = []
        for i in range(len(edges)-1):
            lo, hi = edges[i], edges[i+1]
            if i < len(edges)-2:
                mask = (arr >= lo) & (arr < hi)
            else:
                mask = (arr >= lo) & (arr <= hi)
            cnt = int(mask.sum())
            intervals.append((lo, hi, cnt, cnt/n*100))

        annot = self._make_annot_thumb()

        # ── 图表布局 ──────────────────────────────────
        fig = plt.figure(figsize=(17, 12), facecolor=C_BG)
        gs  = fig.add_gridspec(3, 3,
            height_ratios=[2.0,1.6,1.7],
            hspace=0.44, wspace=0.38,
            left=0.05, right=0.97,
            top=0.93, bottom=0.04)

        # 标注图
        ax_img = fig.add_subplot(gs[0,:])
        ax_img.imshow(np.array(annot))
        auto_n   = sum(1 for r in self.records if r.get("source")=="auto")
        manual_n = n - auto_n
        ax_img.set_title(
            f"SEM 测量标注  (自动:{auto_n}颗  手动:{manual_n}颗  合计:{n}颗)",
            color="white", fontsize=11, pad=6)
        ax_img.axis("off")

        # 直方图
        ax_h = fig.add_subplot(gs[1,0:2])
        _plot_hist(ax_h, arr, edges, intervals, unit, mu, sd, d50)

        # KPI
        ax_k = fig.add_subplot(gs[1,2])
        _plot_kpi(ax_k, arr, n, unit, d10, d50, d90, mu, sd, cv, span,
                  auto_n, manual_n)

        # 区间表
        ax_t = fig.add_subplot(gs[2,:])
        _plot_table(ax_t, intervals, unit, n)

        ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M")
        fn = os.path.basename(self.image_path) if self.image_path else ""
        fig.suptitle(f"SEM 颗粒粒径分析报告  ·  {fn}  ·  {ts}",
            color="white", fontsize=12, fontweight="bold", y=0.975)

        save_dir = (os.path.dirname(self.image_path)
                    if self.image_path else os.path.expanduser("~"))
        ts2 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = filedialog.asksaveasfilename(
            title="保存报告", parent=self,
            initialfile=f"SEM粒径报告_{ts2}.pdf",
            initialdir=save_dir, defaultextension=".pdf",
            filetypes=[("PDF","*.pdf"),("PNG","*.png")])
        if not out:
            plt.close(fig); return
        fig.savefig(out, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        messagebox.showinfo("完成", f"报告已保存：\n{out}", parent=self)
        self.status.config(text=f"✅ 报告已保存：{out}")

    def _make_annot_thumb(self):
        img = self.pil_orig.copy()
        draw = ImageDraw.Draw(img)
        for rec in self.records:
            num = rec["id"]
            color = (39,174,96) if rec.get("source")=="auto" else (230,126,34)
            if rec.get("source") == "auto":
                cx, cy = int(rec["cx"]), int(rec["cy"])
                r = int(rec["eq_diam"]/2)
                draw.ellipse([cx-r,cy-r,cx+r,cy+r],
                             outline=color, width=2)
                draw.ellipse([cx-2,cy-2,cx+2,cy+2], fill=color)
            else:
                x0,y0,x1,y1 = (int(rec["x0"]),int(rec["y0"]),
                                int(rec["x1"]),int(rec["y1"]))
                draw.line([(x0,y0),(x1,y1)], fill=color, width=2)
                for px2,py2 in [(x0,y0),(x1,y1)]:
                    draw.ellipse([px2-4,py2-4,px2+4,py2+4],
                                 fill=color, outline=(255,255,255))
            cx2 = cx if rec.get("source")=="auto" else (int(rec["x0"])+int(rec["x1"]))//2
            cy2 = cy if rec.get("source")=="auto" else (int(rec["y0"])+int(rec["y1"]))//2
            lbl = f"#{num}"
            for ddx,ddy in [(-1,-1),(1,-1),(-1,1),(1,1)]:
                draw.text((cx2+ddx, cy2-12+ddy), lbl, fill=(0,0,0))
            draw.text((cx2, cy2-12), lbl, fill=color)
        return img


# ════════════════════════════════════════════════════════════════════
#  自动分析对话框
# ════════════════════════════════════════════════════════════════════
class AutoDialog(tk.Toplevel):
    def __init__(self, parent, pil_img, callback):
        super().__init__(parent)
        self.title("🔬 自动颗粒分析")
        self.configure(bg=C_BG)
        self.geometry("980x700")
        self.grab_set()
        self.pil_img  = pil_img
        self.callback = callback
        self._results = []
        self._debug   = {}
        self._tkimg_preview = None
        self._build()
        self.geometry("+%d+%d" % (parent.winfo_x()+80, parent.winfo_y()+40))
        self._run_analysis()   # 初始预览

    def _build(self):
        # 左：预览画布
        left = tk.Frame(self, bg=C_DARK)
        left.pack(side="left", fill="both", expand=True)

        self.prev_canvas = tk.Canvas(left, bg="#111", highlightthickness=0)
        self.prev_canvas.pack(fill="both", expand=True, padx=4, pady=4)

        # 中间/右：参数面板
        right = tk.Frame(self, bg=C_PANEL, width=260)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="⚙️ 分析参数", bg=C_PANEL, fg=C_WHITE,
                 font=("Microsoft YaHei",11,"bold"), pady=8).pack(fill="x")

        def row(parent, label, var, from_, to_, res, row_n):
            tk.Label(parent, text=label, bg=C_PANEL, fg=C_GRAY,
                     font=("Microsoft YaHei",9), anchor="w").pack(
                fill="x", padx=12, pady=(6,0))
            f = tk.Frame(parent, bg=C_PANEL)
            f.pack(fill="x", padx=12)
            s = tk.Scale(f, variable=var, from_=from_, to=to_,
                         resolution=res, orient="horizontal",
                         bg=C_PANEL, fg=C_WHITE, troughcolor=C_DARK,
                         highlightthickness=0, sliderlength=16,
                         command=lambda v: None)
            s.pack(side="left", fill="x", expand=True)
            return s

        # 参数变量
        self.v_clahe   = tk.DoubleVar(value=2.5)
        self.v_dist    = tk.DoubleVar(value=0.45)
        self.v_minarea = tk.IntVar(value=150)
        self.v_maxarea = tk.IntVar(value=12000)
        self.v_circ    = tk.DoubleVar(value=0.50)

        row(right, "CLAHE 对比度增强", self.v_clahe,   1.0, 5.0,  0.1, 0)
        row(right, "距离变换阈值(%)", self.v_dist,    0.25, 0.75, 0.05, 1)
        row(right, "最小面积 (px²)",  self.v_minarea,  50, 500,   10,  2)
        row(right, "最大面积 (px²)",  self.v_maxarea, 2000,25000, 500, 3)
        row(right, "最低圆度",        self.v_circ,   0.30, 0.90, 0.05, 4)

        # 预览模式切换
        tk.Label(right, text="预览层", bg=C_PANEL, fg=C_GRAY,
                 font=("Microsoft YaHei",9), anchor="w").pack(
            fill="x", padx=12, pady=(10,0))
        self.preview_mode = tk.StringVar(value="result")
        modes = [("结果标注","result"),("Otsu二值","otsu"),
                 ("距离变换","dist"),("前景种子","fg")]
        for txt, val in modes:
            tk.Radiobutton(right, text=txt, variable=self.preview_mode,
                value=val, bg=C_PANEL, fg=C_WHITE, selectcolor=C_DARK,
                activebackground=C_PANEL, font=("Microsoft YaHei",8),
                command=self._update_preview).pack(anchor="w", padx=20)

        self.lbl_result = tk.Label(right, text="检测中…",
            bg=C_PANEL, fg=C_TEAL, font=("Microsoft YaHei",10,"bold"),
            wraplength=220)
        self.lbl_result.pack(padx=12, pady=10)

        # 进度条
        self.progress = ttk.Progressbar(right, mode="indeterminate", length=220)
        self.progress.pack(padx=12)

        # 重新分析
        tk.Button(right, text="🔄 重新分析", command=self._run_analysis,
            bg="#1a4b6e", fg=C_WHITE, relief="flat",
            font=("Microsoft YaHei",10), padx=10, pady=4,
            cursor="hand2").pack(pady=(10,4), padx=12, fill="x")

        # 确认/取消
        btns = tk.Frame(right, bg=C_PANEL)
        btns.pack(side="bottom", pady=12, fill="x", padx=12)
        tk.Button(btns, text="✅ 确认导入", command=self._confirm,
            bg=C_GREEN, fg=C_WHITE, relief="flat",
            font=("Microsoft YaHei",10), padx=10, pady=5,
            cursor="hand2").pack(fill="x", pady=(0,4))
        tk.Button(btns, text="取消", command=self.destroy,
            bg="#555", fg=C_WHITE, relief="flat",
            font=("Microsoft YaHei",10), padx=10, pady=4,
            cursor="hand2").pack(fill="x")

    def _run_analysis(self):
        self.progress.start(10)
        self.lbl_result.config(text="分析中，请稍候…")

        def worker():
            try:
                results, debug = auto_detect_particles(
                    self.pil_img,
                    clahe_clip       = self.v_clahe.get(),
                    dist_thresh_pct  = self.v_dist.get(),
                    min_area         = self.v_minarea.get(),
                    max_area         = self.v_maxarea.get(),
                    min_circularity  = self.v_circ.get(),
                )
                self._results = results
                self._debug   = debug
                self.after(0, self._analysis_done)
            except Exception as e:
                self.after(0, lambda: self.lbl_result.config(
                    text=f"错误：{e}", fg=C_RED))

        threading.Thread(target=worker, daemon=True).start()

    def _analysis_done(self):
        self.progress.stop()
        n = len(self._results)
        self.lbl_result.config(
            text=f"检测到：{n} 颗颗粒", fg=C_TEAL)
        self._update_preview()

    def _update_preview(self):
        if not self._results and not self._debug:
            return
        mode = self.preview_mode.get()
        if mode == "result":
            vis = np.array(self.pil_img.convert("RGB"))
            for p in self._results:
                cx, cy = int(p["cx"]), int(p["cy"])
                r = int(p["eq_diam"]/2)
                cv2.circle(vis, (cx,cy), r, (23,165,137), 2)
                cv2.circle(vis, (cx,cy), 2, (255,200,0), -1)
            pil_vis = Image.fromarray(vis)
        elif mode == "otsu":
            pil_vis = Image.fromarray(self._debug["otsu"]).convert("RGB")
        elif mode == "dist":
            d = self._debug["dist"]
            d_norm = cv2.normalize(d, None, 0, 255,
                                   cv2.NORM_MINMAX).astype(np.uint8)
            pil_vis = Image.fromarray(
                cv2.applyColorMap(d_norm, cv2.COLORMAP_HOT)).convert("RGB")
        else:  # fg
            pil_vis = Image.fromarray(self._debug["sure_fg"]).convert("RGB")

        cw = self.prev_canvas.winfo_width()  or 700
        ch = self.prev_canvas.winfo_height() or 580
        pil_vis.thumbnail((cw, ch), Image.LANCZOS)
        self._tkimg_preview = ImageTk.PhotoImage(pil_vis)
        self.prev_canvas.delete("all")
        self.prev_canvas.create_image(cw//2, ch//2, anchor="center",
                                       image=self._tkimg_preview)

    def _confirm(self):
        if not self._results:
            messagebox.showwarning("无结果", "没有检测到颗粒", parent=self)
            return
        self.callback(self._results)
        self.destroy()


# ════════════════════════════════════════════════════════════════════
#  区间设置对话框（与 v2 相同）
# ════════════════════════════════════════════════════════════════════
class IntervalDialog(tk.Toplevel):
    def __init__(self, parent, vmin, vmax, unit):
        super().__init__(parent)
        self.title("设置粒径区间")
        self.configure(bg=C_BG)
        self.resizable(False, False)
        self.grab_set()
        self.result = None
        self._build(vmin, vmax, unit)
        self.geometry("+%d+%d" % (parent.winfo_x()+220, parent.winfo_y()+160))

    def _build(self, vmin, vmax, unit):
        pad = dict(padx=14, pady=5)
        tk.Label(self, text="粒径区间划分", bg=C_BG, fg=C_WHITE,
                 font=("Microsoft YaHei",11,"bold")).pack(**pad)
        tk.Label(self,
            text=f"数据范围：{vmin:.3f} ~ {vmax:.3f} {unit}",
            bg=C_BG, fg=C_GRAY, font=("Consolas",9)).pack()

        self.method = tk.StringVar(value="auto")
        fm2 = tk.Frame(self, bg=C_BG); fm2.pack(pady=(8,2))
        for txt, val in [("等距自动划分","auto"),("手动输入边界","manual")]:
            tk.Radiobutton(fm2, text=txt, variable=self.method, value=val,
                bg=C_BG, fg=C_WHITE, selectcolor=C_PANEL,
                activebackground=C_BG,
                command=self._toggle).pack(side="left", padx=8)

        self.f_auto = tk.Frame(self, bg=C_BG)
        self.f_auto.pack(fill="x", **pad)
        for r, (lbl, attr, default) in enumerate([
            ("区间数量", "spin_n", "5"),
            (f"起始值 ({unit})", "ent_s", f"{vmin:.2f}"),
            (f"结束值 ({unit})", "ent_e", f"{vmax:.2f}"),
        ]):
            tk.Label(self.f_auto, text=lbl+"：", bg=C_BG, fg=C_WHITE,
                     font=("Microsoft YaHei",9)).grid(row=r,column=0,sticky="w",pady=3)
            if attr == "spin_n":
                w = tk.Spinbox(self.f_auto, from_=2, to=20, width=6,
                    bg=C_PANEL, fg=C_WHITE, insertbackground="white",
                    font=("Consolas",10), buttonbackground=C_PANEL)
                w.delete(0,"end"); w.insert(0,default)
            else:
                w = tk.Entry(self.f_auto, width=12, bg=C_PANEL, fg=C_WHITE,
                    insertbackground="white", font=("Consolas",10))
                w.insert(0,default)
            w.grid(row=r,column=1,padx=8,sticky="w")
            setattr(self, attr, w)

        self.f_manual = tk.Frame(self, bg=C_BG)
        tk.Label(self.f_manual,
            text=f"输入边界（逗号分隔，含首尾）\n例：5, 7, 9, 11, 13",
            bg=C_BG, fg=C_GRAY, font=("Microsoft YaHei",8),
            justify="left").pack(anchor="w", padx=14)
        self.ent_m = tk.Entry(self.f_manual, width=38, bg=C_PANEL, fg=C_WHITE,
            insertbackground="white", font=("Consolas",10))
        step = (vmax-vmin)/5
        self.ent_m.insert(0, ", ".join(f"{vmin+i*step:.2f}" for i in range(6)))
        self.ent_m.pack(padx=14, pady=4)

        bf = tk.Frame(self, bg=C_BG); bf.pack(pady=10)
        tk.Button(bf, text="确认", command=self._confirm,
            bg=C_TEAL, fg="white", relief="flat",
            font=("Microsoft YaHei",10), padx=20, pady=4,
            cursor="hand2").pack(side="left", padx=8)
        tk.Button(bf, text="取消", command=self.destroy,
            bg="#555", fg="white", relief="flat",
            font=("Microsoft YaHei",10), padx=20, pady=4,
            cursor="hand2").pack(side="left", padx=8)

    def _toggle(self):
        if self.method.get() == "auto":
            self.f_manual.pack_forget()
            self.f_auto.pack(fill="x", padx=14, pady=5)
        else:
            self.f_auto.pack_forget()
            self.f_manual.pack(fill="x")

    def _confirm(self):
        try:
            if self.method.get() == "auto":
                nb = int(self.spin_n.get())
                s  = float(self.ent_s.get())
                e  = float(self.ent_e.get())
                if s >= e:
                    raise ValueError("起始值必须小于结束值")
                edges = list(np.linspace(s, e, nb+1))
            else:
                edges = sorted([float(x.strip())
                    for x in self.ent_m.get().split(",") if x.strip()])
                if len(edges) < 2:
                    raise ValueError("至少需要2个边界值")
        except ValueError as ex:
            messagebox.showerror("输入错误", str(ex), parent=self)
            return
        self.result = edges
        self.destroy()


# ════════════════════════════════════════════════════════════════════
#  报告图表函数
# ════════════════════════════════════════════════════════════════════
def _plot_hist(ax, arr, edges, intervals, unit, mu, sd, d50):
    ax.set_facecolor(C_PANEL)
    for sp in ax.spines.values(): sp.set_color("#2a4060")
    ax.tick_params(colors="white", labelsize=8)
    ax.set_xlabel(f"粒径 ({unit})", color="white", fontsize=9)
    ax.set_ylabel("颗粒数", color="white", fontsize=9)
    ax.set_title("粒径分布直方图（区间着色）", color="white", fontsize=10)

    n_arr, bins_e, patches_list = ax.hist(arr, bins=edges,
        color=C_TEAL, edgecolor=C_BG, alpha=0.85)
    for i, patch in enumerate(patches_list):
        patch.set_facecolor(INTERVAL_COLORS[i % len(INTERVAL_COLORS)])

    if len(arr) >= 3:
        xfit = np.linspace(arr.min(), arr.max(), 300)
        yfit = stats.norm.pdf(xfit, mu, sd) * len(arr) * (bins_e[1]-bins_e[0])
        ax.plot(xfit, yfit, color=C_YELLOW, lw=2,
                label=f"正态拟合  μ={mu:.2f}  σ={sd:.2f}")
        ax.legend(facecolor=C_DARK, edgecolor=C_TEAL,
                  labelcolor="white", fontsize=8)
    ax.axvline(d50, color=C_ORANGE, lw=1.5, linestyle="--")
    ymax = ax.get_ylim()[1]
    ax.text(d50, ymax*0.94, f" D50={d50:.2f}", color=C_ORANGE,
            fontsize=8, va="top")


def _plot_kpi(ax, arr, n, unit, d10, d50, d90, mu, sd, cv, span,
              auto_n, manual_n):
    ax.set_facecolor(C_PANEL)
    ax.axis("off")
    for sp in ax.spines.values(): sp.set_color("#2a4060")
    ax.set_title("统计指标", color="white", fontsize=10)
    rows = [
        ("颗粒总数 N",   str(n),                    C_TEAL),
        ("  自动检测",   str(auto_n),                C_GREEN),
        ("  手动测量",   str(manual_n),              C_ORANGE),
        ("最小值",       f"{arr.min():.3f} {unit}",  C_GRAY),
        ("最大值",       f"{arr.max():.3f} {unit}",  C_GRAY),
        ("平均值",       f"{mu:.3f} {unit}",         C_WHITE),
        ("标准差 SD",    f"{sd:.3f} {unit}",         C_GRAY),
        ("变异系数 CV",  f"{cv:.1f} %",              C_YELLOW),
        ("D10",          f"{d10:.3f} {unit}",        "#5dade2"),
        ("D50",          f"{d50:.3f} {unit}",        C_ORANGE),
        ("D90",          f"{d90:.3f} {unit}",        "#ec7063"),
        ("Span",         f"{span:.3f}",              C_GRAY),
    ]
    y = 0.96
    for label, val, color in rows:
        ax.text(0.04, y, label+":", transform=ax.transAxes,
            color=C_GRAY, fontsize=8.5, va="top")
        ax.text(0.60, y, val, transform=ax.transAxes,
            color=color, fontsize=8.5, va="top", fontweight="bold")
        y -= 0.075


def _plot_table(ax, intervals, unit, n_total):
    ax.set_facecolor(C_BG); ax.axis("off")
    ax.set_title("粒径区间汇总", color="white", fontsize=10, pad=4)
    col_labels = ["区间", f"下限({unit})", f"上限({unit})",
                  "颗粒数", "占比(%)", "累计(%)"]
    col_w = [0.07, 0.13, 0.13, 0.10, 0.12, 0.12]
    header_y = 0.88

    ax.add_patch(mpatches.FancyBboxPatch(
        (0.01, header_y-0.10), 0.98, 0.14,
        boxstyle="round,pad=0.005",
        facecolor="#0d3b55", edgecolor=C_TEAL, linewidth=0.8,
        transform=ax.transAxes, clip_on=False))
    x = 0.02
    for lbl, w in zip(col_labels, col_w):
        ax.text(x+w/2, header_y, lbl, transform=ax.transAxes,
            color=C_TEAL, fontsize=8.5, fontweight="bold",
            ha="center", va="center")
        x += w

    cumsum = 0.0
    row_h  = 0.115
    for i, (lo, hi, cnt, pct) in enumerate(intervals):
        cumsum += pct
        ry = header_y - 0.14 - i*row_h
        chx = INTERVAL_COLORS[i % len(INTERVAL_COLORS)]

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.01, ry-row_h*0.55), 0.98, row_h*0.9,
            boxstyle="square,pad=0",
            facecolor=C_PANEL if i%2==0 else "#1d3248",
            edgecolor="#1a3045", linewidth=0.4,
            transform=ax.transAxes, clip_on=False))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.015, ry-row_h*0.38), 0.03, row_h*0.65,
            boxstyle="round,pad=0.005",
            facecolor=chx, edgecolor="none",
            transform=ax.transAxes, clip_on=False))

        bx, bmx = 0.59, 0.36
        ax.add_patch(mpatches.Rectangle(
            (bx, ry-row_h*0.25), bmx, row_h*0.5,
            facecolor="#0a1a28", edgecolor="#1a3045",
            transform=ax.transAxes, clip_on=False))
        ax.add_patch(mpatches.Rectangle(
            (bx, ry-row_h*0.25), bmx*pct/100, row_h*0.5,
            facecolor=chx, alpha=0.75,
            transform=ax.transAxes, clip_on=False))

        data = [f"区间{i+1}", f"{lo:.2f}", f"{hi:.2f}",
                str(cnt), f"{pct:.1f}", f"{cumsum:.1f}"]
        xp = 0.02
        for j, (val, w) in enumerate(zip(data, col_w)):
            fc = chx if j==0 else C_WHITE
            fw = "bold" if j in (0,3) else "normal"
            ax.text(xp+w/2+(0.035 if j==0 else 0), ry, val,
                transform=ax.transAxes,
                color=fc, fontsize=8.5, ha="center", va="center",
                fontweight=fw)
            xp += w

    # 合计行
    ty = header_y - 0.14 - len(intervals)*row_h - 0.02
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.01, ty-row_h*0.55), 0.98, row_h*0.9,
        boxstyle="square,pad=0",
        facecolor="#0d3b55", edgecolor=C_TEAL, linewidth=0.6,
        transform=ax.transAxes, clip_on=False))
    ax.text(0.12, ty, "合  计", transform=ax.transAxes,
        color=C_TEAL, fontsize=9, ha="center", va="center", fontweight="bold")
    ax.text(0.35, ty, str(n_total), transform=ax.transAxes,
        color=C_WHITE, fontsize=9, ha="center", va="center", fontweight="bold")
    ax.text(0.48, ty, "100.0", transform=ax.transAxes,
        color=C_WHITE, fontsize=9, ha="center", va="center", fontweight="bold")


# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = SEMTool()
    app.mainloop()
