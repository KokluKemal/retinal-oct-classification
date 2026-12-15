"""Simple desktop demo for the OCTMNIST classifier (offline, CPU).

Usage:  python demo_gui.py
Click a sample scan (or "Open image...") to classify it with the selected saved model.
Uses only tkinter (bundled with Python) and the packages in requirements.txt.
"""
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from oct import CLASSES, ROOT, load_ckpt, preprocess

SAMPLES = ROOT / 'results' / 'samples'
MODELS = {  # display name -> run folder
    'Plain CNN (baseline)': 'baseline',
    'Residual 12-conv': 'residual',
    'ResNet-18 (ImageNet)': 'resnet18',
    'MobileNetV2 (ImageNet)': 'mobilenet_v2',
    'EfficientNet-B0 (ImageNet)': 'efficientnet_b0',
}
COLORS = {'CNV': '#C55A11', 'DME': '#2E75B6', 'Drusen': '#7F6000', 'Normal': '#2E7D32'}
NAVY, GREY, BG = '#1F4E79', '#595959', '#FFFFFF'
DEVICE = torch.device('cpu')
torch.set_num_threads(min(torch.get_num_threads(), 4))

_cache = {}


def get_model(run):
    if run not in _cache:
        _cache[run] = load_ckpt(ROOT / 'runs' / run / 'best.pt', DEVICE)
    return _cache[run]


def prepare(path, size):
    """Same steps as demo.py: gray, centre square crop, resize to the model's input size."""
    with Image.open(path) as image:
        img = image.convert('L')
        w, h = img.size
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
        if img.size != (size, size):
            img = img.resize((size, size), Image.Resampling.BILINEAR)
        return np.array(img, copy=True)


def classify(path, run):
    net, ckpt = get_model(run)
    c = ckpt['config']
    x = torch.from_numpy(prepare(path, c['size'])).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.inference_mode():
        p = net(preprocess(x, c['family'], c['stats'], DEVICE)).softmax(1)[0].tolist()
    return p, (time.perf_counter() - t0) * 1000


def true_label(path):
    """Sample files are named test_<index>_<class>.png; other images have no known label."""
    stem = Path(path).stem.split('_')
    return stem[-1] if len(stem) >= 3 and stem[-1] in CLASSES else None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Retinal OCT classifier — CS4011 demo')
        self.configure(bg=BG)
        self.geometry('1240x640')
        self.minsize(1150, 600)
        self.current = None
        self._thumbs = []

        tk.Label(self, text='Retinal OCT Classification', font=('Arial', 24, 'bold'), fg=NAVY, bg=BG).grid(
            row=0, column=0, columnspan=3, sticky='w', padx=24, pady=(18, 0))
        tk.Label(self, text='Click a test scan the model has never seen. Runs offline on the CPU.',
                 font=('Arial', 13), fg=GREY, bg=BG).grid(row=1, column=0, columnspan=3, sticky='w', padx=24, pady=(0, 12))

        # left: samples + controls
        left = tk.Frame(self, bg=BG)
        left.grid(row=2, column=0, sticky='nw', padx=(24, 12))
        tk.Label(left, text='Model', font=('Arial', 13, 'bold'), fg=NAVY, bg=BG).pack(anchor='w')
        default = json.loads((ROOT / 'results' / 'summary.json').read_text()).get('demo_model', 'baseline')
        self.model_var = tk.StringVar(value=next(k for k, v in MODELS.items() if v == default))
        box = ttk.Combobox(left, textvariable=self.model_var, values=list(MODELS), state='readonly',
                           font=('Arial', 12), width=26)
        box.pack(anchor='w', pady=(2, 14))
        box.bind('<<ComboboxSelected>>', lambda e: self.run())
        tk.Label(left, text='Test scans', font=('Arial', 13, 'bold'), fg=NAVY, bg=BG).pack(anchor='w')
        grid = tk.Frame(left, bg=BG)
        grid.pack(anchor='w', pady=(4, 10))
        files = sorted(SAMPLES.glob('*.png'), key=lambda p: (CLASSES.index(true_label(p)) if true_label(p) else 9, p.name))
        if not files:
            files = [ROOT / 'results' / 'oct_test_0000.png']
        for i, f in enumerate(files):
            thumb = ImageTk.PhotoImage(Image.open(f).convert('L').resize((74, 74), Image.Resampling.BILINEAR))
            self._thumbs.append(thumb)
            lab = true_label(f) or '?'
            b = tk.Button(grid, image=thumb, text=lab, compound='top', font=('Arial', 10), bg=BG,
                          relief='groove', command=lambda f=f: self.select(f))
            b.grid(row=i // 4, column=i % 4, padx=3, pady=3)
        tk.Button(left, text='Open image…', font=('Arial', 12), command=self.open_file).pack(anchor='w', pady=(4, 0))

        # middle: large image
        self.img_label = tk.Label(self, bg='#F2F2F2', width=360, height=360)
        self.img_label.grid(row=2, column=1, sticky='n', padx=12)
        self.file_label = tk.Label(self, text='', font=('Arial', 11), fg=GREY, bg=BG)
        self.file_label.grid(row=3, column=1, sticky='n')

        # right: result
        right = tk.Frame(self, bg=BG)
        right.grid(row=2, column=2, sticky='nw', padx=(12, 24))
        tk.Label(right, text='Prediction', font=('Arial', 13, 'bold'), fg=GREY, bg=BG).pack(anchor='w')
        self.pred = tk.Label(right, text='—', font=('Arial', 40, 'bold'), fg=NAVY, bg=BG)
        self.pred.pack(anchor='w')
        self.truth = tk.Label(right, text='', font=('Arial', 15), fg=GREY, bg=BG)
        self.truth.pack(anchor='w', pady=(0, 14))
        self.bars = tk.Canvas(right, width=380, height=200, bg=BG, highlightthickness=0)
        self.bars.pack(anchor='w')
        self.info = tk.Label(right, text='', font=('Arial', 11), fg=GREY, bg=BG)
        self.info.pack(anchor='w', pady=(10, 0))

        tk.Label(self, text='Coursework demo only — softmax scores are not calibrated clinical probabilities.',
                 font=('Arial', 10), fg=GREY, bg=BG).grid(row=4, column=0, columnspan=3, sticky='w', padx=24, pady=(10, 12))
        self.columnconfigure(2, weight=1)
        self.draw_bars([0, 0, 0, 0])
        self.select(files[0])

    def open_file(self):
        f = filedialog.askopenfilename(title='Choose an OCT image',
                                       filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('All files', '*.*')])
        if f:
            self.select(Path(f))

    def select(self, path):
        self.current = Path(path)
        big = Image.open(self.current).convert('L').resize((360, 360), Image.Resampling.BILINEAR)
        self._big = ImageTk.PhotoImage(big)
        self.img_label.configure(image=self._big, width=360, height=360)
        self.file_label.configure(text=self.current.name)
        self.run()

    def run(self):
        if self.current is None:
            return
        self.pred.configure(text='…')
        self.update_idletasks()
        try:
            probs, ms = classify(self.current, MODELS[self.model_var.get()])
        except Exception as e:  # keep the window alive during a live demo
            self.pred.configure(text='Error', fg='#C00000')
            self.info.configure(text=str(e)[:120])
            return
        k = int(np.argmax(probs))
        label = CLASSES[k]
        self.pred.configure(text=label, fg=COLORS[label])
        t = true_label(self.current)
        if t is None:
            self.truth.configure(text='True label: unknown', fg=GREY)
        elif t == label:
            self.truth.configure(text=f'True label: {t}  ✓ correct', fg='#2E7D32')
        else:
            self.truth.configure(text=f'True label: {t}  ✗ wrong', fg='#C00000')
        self.draw_bars(probs, k)
        self.info.configure(text=f'{self.model_var.get()}  ·  {ms:.1f} ms on CPU')

    def draw_bars(self, probs, best=None):
        c = self.bars
        c.delete('all')
        for i, (name, p) in enumerate(zip(CLASSES, probs)):
            y = 10 + i * 46
            c.create_text(0, y + 14, text=name, anchor='w', font=('Arial', 14, 'bold' if i == best else 'normal'), fill='#262626')
            c.create_rectangle(90, y + 2, 270, y + 26, fill='#F2F2F2', outline='')
            c.create_rectangle(90, y + 2, 90 + 180 * p, y + 26, fill=COLORS[name] if i == best else '#BFBFBF', outline='')
            c.create_text(282, y + 14, text=f'{100 * p:.1f}%', anchor='w', font=('Arial', 13), fill='#262626')


if __name__ == '__main__':
    App().mainloop()
