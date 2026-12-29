"""Synthetic kifu text lines for training sekirei-ocr. Every label is random text
from the move grammar below; no game records or third-party images are used."""
import io
import random

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDE = "１２３４５６７８９"
KANJI = "一二三四五六七八九"
PIECES = ["歩", "香", "桂", "銀", "金", "角", "飛", "玉", "王", "と", "成香", "成桂",
          "成銀", "杏", "圭", "全", "馬", "龍", "竜"]
DROPPABLE = "歩香桂銀金角飛"
MARKS = "▲△▼▽☗☖"
# Index 0 is the CTC blank. Order is part of the weight file.
CHARSET = " 0123456789" + WIDE + KANJI + MARKS + "同歩香桂銀金角飛玉王と成杏圭全馬龍竜打不右左直上寄引行()/:+.投了"
HEIGHT = 32


def move_text(rng):
    r = rng.random()
    if r < 0.12:
        target = "同" + rng.choice(["", "\u3000", " "])
    elif r < 0.75:
        target = rng.choice(WIDE) + rng.choice(KANJI)
    elif r < 0.85:
        target = str(rng.randint(1, 9)) + rng.choice(KANJI)
    else:
        target = str(rng.randint(1, 9)) + str(rng.randint(1, 9))
    if rng.random() < 0.12:
        return target + rng.choice(DROPPABLE) + "打"
    piece = rng.choice(PIECES)
    suffix = ""
    if rng.random() < 0.08:
        suffix += rng.choice("右左直") + rng.choice(["", "上", "引", "寄"])
    elif rng.random() < 0.05:
        suffix += rng.choice("上引寄行")
    if rng.random() < 0.1:
        suffix += rng.choice(["成", "不成"])
    return target + piece + suffix


def origin(rng):
    return f"({rng.randint(1, 9)}{rng.randint(1, 9)})"


def line_text(rng):
    style = rng.random()
    if style < 0.4:  # KIF record line
        text = f"{rng.randint(1, 250):>{rng.choice([1, 3, 4])}} "
        if rng.random() < 0.03:
            text += rng.choice(["投了", "同 歩(77)"])
        else:
            text += move_text(rng)
            if "打" not in text and rng.random() < 0.9:
                text += origin(rng)
        if rng.random() < 0.35:
            text += f"   ( {rng.randint(0, 9)}:{rng.randint(0, 59):02}/{rng.randint(0, 9):02}:{rng.randint(0, 59):02}:{rng.randint(0, 59):02})"
        if rng.random() < 0.05:
            text += "+"
    else:  # "▲７六歩 △３四歩" as in books, sites and screen captures
        parts = []
        number = rng.randint(1, 200) if rng.random() < 0.25 else None
        marks = rng.choice([("▲", "△"), ("▲", "△"), ("☗", "☖"), ("▲", "▽"), ("▼", "△")])
        for i in range(rng.choice([1, 1, 2, 2, 3, 4])):
            mark = marks[i % 2] if rng.random() < 0.97 else ""
            move = move_text(rng)
            if "打" not in move and rng.random() < 0.12:
                move += origin(rng)
            prefix = "" if number is None else f"{number + i}{rng.choice(['.', ' ', ''])}"
            parts.append(prefix + mark + move)
        text = rng.choice(["", " ", "  ", "\u3000"]).join(parts) if number is None else "  ".join(parts)
    return text


class Fonts:
    def __init__(self, paths):
        self.fonts = []
        for path in paths:
            cmap = TTFont(path, fontNumber=0).getBestCmap()
            self.fonts.append((path, {c for c in CHARSET if ord(c) in cmap} | {" ", "\u3000"}))
        self.cache = {}

    def get(self, path, size, weight):
        key = (path, size, weight)
        if key not in self.cache:
            font = ImageFont.truetype(path, size)
            if weight and "[wght]" in path:
                font.set_variation_by_axes([weight])
            self.cache[key] = font
        return self.cache[key]


def normalize(text):
    """The label: one ASCII space for any run of blanks."""
    return " ".join(text.replace("\u3000", " ").split())


def crop_line(img):
    """Ink bounding box, resized to HEIGHT. Mirrors sekirei-ocr's line cropping."""
    a = np.asarray(img, dtype=np.float32)
    lo, hi = a.min(), a.max()
    ink = (a - lo) / max(hi - lo, 1.0) < 0.5
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return None
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def render(rng, fonts, text=None, degrade=True):
    text = line_text(rng) if text is None else text
    for _ in range(20):
        path, have = rng.choice(fonts.fonts)
        if all(c in have for c in text):
            break
    else:
        return render(rng, fonts, None, degrade)
    size = rng.randint(18, 56)
    weight = rng.choice([None, 300, 400, 500, 700]) if degrade else 400
    font = fonts.get(path, size, weight)
    width = int(font.getlength(text)) + size * 4
    height = size * 3
    bg = rng.randint(190, 255) if degrade else 255
    fg = rng.randint(0, 90) if degrade else 0
    img = Image.new("L", (width, height), bg)
    draw = ImageDraw.Draw(img)
    draw.text((size * 2, size), text, font=font, fill=fg)
    if degrade:
        if rng.random() < 0.3:
            img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BILINEAR, fillcolor=bg)
        if rng.random() < 0.2:
            img = img.transform(img.size, Image.AFFINE, (1, rng.uniform(-0.12, 0.12), 0, 0, 1, 0),
                                resample=Image.BILINEAR, fillcolor=bg)
    box = crop_line(img)
    if box is None:
        return render(rng, fonts, None, degrade)
    y0, y1, x0, x1 = box
    h = y1 - y0
    pad = lambda: int(round(h * (rng.uniform(0.02, 0.22) if degrade else 0.12)))
    img = img.crop((x0 - pad(), y0 - pad(), x1 + pad(), y1 + pad()))
    if img.getpixel((0, 0)) == 0:  # padding fell outside the canvas
        return render(rng, fonts, None, degrade)
    if degrade and rng.random() < 0.3:  # low-resolution capture
        s = rng.uniform(0.45, 0.9)
        small = max(1, int(img.width * s)), max(12, int(img.height * s))
        img = img.resize(small, Image.BILINEAR)
    squeeze = rng.uniform(0.85, 1.15) if degrade else 1.0
    w = max(16, int(round(img.width * HEIGHT / img.height * squeeze)))
    img = img.resize((w, HEIGHT), Image.BILINEAR)
    if degrade:
        if rng.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
        if rng.random() < 0.3:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=rng.randint(25, 80))
            img = Image.open(buf).convert("L")
    a = np.asarray(img, dtype=np.float32)
    if degrade:
        if rng.random() < 0.3:  # uneven light
            a = a * np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0), a.shape[1], dtype=np.float32)
        if rng.random() < 0.3:
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, 12), a.shape)
            a = a + noise.astype(np.float32)
        if rng.random() < 0.15:  # dark theme
            a = 255 - a
    return a, normalize(text)


def to_input(a):
    """Contrast-normalize so that background is 0 and ink is 1 (as sekirei-ocr does)."""
    lo, hi = np.percentile(a, [2, 98])
    x = np.clip((a - lo) / max(hi - lo, 1.0), 0, 1)
    if np.median(x) > 0.5:
        x = 1 - x
    return x.astype(np.float32)
