"""Image degradation for synthetic crops, kept at the levels seen in real article crops.

Separate from drawing on purpose: drawings are clean; this step adds what PDF rendering and
detector cropping do. Measured on 400 real polymer crops (synth/real_ref): most are clean
anti-aliased renders; a minority is soft (re-sampled figures), JPEG-blocky or scanned-looking.
Each effect is independent; probabilities are per image.

  blur        0.12   Gaussian radius 0.3-0.8 px      (figures re-sampled by the publisher)
  resample    0.15   down to 0.55-0.85 and back up    (low-resolution figure pasted in)
  jpeg        0.12   quality 45-85
  gray        0.10   colour image made grey
  noise       0      salt noise; off: it looked nothing like real crops (kept for scanned-page tests)
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

LEVELS = dict(blur=0.12, resample=0.15, jpeg=0.12, gray=0.10, noise=0.0)
# package L (generate.py --package L): small / blurred / faint ~20 % of crops (real), was ~13 %
LEVELS_L = dict(blur=0.12, resample=0.15, jpeg=0.12, gray=0.10, noise=0.0, faint=0.03)  # ~25 % (real 20-23 %)


def old_scan(img: Image.Image, rng) -> Image.Image:
    """A photocopied/scanned journal page: grey, blurred, thresholded (ink spreads or breaks), JPEG."""
    g = img.convert("L").filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    t = rng.randint(175, 225)  # high: thin strokes must survive the threshold
    g = g.point(lambda v: 0 if v < t else 255)
    if rng.random() < 0.5:
        g = g.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.7)))
    buf = io.BytesIO()
    g.convert("RGB").save(buf, "JPEG", quality=rng.randint(35, 70))
    return Image.open(buf).convert("RGB")


def augment(img: Image.Image, rng, style: dict, levels: dict | None = None) -> Image.Image:
    levels = levels or LEVELS  # read at call time: generate.py --package L swaps the module's LEVELS
    if style.get("oldscan"):
        return old_scan(img, rng)
    if levels.get("faint") and rng.random() < levels["faint"]:  # a pale figure: ink blended toward white
        f = rng.uniform(0.35, 0.6)
        img = Image.blend(img.convert("RGB"), Image.new("RGB", img.size, "white"), f)
        style["faint"] = round(f, 2)
    if rng.random() < levels["blur"]:
        r = rng.uniform(0.3, 0.8)
        img = img.filter(ImageFilter.GaussianBlur(r))
        style["blur"] = round(r, 2)
    if rng.random() < levels["resample"]:
        f = rng.uniform(0.55, 0.85)
        small = img.resize((max(32, int(img.width * f)), max(32, int(img.height * f))), Image.BILINEAR)
        img = small.resize(img.size, Image.BILINEAR)
        style["resample"] = round(f, 2)
    if rng.random() < levels["jpeg"]:
        buf = io.BytesIO()
        q = rng.randint(45, 85)
        img.convert("RGB").save(buf, "JPEG", quality=q)
        img = Image.open(buf).convert("RGB")
        style["jpeg"] = q
    if rng.random() < levels["gray"]:
        img = img.convert("L").convert("RGB")
        style["gray"] = True
    if rng.random() < levels["noise"]:
        a = np.asarray(img).copy()
        mask = np.random.default_rng(rng.randrange(1 << 30)).random(a.shape[:2]) < 0.002
        a[mask] = 0
        img = Image.fromarray(a)
        style["noise"] = True
    return img


# ---------------------------------------------------------------------------
# clutter at the crop edges (separate from the degradations above)
#
# A detector crop of a real figure often carries pieces of its surroundings (audit of
# 60 crops: about a third): a caption or name cut by the crop edge, a panel letter "a)", a rule or
# frame line, an arrow or marker, part of the neighbouring structure, rarely a tinted background.
# None of it is part of the label.

CLUTTER_P = 0.4
# package L: per-kind weights of what surrounds a real crop (improvement thread, 60 accepted + 100 refused crops):
# a name or caption 45 %, an arrow 20 %, a cut neighbour 20 %, a rule or frame 12 %, a coloured box 10 %,
# "+" / "or" / "and" 8 %, a spectrum or axis 5 %. None = the original uniform pick.
CLUTTER_KINDS_W = None
CLUTTER_KINDS_L = {"cut_text": 0.25, "label": 0.20, "arrow": 0.20, "neighbour": 0.20, "rule": 0.12, "tint": 0.10,
                   "plus": 0.08, "axis": 0.05, "letter": 0.06, "nmr": 0.03, "solvent": 0.03, "r_box": 0.03}
WORDS = ["Scheme 1", "Scheme 2", "Fig. 2", "Figure 3", "x = 0.3", "n = 25", "THF, rt", "hv", "1a", "2b", "P3",
         "(i)", "(ii)", "DMF, 80 °C", "Mn = 12 kDa", "Đ = 1.15", "this work", "ref. 23"]
# no polymer names here: a name next to a structure must be that structure's
_RECENT: list = []  # a few earlier drawings, for "part of the neighbouring structure"


def _font(size, serif=False, bold=False):
    from PIL import ImageFont
    names = (["timesbd.ttf"] if serif else ["arialbd.ttf"]) if bold else []
    for name in names + (["times.ttf"] if serif else []) + ["arial.ttf", "calibri.ttf"]:
        try:
            return ImageFont.truetype(rf"C:\Windows\Fonts\{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def _has_r(style: dict) -> bool:
    if style.get("r_is_core"):  # R stands for a star's core (synth/arch2.py): a random "R = ..." would contradict it
        return False
    mol = (style.get("_graph") or {}).get("mol")
    return mol is not None and any((a.GetPropsAsDict().get("atomLabel") or "").startswith("R") for a in mol.GetAtoms())


def clutter(img: Image.Image, rng, style: dict) -> Image.Image:
    from PIL import ImageDraw
    img = img.convert("RGB")
    _RECENT.append(img.copy())
    del _RECENT[:-20]
    if rng.random() >= CLUTTER_P:
        return img
    w, h = img.size
    if CLUTTER_KINDS_W:
        names_, w_ = list(CLUTTER_KINDS_W), list(CLUTTER_KINDS_W.values())
        kinds = [rng.choices(names_, w_)[0]]
        if rng.random() < 0.35:
            second = rng.choices(names_, w_)[0]
            if second not in kinds:
                kinds.append(second)
    else:
        kinds = rng.sample(["cut_text", "letter", "rule", "arrow", "neighbour", "tint", "nmr", "label", "solvent", "r_box"],
                           rng.choice([1, 1, 2]))
        if "tint" in kinds and rng.random() < 0.7:
            kinds.remove("tint")  # rare: a coloured or grey box behind the structure
    pad = int(0.12 * h)
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), "white")
    canvas.paste(img, (pad, pad))
    pts = (style.get("_graph") or {}).get("pts")  # atom positions move with the image (MolScribe label)
    if pts is not None:
        pts += pad
    d = ImageDraw.Draw(canvas)
    ink = (0, 0, 0) if rng.random() < 0.8 else rng.choice([(200, 30, 30), (30, 60, 200), (20, 120, 40)])
    size = max(12, int(h * rng.uniform(0.07, 0.12)))
    for kind in kinds:
        if kind == "cut_text":  # a caption or name cut by the crop edge
            text = rng.choice(WORDS)
            f = _font(size, serif=rng.random() < 0.4)
            x = rng.uniform(0, max(1, canvas.width - d.textlength(text, font=f)))
            y = pad + h - int(size * 0.3) if rng.random() < 0.6 else pad - int(size * 0.7)
            d.text((x, y), text, fill=ink, font=f)
        elif kind == "letter":
            d.text((pad + 2, pad + 2), rng.choice(["a)", "b)", "c)", "(a)", "(b)", "A", "B"]), fill=(0, 0, 0),
                   font=_font(size, serif=rng.random() < 0.5))
        elif kind == "rule":
            lw = rng.choice([1, 2, 3])
            if rng.random() < 0.6:
                y = pad + (rng.randint(2, 8) if rng.random() < 0.5 else h - rng.randint(2, 8))
                d.line([(rng.randint(0, pad), y), (canvas.width - rng.randint(0, pad), y)], fill=(0, 0, 0), width=lw)
            else:
                x = pad + (rng.randint(2, 8) if rng.random() < 0.5 else w - rng.randint(2, 8))
                d.line([(x, rng.randint(0, pad)), (x, canvas.height - rng.randint(0, pad))], fill=(0, 0, 0), width=lw)
        elif kind == "arrow":
            y = pad + rng.uniform(0.2, 0.8) * h
            if rng.random() < 0.5:
                # a reaction arrow to the right of the structure, in its own margin (never over a bond)
                L = int(rng.uniform(0.12, 0.22) * w) + 12
                wide = Image.new("RGB", (canvas.width + L, canvas.height), "white")
                wide.paste(canvas, (0, 0))
                canvas = wide
                d = ImageDraw.Draw(canvas)
                x0, x1 = pad + w + 6, pad + w + L - 4
                d.line([(x0, y), (x1, y)], fill=ink, width=2)
                d.polygon([(x1, y), (x1 - 8, y - 4), (x1 - 8, y + 4)], fill=ink)
                if rng.random() < 0.5:  # the reaction condition written over the arrow
                    d.text((x0, y - size * 1.2), rng.choice(["UV", "hv", "60 °C", "ether", "THF", "Δ", "H2O", "pH 5"]),
                           fill=ink, font=_font(int(size * 0.8), serif=rng.random() < 0.4))
            else:  # a small marker triangle, in the margin above the structure (not on a ring)
                x, y = pad + rng.uniform(0.3, 0.7) * w, max(1, pad - rng.randint(10, 16))
                d.polygon([(x - 5, y), (x + 5, y), (x, y + 8)], fill=ink)
        elif kind == "neighbour" and len(_RECENT) > 1:  # part of the next structure in the figure
            other = rng.choice(_RECENT[:-1])
            frac = rng.uniform(0.15, 0.35)
            piece = other.crop((0, 0, max(4, int(other.width * frac)), other.height)) if rng.random() < 0.5 else \
                other.crop((int(other.width * (1 - frac)), 0, other.width, other.height))
            piece.thumbnail((int(0.5 * w), h))
            # beside the structure, never over it (a pasted piece hid part of a ring)
            wide = Image.new("RGB", (canvas.width + piece.width, canvas.height), "white")
            left = rng.random() < 0.5
            wide.paste(canvas, (piece.width if left else 0, 0))
            if pts is not None and left:
                pts[:, 0] += piece.width
            wide.paste(piece, (0 if left else canvas.width, pad + (h - piece.height) // 2))
            canvas = wide
            d = ImageDraw.Draw(canvas)
        elif kind == "nmr" and pts is not None and len(pts) > 3:
            # NMR assignment letters (a, b, c ...) beside a few atoms, often coloured
            P = np.asarray(pts, dtype=float)[: len(pts)]
            dist = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
            bl = float(np.median(dist.min(1)))
            col = rng.choice([(0, 0, 0), (30, 60, 200), (200, 30, 30), (20, 120, 40)])
            f = _font(max(10, int(bl * rng.uniform(0.45, 0.65))), serif=rng.random() < 0.3)
            letters = iter("abcdefghijk")
            for i in rng.sample(range(len(P)), min(len(P), rng.randint(2, 6))):
                for _ in range(8):
                    ang = rng.uniform(0, 2 * np.pi)
                    q = P[i] + 0.55 * bl * np.array([np.cos(ang), np.sin(ang)])
                    if np.min(np.linalg.norm(P - q, axis=1)) > 0.45 * bl:
                        d.text((q[0] - 0.15 * bl, q[1] - 0.3 * bl), next(letters), fill=col, font=f)
                        break
        elif kind == "label":  # a compound number beside the structure, bold, or written "P4 =" in front
            from synth.render_article import NAMES
            text = rng.choice(NAMES)
            f = _font(int(size * rng.uniform(1.0, 1.4)), serif=rng.random() < 0.4, bold=rng.random() < 0.6)
            tw = int(d.textlength(text + " =", font=f)) + 8
            if rng.random() < 0.5:  # in front of the structure, at mid height: "P4 = -[ ... ]-"
                wide = Image.new("RGB", (canvas.width + tw, canvas.height), "white")
                wide.paste(canvas, (tw, 0))
                if pts is not None:
                    pts[:, 0] += tw
                canvas = wide
                d = ImageDraw.Draw(canvas)
                d.text((2, pad + h / 2 - size * 0.6), text + " =", fill=ink, font=f)
            else:  # in a free corner
                x = rng.choice([2, max(2, canvas.width - tw)])
                y = rng.choice([2, max(2, canvas.height - int(size * 1.5))])
                d.text((x, y), text, fill=ink, font=f)
        elif kind == "solvent":  # an NMR solvent mark under the structure: a line and "CDCl3" / "DMSO-d6"
            text = rng.choice(["CDCl3", "DMSO-d6", "D2O", "CD3OD", "THF-d8", "acetone-d6"])
            f = _font(int(size * 0.8), serif=rng.random() < 0.3)
            x = pad + rng.uniform(0.1, 0.8) * w
            y = pad + h + int(0.1 * pad)
            col = rng.choice([(0, 0, 0), (30, 60, 200), (200, 30, 30)])
            d.line([(x, y), (x, min(canvas.height - 1, y + 0.6 * pad))], fill=col, width=1)
            d.text((x + 4, y), text, fill=col, font=f)
        elif kind == "r_box" and _has_r(style):  # "R = C6H13" in a dotted box, only next to an R group
            text = "R = " + rng.choice(["C6H13", "C8H17", "CH3", "H",
                                        "C12H25", "Ph", "n-Bu", "OCH3"])
            f = _font(size, serif=rng.random() < 0.4)
            tw, th = int(d.textlength(text, font=f)) + 12, int(size * 1.6)
            wide = Image.new("RGB", (canvas.width + tw + 6, max(canvas.height, th + 4)), "white")
            wide.paste(canvas, (0, 0))
            canvas = wide
            d = ImageDraw.Draw(canvas)
            x0, y0 = canvas.width - tw - 3, pad + rng.uniform(0, 0.5) * h
            col = rng.choice([(0, 0, 0), (30, 60, 200)])
            if rng.random() < 0.6:
                for x in range(int(x0), int(x0 + tw), 6):
                    d.line([(x, y0), (x + 3, y0)], fill=col)
                    d.line([(x, y0 + th), (x + 3, y0 + th)], fill=col)
                for y in range(int(y0), int(y0 + th), 6):
                    d.line([(x0, y), (x0, y + 3)], fill=col)
                    d.line([(x0 + tw, y), (x0 + tw, y + 3)], fill=col)
            d.text((x0 + 6, y0 + size * 0.2), text, fill=col, font=f)
        elif kind == "plus":  # "+", "or", "and" beside the structure, in its own margin (a scheme's next item)
            text = rng.choice(["+", "+", "or", "and", "vs.", ","])
            f = _font(int(size * rng.uniform(1.0, 1.5)), serif=rng.random() < 0.4)
            tw = int(d.textlength(text, font=f)) + 14
            wide = Image.new("RGB", (canvas.width + tw, canvas.height), "white")
            left = rng.random() < 0.4
            wide.paste(canvas, (tw if left else 0, 0))
            if pts is not None and left:
                pts[:, 0] += tw
            canvas = wide
            d = ImageDraw.Draw(canvas)
            d.text((4 if left else canvas.width - tw + 6, pad + h / 2 - size * 0.7), text, fill=ink, font=f)
        elif kind == "axis":  # the edge of a spectrum or plot under the structure: an axis with ticks and a trace
            extra = int(0.45 * h) + 10
            tall = Image.new("RGB", (canvas.width, canvas.height + extra), "white")
            tall.paste(canvas, (0, 0))
            canvas = tall
            d = ImageDraw.Draw(canvas)
            y0 = canvas.height - int(0.18 * extra)
            x0, x1 = rng.randint(0, pad), canvas.width - rng.randint(0, pad)
            d.line([(x0, y0), (x1, y0)], fill=(0, 0, 0), width=1)
            for x in range(x0, x1, max(8, (x1 - x0) // rng.randint(6, 12))):
                d.line([(x, y0), (x, y0 + 4)], fill=(0, 0, 0), width=1)
            base = y0 - 4
            col = rng.choice([(0, 0, 0), (30, 60, 200), (200, 30, 30)])
            prev = None
            for x in range(x0, x1, 2):
                yv = base - (rng.random() ** 6) * 0.6 * extra
                if prev:
                    d.line([prev, (x, yv)], fill=col, width=1)
                prev = (x, yv)
        elif kind == "tint":
            tint = rng.choice([(255, 225, 205), (230, 230, 230), (225, 240, 255)])
            a = np.asarray(canvas).copy()
            box = (slice(pad // 2, canvas.height - pad // 2), slice(pad // 2, canvas.width - pad // 2))
            region = a[box]
            white = region.min(axis=2) > 235
            region[white] = tint
            canvas = Image.fromarray(a)
            d = ImageDraw.Draw(canvas)
    style["clutter"] = kinds
    # crop back to roughly the structure, so what was added is cut by the edge as in a detector crop
    m = int(pad * rng.uniform(0.3, 0.8))
    if pts is not None:
        pts -= m
    return canvas.crop((m, m, canvas.width - m, canvas.height - m))
