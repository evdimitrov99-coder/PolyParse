"""Final canvas: margins, clutter, rescale, blur/noise/JPEG; keeps all label points in step."""
import io, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def finish(img, px, bond_px, rng, counts=(), brackets=(), words=()):
    pts_extra = ([c[1] for c in counts], [b[2] for b in brackets], [w[1] for w in words])
    # crop to content + margin like real crops
    a = np.asarray(img.convert('L'))
    ys, xs = np.where(a < 200)
    if len(xs):
        m = int(bond_px * rng.uniform(0.2, 0.9))
        allp = np.vstack([px] + [np.array(L).reshape(-1, 2) for L in pts_extra if len(L)])
        x0 = max(0, int(min(xs.min(), allp[:, 0].min() - 3)) - m); y0 = max(0, int(min(ys.min(), allp[:, 1].min() - 3)) - m)
        x1 = min(img.width, int(max(xs.max(), allp[:, 0].max() + 3)) + m); y1 = min(img.height, int(max(ys.max(), allp[:, 1].max() + 3)) + m)
        img = img.crop((x0, y0, x1, y1)); px = px - [x0, y0]
        pts_extra = tuple([(p[0] - x0, p[1] - y0) for p in L] for L in pts_extra)
    # rescale to a real-like size (sometimes smaller = low resolution)
    k = 1.0
    r = rng.random()
    if r < 0.2:
        k = rng.uniform(0.45, 0.8)
    elif r < 0.3:
        k = rng.uniform(1.1, 1.6)
    if k != 1.0:
        img = img.resize((max(8, int(img.width * k)), max(8, int(img.height * k))), Image.LANCZOS)
        px = px * k
        pts_extra = tuple([(p[0] * k, p[1] * k) for p in L] for L in pts_extra)
    # blur / noise / jpeg
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.15:
        arr = np.asarray(img).astype(np.int16)
        arr = arr + np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(3, 12), arr.shape).astype(np.int16)
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    if rng.random() < 0.3:
        b = io.BytesIO(); img.save(b, 'JPEG', quality=rng.randint(35, 90)); img = Image.open(io.BytesIO(b.getvalue())).convert('RGB')
    counts = [(c[0], p) for c, p in zip(counts, pts_extra[0])]
    brackets = [(b[0], b[1], p) for b, p in zip(brackets, pts_extra[1])]
    words = [(w[0], p) for w, p in zip(words, pts_extra[2])]
    return img, px, (counts, brackets, words)
