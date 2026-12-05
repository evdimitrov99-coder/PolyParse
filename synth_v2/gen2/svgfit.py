"""Extract straight segments from an SVG and fit the mol->pixel transform (px = s*(x,-y)+t) by trimmed ICP."""
import re
import numpy as np
import xml.etree.ElementTree as ET

NUM = r'-?\d*\.?\d+(?:[eE][-+]?\d+)?'


def _mat(tr):
    M = np.eye(3)
    if not tr:
        return M
    for kind, args in re.findall(r'(matrix|translate|scale)\s*\(([^)]*)\)', tr):
        v = [float(x) for x in re.findall(NUM, args)]
        T = np.eye(3)
        if kind == 'matrix':
            T = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif kind == 'translate':
            T[0, 2] = v[0]; T[1, 2] = v[1] if len(v) > 1 else 0
        elif kind == 'scale':
            T[0, 0] = v[0]; T[1, 1] = v[1] if len(v) > 1 else v[0]
        M = M @ T
    return M


def _viewbox_mat(el, parent_w=None, parent_h=None):
    vb = el.get('viewBox')
    if not vb:
        return np.eye(3)
    x0, y0, w, h = [float(v) for v in re.findall(NUM, vb)]
    W = el.get('width'); H = el.get('height')
    W = float(re.findall(NUM, W)[0]) if W else w
    H = float(re.findall(NUM, H)[0]) if H else h
    sx, sy = W / w, H / h
    s = min(sx, sy)  # preserveAspectRatio xMidYMid meet
    ox = (W - w * s) / 2; oy = (H - h * s) / 2
    T = np.array([[s, 0, ox - x0 * s], [0, s, oy - y0 * s], [0, 0, 1]])
    X = float(el.get('x', 0) or 0); Y = float(el.get('y', 0) or 0)
    if X or Y:
        T = np.array([[1, 0, X], [0, 1, Y], [0, 0, 1]]) @ T
    return T


def segments(svg, root_size=None):
    """Return Nx4 array of segments (x1,y1,x2,y2) in the root SVG's CSS-pixel coordinates (width/height)."""
    svg = re.sub(r'<\?xml[^>]*\?>|<!DOCTYPE[^>]*>', '', svg)
    root = ET.fromstring(svg)
    segs = []

    def walk(el, M, top=False):
        tag = el.tag.split('}')[-1]
        if tag in ('defs', 'symbol', 'clipPath', 'mask', 'text', 'title', 'desc', 'style'):
            return
        if tag == 'svg':
            M = M @ _viewbox_mat(el)
        M = M @ _mat(el.get('transform'))
        if tag == 'line':
            p = [float(el.get(k, 0)) for k in ('x1', 'y1', 'x2', 'y2')]
            segs.append(_ap(M, p))
        elif tag == 'path':
            d = el.get('d', '')
            if 'C' in d or 'c' in d or 'Q' in d or 'A' in d:
                pass
            # take every M x y L x y (absolute) pair; skip closed fills (glyph-like) with many points
            parts = re.findall(r'([MLZ])\s*([^MLZ]*)', d.replace(',', ' '))
            pts = []
            for cmd, args in parts:
                v = [float(x) for x in re.findall(NUM, args)]
                if cmd == 'M':
                    pts = [v[:2]] if len(v) >= 2 else []
                elif cmd == 'L':
                    for i in range(0, len(v) - 1, 2):
                        if pts:
                            segs.append(_ap(M, pts[-1] + v[i:i + 2]))
                        pts.append(v[i:i + 2])
        for ch in el:
            walk(ch, M)

    walk(root, np.eye(3), True)
    return np.array(segs) if segs else np.zeros((0, 4))


def _ap(M, p):
    a = M @ np.array([p[0], p[1], 1.0]); b = M @ np.array([p[2], p[3], 1.0])
    return [a[0], a[1], b[0], b[1]]


def fit(xy, segs, bonds, s0=None, iters=30):
    """Fit px = s*(x, -y) + t. xy: atom coords (bond length 1). Returns (s, t, resid_median_px, n_matched)."""
    if len(segs) == 0:
        raise ValueError('no segments')
    E = np.vstack([segs[:, :2], segs[:, 2:]])
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    if s0 is None:
        s0 = float(np.percentile(L, 97)) if len(L) > 3 else float(L.max())
    P = xy * np.array([1, -1])
    s = s0
    t = E.mean(0) - s * P.mean(0)
    # also align bboxes as a second start
    starts = [t, (E.min(0) + E.max(0)) / 2 - s * (P.min(0) + P.max(0)) / 2]
    best = None
    for t in starts:
        ss, tt = s, t.copy()
        for it in range(iters):
            Q = ss * P + tt
            d = np.sqrt(((E[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
            j = d.argmin(1); dm = d.min(1)
            thr = max(1.0, (0.35 if it > 5 else 0.6) * ss)
            k = dm < thr
            if k.sum() < 3:
                break
            A = P[j[k]]; B = E[k]
            Am = A - A.mean(0); Bm = B - B.mean(0)
            ss = (Am * Bm).sum() / max((Am ** 2).sum(), 1e-9)
            tt = B.mean(0) - ss * A.mean(0)
        Q = ss * P + tt
        d = np.sqrt(((E[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
        res = np.median(d.min(1)[d.min(1) < 0.35 * ss]) if (d.min(1) < 0.35 * ss).any() else 99
        # atoms with an endpoint within 0.12 bond
        hit = (d.min(0) < 0.12 * ss).mean()
        cand = (ss, tt, res, hit)
        if best is None or hit > best[3]:
            best = cand
    return best


def fit_vote(xy, segs, bonds, tol_ang=0.02):
    """Exact fit px = s*(x,-y) + t by voting. bonds: list of (a, b) atom index pairs.
    Full-length segments (both ends on atoms) fix s and t; zigzag periodicity is resolved by the vote count."""
    if len(segs) == 0 or not bonds:
        raise ValueError('nothing to fit')
    P = xy * np.array([1, -1])
    B = np.array([[P[a][0], P[a][1], P[b][0], P[b][1]] for a, b in bonds])
    bv = B[:, 2:] - B[:, :2]; bl = np.hypot(bv[:, 0], bv[:, 1]); bu = bv / bl[:, None]
    sv = segs[:, 2:] - segs[:, :2]; sl = np.hypot(sv[:, 0], sv[:, 1]); keep = sl > 1e-6
    segs, sv, sl = segs[keep], sv[keep], sl[keep]
    su = sv / sl[:, None]
    cr = su[:, 0][:, None] * bu[:, 1][None, :] - su[:, 1][:, None] * bu[:, 0][None, :]
    par = np.abs(cr) < tol_ang
    I, J = np.nonzero(par)
    if len(I) == 0:
        raise ValueError('no parallel pairs')
    r = sl[I] / bl[J]
    same = (su[I] * bu[J]).sum(1) > 0
    start_atom = np.where(same[:, None], B[J, 0:2], B[J, 2:4])
    end_atom = np.where(same[:, None], B[J, 2:4], B[J, 0:2])
    T = segs[I, 0:2] - r[:, None] * start_atom
    # joint vote over (scale, translation): every full-length segment of the true fit lands in one cell
    best = None
    for off in (0.0, 0.5):
        key = np.stack([np.floor(np.log(r) / 0.008 + off), np.floor(T[:, 0] / 4 + off), np.floor(T[:, 1] / 4 + off)], 1)
        keys, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        k = cnt.argmax()
        if best is None or cnt[k] > best[0]:
            best = (cnt[k], inv.ravel() == k)
    sel = best[1]
    s0 = float(np.exp(np.median(np.log(r[sel])))); t0 = np.median(T[sel], 0)
    inl = np.hypot(*(segs[I, 0:2] - (s0 * start_atom + t0)).T) < max(2.0, 0.05 * s0)
    inl &= np.hypot(*(segs[I, 2:4] - (s0 * end_atom + t0)).T) < max(2.0, 0.05 * s0)
    if inl.sum() < 1:
        raise ValueError('no inliers')
    same = same
    # refine s, t by least squares over inlier endpoint pairs
    A = np.vstack([start_atom[inl], end_atom[inl]])
    Y = np.vstack([segs[I[inl], 0:2], segs[I[inl], 2:4]])
    Am, Ym = A - A.mean(0), Y - Y.mean(0)
    s2 = (Am * Ym).sum() / max((Am ** 2).sum(), 1e-9)
    t2 = Y.mean(0) - s2 * A.mean(0)
    res = float(np.median(np.hypot(*(s2 * A + t2 - Y).T)))
    support = int(inl.sum())
    return s2, t2, res, support / max(1, len(bonds))
