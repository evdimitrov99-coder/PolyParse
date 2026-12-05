"""Brackets, counts and copolymer words drawn on the raster; returns the label pieces for ms_label.graph_label."""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gen2 import fonts as _fonts
TTF = {f'{k}{i}' + ('_i' if k == 'italic' else ''): p for k in ('sans', 'serif', 'italic') for i, p in enumerate(_fonts.files(k))}


def font(rng, size, italic=None):
    keys = list(TTF)
    if italic is True:
        keys = [k for k in keys if k.endswith('_i')] or keys
    return ImageFont.truetype(TTF[rng.choice(keys)], max(8, int(size)))


def bracket_style(rng, bond_px, line_px):
    return dict(shape=rng.choices(['square', 'round'], [0.65, 0.35])[0],  # no serif-less plain lines
                tall=rng.random() < 0.18,
                vertical=rng.random() < 0.85,
                half=bond_px * rng.uniform(0.5, 0.85),
                serif=bond_px * rng.uniform(0.12, 0.25),
                width=max(1, int(round(line_px * rng.uniform(0.75, 1.0)))),  # never bolder than the bonds
                frac=rng.uniform(0.38, 0.6),
                count_size=bond_px * rng.uniform(0.45, 0.8),
                count_italic=rng.random() < 0.6,
                colour=(0, 0, 0))


def draw_bracket(d, p, normal, perp, half, st, inward):
    """p: centre point on the bond; perp: unit vector along the bracket; inward: unit vector toward the unit."""
    a = p - perp * half; b = p + perp * half
    w = st['width']
    if st['shape'].startswith('square'):
        d.line([tuple(a), tuple(b)], fill=st['colour'], width=w)
        if st['shape'] == 'square':
            s = st['serif']
            d.line([tuple(a), tuple(a + inward * s)], fill=st['colour'], width=w)
            d.line([tuple(b), tuple(b + inward * s)], fill=st['colour'], width=w)
    else:
        # arc bulging outward: points along a parabola
        pts = []
        for t in np.linspace(-1, 1, 25):
            q = p + perp * (t * half) - inward * (1 - t * t) * min(half * 0.28, 9)
            pts.append(tuple(q))
        d.line(pts, fill=st['colour'], width=w, joint='curve')
    return a, b


def _grow(b):
    g = b.copy()
    g[1:] |= b[:-1]; g[:-1] |= b[1:]; g[:, 1:] |= b[:, :-1]; g[:, :-1] |= b[:, 1:]
    return g


def _dark(a, p):
    x, y = int(round(p[0])), int(round(p[1]))
    H, W = a.shape
    if x < 1 or y < 1 or x >= W - 1 or y >= H - 1:
        return False
    return a[y - 1:y + 2, x - 1:x + 2].min() < 170


def _clearance(a, c, perp, skip, limit):
    """Distance from c along +perp to the first ink beyond the crossed bond's own line (skip px)."""
    t = skip
    while t < limit:
        if _dark(a, c + perp * t):
            return t
        t += 1.0
    return limit


def _line_ink(a, c, perp, half, skip):
    n = 0
    for t in np.arange(skip, half, 1.0):
        n += _dark(a, c + perp * t) + _dark(a, c - perp * t)
    return n


def place_brackets(img, px, sru_list, bond_px, line_px, rng, xy_units, labelled=None, upright=True, ink=None):
    """sru_list: [(atoms, cross[(in,out)], label_text)]. Draws brackets + counts. Each bracket goes where its
    line crosses the least ink along the bond, and is kept short enough to clear neighbouring atoms and bonds.
    Returns brackets [(in,out,(x,y))], counts [(text,(x,y))], style."""
    d = ImageDraw.Draw(img)
    st = bracket_style(rng, bond_px, line_px)
    if ink is not None and ink > 25:
        st['colour'] = (ink, ink, ink)  # the bonds' own grey
    if st['tall'] and st['shape'] == 'square_noserif':
        st['shape'] = 'square'
    # one bracket shape for the whole drawing (a pair in another style gives it away): arcs only when
    # every bracket stands upright
    if st['shape'] == 'round':
        for atoms, cross, lab in sru_list:
            for i, o in cross:
                v = px[o] - px[i]; L = np.linalg.norm(v)
                nested = any(set(atoms) < set(b) for b, _, _ in sru_list)
                if L > 1e-6 and not (st['vertical'] and abs(v[0] / L) > 0.45 and not nested):
                    st['shape'] = 'square'
    brackets, counts = [], []
    seen_bond = {}
    skip = st['width'] + line_px + 3
    st['bk_unit'], st['count_unit'] = [], []
    # pass 1: where each bracket goes and how tall it may be; pass 2: draw with one height per drawing
    # (brackets of unequal size give a drawing away)
    a = np.asarray(img.convert('L'))
    plan = []
    for unit, (atoms, cross, lab) in enumerate(sru_list):
        if not cross:
            continue
        idx = np.array(sorted(atoms))
        P = px[idx]
        for (i, o) in cross:
            key = tuple(sorted((i, o)))
            k = seen_bond.get(key, 0); seen_bond[key] = k + 1
            v = px[o] - px[i]; L = np.linalg.norm(v)
            if L < 1e-6:
                continue
            u = v / L
            perp = np.array([-u[1], u[0]])
            nested = any(set(atoms) < set(b) for b, _, _ in sru_list)
            # a side-chain (nested) bracket stands across its own bond, as chemists draw it
            vert = st['vertical'] and abs(u[0]) > 0.45 and not nested
            if vert:
                perp = np.array([0.0, 1.0])
            if upright and not nested and abs(perp[1]) < 0.8:
                raise ValueError('bracket tilt')  # a main-chain bracket lying on its side is rare in papers
            inward = -u if not vert else np.array([-np.sign(u[0]), 0.0])
            shared = _shared(key, sru_list)
            if shared:
                fs = np.linspace(0.16, 0.32, 5)  # each unit's bracket near its own atom, leaving a gap for the count
            else:
                fs = np.linspace(0.3, 0.7, 9)
            # a bracket never cuts through an atom's text (O, NH, OMe ...): keep it at least ~half a bond away
            lo_f = 0.48 if labelled is not None and labelled[i] else 0.0
            hi_f = 0.52 if labelled is not None and labelled[o] else 1.0
            fs = fs[(fs >= lo_f) & (fs <= hi_f)]
            if len(fs) == 0:
                fs = np.array([0.5])
            best = None
            for f in fs:
                c = px[i] + u * L * f
                if st['tall']:
                    proj = (P - c) @ perp
                    h = min(max(st['half'], np.abs(proj).max() + bond_px * 0.35), bond_px * 1.5)
                else:
                    h = st['half']
                cl = min(_clearance(a, c, perp, skip, h + 2), _clearance(a, c, -perp, skip, h + 2))
                hh = max(min(h, cl - 3), bond_px * 0.45)
                ink = _line_ink(a, c, perp, hh, skip)
                score = ink + 4 * abs(f - (0.24 if shared else st['frac'])) * bond_px / 10
                if best is None or score < best[0]:
                    best = (score, c, hh)
            _, c, half = best
            plan.append(dict(unit=unit, i=int(i), o=int(o), c=c, u=u, perp=perp, inward=inward, half=half, nested=nested))
    for grp in (True, False):  # main-chain brackets share one height; side-chain brackets share theirs per unit
        sel = [p for p in plan if p['nested'] != grp]
        if grp:
            if sel:
                h = min(p['half'] for p in sel)
                for p in sel:
                    p['half'] = h
        else:
            for un in {p['unit'] for p in sel}:
                h = min(p['half'] for p in sel if p['unit'] == un)
                for p in sel:
                    if p['unit'] == un:
                        p['half'] = h
    for unit, (atoms, cross, lab) in enumerate(sru_list):
        ends = []
        for p in plan:
            if p['unit'] != unit:
                continue
            c, u, perp, i, o = p['c'], p['u'], p['perp'], p['i'], p['o']
            # the bracket may touch ink only where it crosses its own bond: no bracket over text, other bonds,
            # rings or another bracket
            mask = Image.new('L', img.size, 0)
            draw_bracket(ImageDraw.Draw(mask), c, u, perp, p['half'], dict(st, colour=255), p['inward'])
            mk = np.asarray(mask) > 0
            ink = np.asarray(img.convert('L')) < 200
            yy, xx = np.nonzero(mk & _grow(ink))
            if len(yy):
                # allowed: the pixels on its own bond (an arc crosses it off-centre)
                q0, q1 = px[i], px[o]; qv = q1 - q0; qL2 = float(qv @ qv) or 1.0
                t = np.clip(((xx - q0[0]) * qv[0] + (yy - q0[1]) * qv[1]) / qL2, 0, 1)
                dd = np.hypot(xx - (q0[0] + t * qv[0]), yy - (q0[1] + t * qv[1]))
                far = dd > st['width'] / 2 + line_px + 2
                if int(far.sum()) > 2:
                    raise ValueError('bracket on ink')
            a2, b2 = draw_bracket(d, c, u, perp, p['half'], st, p['inward'])
            st.setdefault('segs', []).append((a2, b2, int(i), int(o)))
            brackets.append((int(i), int(o), (float(c[0]), float(c[1]))))
            st['bk_unit'].append(unit)
            ends.append((c, a2, b2, u, perp))
        if not ends:
            continue
        # count text: at the bracket whose crossing point is right-most (lower end)
        c, a, b, u, perp = max(ends, key=lambda e: e[0][0] + 0.2 * e[0][1])
        low = a if a[1] > b[1] else b
        f = font(rng, st['count_size'], italic=st['count_italic'])
        tx = low + u * (st['count_size'] * 0.25) + np.array([1, 0]) * 2
        bb = d.textbbox((0, 0), lab, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        # at the bracket's lower end, moved down until the text sits on clean paper (not on the bond going on)
        g = np.asarray(img.convert('L'))
        H_, W_ = g.shape
        best = None
        for dy in (0.0, 0.3, 0.6, 0.9, 1.2):
            for dx in (0.0, 0.25, 0.6):
                p0 = (tx[0] + dx * tw, tx[1] - th * 0.55 + dy * th)
                x0, y0 = int(p0[0] + bb[0]) - 1, int(p0[1] + bb[1]) - 1
                x1, y1 = int(p0[0] + bb[2]) + 2, int(p0[1] + bb[3]) + 2
                if x0 < 0 or y0 < 0 or x1 > W_ or y1 > H_:
                    continue
                ink = int((g[y0:y1, x0:x1] < 200).sum())
                key = (ink > 2, ink, dy, dx)
                if best is None or key < best[0]:
                    best = (key, p0)
        if best is None or best[0][1] > 3:
            raise ValueError('count overlap')  # no clean spot next to the bracket: drop the drawing
        pos = best[1]
        d.text(pos, lab, fill=st['colour'], font=f)
        counts.append((lab, (float(pos[0] + tw / 2), float(pos[1] + bb[1] + th / 2))))
        st['count_unit'].append(unit)
    return brackets, counts, st


def _shared(key, sru_list):
    n = 0
    for atoms, cross, lab in sru_list:
        for i, o in cross:
            if tuple(sorted((i, o))) == key:
                n += 1
    return n > 1


def place_word(img, word, xy, size, rng, cands=None):
    """Write a copolymer word at the candidate centre whose box holds the least ink (xy first)."""
    import numpy as np
    d = ImageDraw.Draw(img)
    f = font(rng, size, italic=rng.random() < 0.5)
    bb = d.textbbox((0, 0), word, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    a = np.asarray(img.convert('L'))
    H, W = a.shape
    best = None
    for k, c in enumerate([xy] + list(cands or [])):
        x0, y0 = int(c[0] - tw / 2 - 3), int(c[1] - th / 2 - 3)
        x1, y1 = int(c[0] + tw / 2 + 3), int(c[1] + th / 2 + 3)
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        ink = int((a[y0:y1, x0:x1] < 200).sum())
        if ink <= 2:  # the first clean spot in order of preference
            best = (ink, c)
            break
    if best is None:
        raise ValueError('word placement')  # no clean spot next to the units: drop the drawing
    xy = best[1]
    pos = (xy[0] - tw / 2, xy[1] - th / 2 - bb[1])
    d.text(pos, word, fill=(0, 0, 0), font=f)
    return (word, (float(xy[0]), float(xy[1])))
