"""One sample: polymer CXSMILES -> drawn image + MolScribe label (ms block) + meta."""
import io, json, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from rdkit import Chem
from gen2 import layout, render, overlay, degrade
from gen2.ms_label import graph_label

RENDER_W = {'rdkit': 0.3, 'cdk': 0.25, 'indigo': 0.3, 'obabel': 0.15}


_ODD = [(Chem.MolFromSmarts('[OX2]-[OX2]'), 'chem: peroxide'),
        (Chem.MolFromSmarts('[CX3](=O)!@[CX3](=O)'), 'chem: 1,2-dicarbonyl'),
        (Chem.MolFromSmarts('[OX2]-[SX2]'), 'chem: O-S'),
        (Chem.MolFromSmarts('[NX3;H0,H1,H2]-[NX3;H0,H1,H2]-[NX3]'), 'chem: N-N-N chain')]


def parse(cx):
    m = Chem.MolFromSmiles(cx, sanitize=True)
    if m is None:
        raise ValueError('parse')
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        raise ValueError('radical')  # a drawing shows no radical dot; the label would not match it
    for q, why in _ODD:
        if m.HasSubstructMatch(q):
            raise ValueError(why)  # joins of real pieces can make chemistry a chemist sees at once
    from gen2.ms_label import dative_to_single
    m = dative_to_single(m)  # metal-ligand bonds drawn and labelled as plain single bonds (LABEL_DATIVE_SINGLE)
    import html
    for a in m.GetAtoms():
        if a.HasProp('atomLabel') and a.GetProp('atomLabel').strip() == '' :
            a.ClearProp('atomLabel')  # CXSMILES '$;;;$' leaves empty labels; RDKit would then print every 'C'
    for a in m.GetAtoms():  # R groups and labels written on dummies (R, Ar, CnH2n+1 ...): drawn as text
        if a.GetAtomicNum() == 0 and (a.GetIsotope() or (a.HasProp('atomLabel') and a.GetProp('atomLabel') not in ('', '*'))):
            lab = html.unescape(a.GetProp('atomLabel')) if a.HasProp('atomLabel') else ''
            lab = lab if lab not in ('', '*') else 'R'
            a.SetProp('atomLabel', lab); a.SetProp('_v2text', lab); a.SetProp('molFileAlias', lab)
            if not a.GetIsotope():
                a.SetIsotope(1)
    return m


P_TEXT = 0.65  # share of drawings where leaf groups may be written as text (OMe, CO2Me, C8H17, Ph ...)


def sample(cx, rng, renderer=None, target_input_bond=None, meta=None):
    m = parse(cx)
    renderer = renderer or rng.choices(list(RENDER_W), list(RENDER_W.values()))[0]
    n_text = 0
    if renderer != 'obabel' and rng.random() < P_TEXT:  # Open Babel would expand aliases itself
        from gen2 import abbrev
        groups = abbrev.choose(m, abbrev.protect_set(m), rng, p=rng.choice([0.4, 0.7, 1.0]))
        if groups:
            m = abbrev.collapse(m, groups)
            n_text = len(groups)
    srus = layout.sru_info(m)
    from gen2 import chemist
    r = chemist.best_chemist(m, rng) if rng.random() < 0.93 else None
    if r is not None and layout.upright_wanted(m, srus) and layout.tilt_pen(r[1], srus) + layout.end_pen(m, r[1]) > 0:
        r = None  # a main-chain bracket would lie on its side: try the other layouts
    if r is not None and r[0] < 6:
        eng, xy, q = 'chemist', r[1], r[0]
        if rng.random() < 0.08:
            xy = xy * np.array([1, -1])
    else:
        eng, xy, q = layout.best_layout(m, rng, n=rng.choice([2, 3, 4]))
        if r is not None and r[0] < q:
            eng, xy, q = 'chemist', r[1], r[0]
    if q >= 8:
        raise ValueError(f'layout q={q:.1f}')
    if layout.upright_wanted(m, srus) and layout.end_pen(m, xy) > 0:
        raise ValueError('end direction')  # an open chain end leaving sideways or upward from a branch
    xy = _bend_linear(m, xy)
    if n_text:
        from gen2 import abbrev
        abbrev.label_texts(m, xy, rng)
    if renderer != 'obabel' and rng.random() < 0.3:  # some papers write terminal methyls as CH3 / H3C
        from gen2 import abbrev
        abbrev.methyl_texts(m, xy, rng)
    # pixel scale: choose image long side like real crops, then bond px; bond at model input concentrated 18-34 px
    n_heavy = m.GetNumAtoms()
    span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 2.0) + 2.5
    if target_input_bond is None:
        target_input_bond = rng.triangular(14, 40, 25)
    # final image is stretched to 384 on the long side (approx): bond_px_final = target * long/384
    bond_px = rng.uniform(22, 42)
    st = render.sample_style(rng, bond_px)
    out = render.RENDERERS[renderer](m, xy, bond_px, rng, st)
    img, px = out[0], np.asarray(out[1], dtype=float)
    if renderer != "rdkit" and not (ink_ok(img, px, m) and bbox_ok(img, px, bond_px)):
        raise ValueError(f'fit {renderer}')
    if renderer != 'rdkit':  # RDKit gives its own drawing coordinates; the others are fitted to their SVG
        if not ink_explained(img, px, m, bond_px):
            raise ValueError(f'fit explain {renderer}')
        if not bonds_inked(img, px, m, bond_px):
            raise ValueError(f'fit bonds {renderer}')
        if not ends_clear(img, px, m, bond_px):
            raise ValueError(f'fit ends {renderer}')
    # pad canvas (room for brackets / counts)
    pad = int(bond_px * rng.uniform(0.9, 1.6))
    W, H = img.size
    canvas = Image.new('RGB', (W + 2 * pad, H + 2 * pad), 'white')
    canvas.paste(img, (pad, pad))
    px = px + pad
    labels = [(a, c, lab) for a, c, lab in srus]
    shown = [a.GetAtomicNum() not in (0, 6) or a.HasProp('_v2text') for a in m.GetAtoms()]  # atoms drawn as text
    # brackets as thick and as dark as the bonds really are (black brackets next to grey bonds)
    lw, ink = _stroke_px(canvas, px, m)
    lw = lw or 1.0
    brackets, counts, bst = overlay.place_brackets(canvas, px, labels, bond_px, lw, rng, xy, labelled=shown, ink=ink,
                                                    upright=layout.upright_wanted(m, srus))
    if bracket_clash(m, px, bst.get('segs', []), bond_px):
        raise ValueError('bracket clash')
    if _in_ring(m, px, [c for _, c in counts]):
        raise ValueError('count in ring')  # an index inside a ring reads as the ring's
    if text_clash(m, px, bond_px, bst.get('segs', []), [c for _, c in counts]):
        raise ValueError('text overlap')  # two atom labels on top of each other, or a bracket / count on a label
    words = []
    if meta and meta.get('word'):
        # word between the first two units' brackets (above the shared bond) or above the drawing
        wxy, cands = _word_xy(px, brackets, bond_px)
        words.append(overlay.place_word(canvas, meta['word'], wxy, bond_px * rng.uniform(0.5, 0.7), rng, cands))
    ring_bond = None
    if meta and meta.get('closed'):  # cyclic: ring line around the bracket joins the two open ends
        from gen2 import loop
        canvas, px, counts, brackets, words, ring_bond, lstyle = loop.draw_loop(canvas, px, m, counts, brackets, bond_px,
                                                                                lw, ink, rng, words=words)
    canvas, px, extra = degrade.finish(canvas, px, bond_px, rng, counts=counts, brackets=brackets, words=words)
    counts, brackets, words = extra
    canvas, px, counts, brackets, words = cap_aspect(canvas, px, counts, brackets, words, rng.uniform(1.4, 2.2))
    ib = _input_bond(canvas, px, m)
    if ib < 9:
        raise ValueError('too small at input')
    if target_input_bond < ib:  # white margin so the bond at the model's input follows the real crops (18-34 px)
        canvas, px, counts, brackets, words = pad_to(canvas, px, counts, brackets, words, min(ib / target_input_bond, 3.0), rng)
    if not counts_ok(bst.get('bk_unit', []), bst.get('count_unit', []), brackets, counts, canvas.size):
        raise ValueError('count ambiguous')
    dm = Chem.RWMol(m)
    for a in dm.GetAtoms():
        if a.GetAtomicNum() == 0 and not a.HasProp('_v2text'):
            a.SetIsotope(0)  # an open end '*'; labelled dummies keep their text token
    Chem.ClearMolSubstanceGroups(dm)
    lab = graph_label(dm, px, canvas.size, ring_bond=ring_bond, brackets=brackets, words=words, counts=counts)
    info = dict(layout=eng, q=round(float(q), 2), renderer=renderer, n_text=n_text, bond_px=round(bond_px, 1), size=canvas.size,
                input_bond=round(_input_bond(canvas, px, m), 1), style={k: v for k, v in st.items() if k != 'font_file'},
                bracket={k: v for k, v in bst.items() if k in ('shape', 'tall')})
    if ring_bond is not None:
        info['loop'] = lstyle
    return canvas, lab, info


def counts_ok(bk_unit, count_unit, brackets, counts, size):
    """The decoder (ms_graph) gives each count to the unit of its nearest bracket, closest pairs first, each count and
    unit used once, distances in fractions of width and height as in the label. True when that reading gives every count
    to the unit it was drawn for."""
    W, H = size
    if len(counts) < 2:
        return True
    pairs = []
    for c, (_, (cx, cy)) in enumerate(counts):
        for b, (_, _, (bx, by)) in enumerate(brackets):
            pairs.append((((bx - cx) / W) ** 2 + ((by - cy) / H) ** 2, c, bk_unit[b]))
    got, used = {}, set()
    for _, c, k in sorted(pairs):
        if c not in used and k not in got:
            got[k] = c; used.add(c)
    return all(got.get(k) == c for c, k in enumerate(count_unit))


def ink_ok(img, px, m, thr=0.9):
    a = np.asarray(img.convert('L'))
    H, W = a.shape
    ok = n = 0
    for at in m.GetAtoms():
        if at.GetSymbol() != 'C' or at.GetDegree() < 2:
            continue
        x, y = px[at.GetIdx()]
        x0, x1, y0, y1 = int(round(x)) - 2, int(round(x)) + 3, int(round(y)) - 2, int(round(y)) + 3
        n += 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        if a[y0:y1, x0:x1].min() < 215:
            ok += 1
    return n == 0 or ok / n >= thr


def _word_xy(px, brackets, bond_px):
    """Spots for a co / ran / alt word: right above or below the gap between two units' brackets (the shared bond, or
    the closest pair of brackets on different bonds), never far from them (a word floating above the
    drawing gives the picture away)."""
    pts = {}
    for i, o, c in brackets:
        pts.setdefault(frozenset((i, o)), []).append(np.array(c))
    pair = [v for v in pts.values() if len(v) >= 2]
    if pair:
        mid = (pair[0][0] + pair[0][1]) / 2
    else:
        P = [np.array(c) for _, _, c in brackets]
        best = None
        for x in range(len(P)):
            for y in range(x + 1, len(P)):
                dd = np.linalg.norm(P[x] - P[y])
                if dd > 0.3 * bond_px and (best is None or dd < best[0]):
                    best = (dd, (P[x] + P[y]) / 2)
        mid = best[1] if best else px.mean(0)
    cands = []
    for k in (0.75, 1.0, 1.3, 1.6):
        for sgn in (-1, 1):  # above first
            for dx in (0.0, -0.35, 0.35):
                cands.append((mid[0] + dx * bond_px, mid[1] + sgn * k * bond_px))
    return cands[0], cands[1:]


def _stroke_px(img, px, m):
    """Median width (px) of single-bond lines, measured across the middle of bonds between two plain carbons."""
    g = np.asarray(img.convert('L')).astype(int)
    H, W = g.shape
    ws, pk = [], []
    for b in m.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6 or a1.HasProp('_v2text') or a2.HasProp('_v2text'):
            continue
        p, q = px[a1.GetIdx()], px[a2.GetIdx()]
        d = q - p; L = np.hypot(*d)
        if L < 6:
            continue
        n = np.array([-d[1], d[0]]) / L
        c = (p + q) / 2
        prof = []
        for t in np.arange(-6, 6.01, 0.5):
            x, y = (c + n * t).round().astype(int)
            prof.append(g[y, x] if 0 <= x < W and 0 <= y < H else 255)
        prof = np.array(prof)
        dark = (255 - prof) / 255.0
        if dark.max() > 0.1:
            ws.append(dark.sum() * 0.5 / dark.max())  # area / peak: a width that also counts grey anti-aliasing
            pk.append(dark.max())
        if len(ws) >= 12:
            break
    if not ws:
        return None, None
    if np.median(pk) < 0.3:
        raise ValueError('faint bonds')  # hairline grey bonds
    return float(np.median(ws)), int(g.min())


def _in_ring(m, px, pts):
    """Any point inside a ring polygon (even-odd rule; ring atoms come in ring order)."""
    for r in m.GetRingInfo().AtomRings():
        P = px[list(r)]
        for x, y in pts:
            inside = False
            for k in range(len(P)):
                (x1, y1), (x2, y2) = P[k], P[k - 1]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
            if inside:
                return True
    return False


def _bend_linear(m, xy):
    """A carbon with two bonds in one straight line: RDKit then prints its 'C' and a chemist reads a divalent carbon
    . Move it sideways a little so the chain bends."""
    xy = np.array(xy, dtype=float)
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetDegree() != 2 or a.HasProp('_v2text') or a.IsInRing():
            continue
        i = a.GetIdx(); j, k = [n.GetIdx() for n in a.GetNeighbors()]
        u, v = xy[j] - xy[i], xy[k] - xy[i]
        c = float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        if c < -0.985:  # within ~10 degrees of straight
            d = xy[k] - xy[j]; n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            xy[i] = xy[i] + n * 0.3
    return xy


def _seg_dist(a, b, c, e):
    def pd(p, q, r):
        qr = r - q; L2 = float(qr @ qr) or 1.0
        t = np.clip((p - q) @ qr / L2, 0, 1)
        return float(np.linalg.norm(q + t * qr - p))
    return min(pd(a, c, e), pd(b, c, e), pd(c, a, b), pd(e, a, b))


def _label_boxes(m, px, bond_px):
    """Rough box (x0, y0, x1, y1) of every atom drawn as text, from the text and its side, in bond units (letters about
    0.6 bond high, as the renderers draw them). Left-side forms (H3C, MeO2C) end at the atom; the others start there."""
    h = 0.6 * bond_px
    out = []
    for a in m.GetAtoms():
        i = a.GetIdx()
        nbs = [n.GetIdx() for n in a.GetNeighbors()]
        dx = float(np.mean([px[n][0] - px[i][0] for n in nbs])) if nbs else 0.0
        if a.HasProp('_v2text'):
            t = a.GetProp('_v2text')
            left = bool(nbs) and px[i][0] < px[nbs[0]][0] - 0.3 * bond_px
            ups = [k for k, c in enumerate(t) if c.isupper()]
            k0 = (ups[-1] if ups else len(t) - 1) if left else 0
        elif a.GetAtomicNum() not in (0, 1, 6):
            sym, nh = a.GetSymbol(), a.GetTotalNumHs()
            hs = ('H' + (str(nh) if nh > 1 else '')) if nh else ''
            if hs and dx > 0.2 * bond_px:  # bonds go right: H written on the left (HO-, H2N-)
                t, k0 = hs + sym, len(hs)
            else:
                t, k0 = sym + hs, 0
        else:
            continue
        wd = [0.45 * h if c.isdigit() or c in '+-' else (0.45 * h if c.islower() else 0.62 * h) for c in t]
        x0 = px[i][0] - sum(wd[:k0]) - wd[k0] / 2
        out.append((i, (x0, px[i][1] - h / 2, x0 + sum(wd), px[i][1] + 0.6 * h)))
    return out


def text_clash(m, px, bond_px, segs, count_xy):
    """True when two atom labels overlap, or a bracket line or a count runs into a label ."""
    bx = _label_boxes(m, px, bond_px)
    tol = 0.06 * bond_px
    for x in range(len(bx)):
        for y in range(x + 1, len(bx)):
            a, b = bx[x][1], bx[y][1]
            if min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol:
                return True
    for a, b, *_ in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        pts = [a + (b - a) * t for t in np.linspace(0, 1, 25)]
        for _, (x0, y0, x1, y1) in bx:
            if any(x0 - 1 < p[0] < x1 + 1 and y0 - 1 < p[1] < y1 + 1 for p in pts):
                return True
    r = 0.22 * bond_px
    for cx, cy in count_xy:
        for _, (x0, y0, x1, y1) in bx:
            if x0 - r < cx < x1 + r and y0 - r < cy < y1 + r:
                return True
    return False


def bracket_clash(m, px, segs, bond_px):
    """True when a bracket line passes over an atom or crosses a bond other than its own."""
    from gen2.layout import _cross
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    # two brackets touching or crossing each other
    for x in range(len(segs)):
        for y in range(x + 1, len(segs)):
            a1, b1 = segs[x][:2]; a2, b2 = segs[y][:2]
            if _cross(a1, b1, a2, b2) or _seg_dist(a1, b1, a2, b2) < max(4.0, 0.18 * bond_px):
                return True
    for a, b, i, o in segs:
        ab = b - a
        L2 = float(ab @ ab) or 1.0
        for k in range(len(px)):
            if k in (i, o):
                continue
            t = np.clip((px[k] - a) @ ab / L2, 0, 1)
            if np.linalg.norm(a + t * ab - px[k]) < 0.3 * bond_px:
                return True
        for x, y in bonds:
            if {x, y} == {i, o}:
                continue
            if _cross(a, b, px[x], px[y]):
                return True
    return False


def _input_bond(canvas, px, m):
    """Median bond length in pixels after the model's stretch to 384 x 384."""
    W, H = canvas.size
    L = [np.hypot((px[b.GetBeginAtomIdx()][0] - px[b.GetEndAtomIdx()][0]) * 384 / W,
                  (px[b.GetBeginAtomIdx()][1] - px[b.GetEndAtomIdx()][1]) * 384 / H) for b in m.GetBonds()]
    return float(np.median(L)) if L else 0.0


def cap_aspect(canvas, px, counts, brackets, words, amax):
    """Pad the short side with white so that long/short <= amax (the model stretches every image to a square)."""
    W, H = canvas.size
    if max(W, H) / min(W, H) <= amax:
        return canvas, px, counts, brackets, words
    if W > H:
        nW, nH = W, int(math.ceil(W / amax)); dx, dy = 0, (nH - H) // 2
    else:
        nW, nH = int(math.ceil(H / amax)), H; dx, dy = (nW - W) // 2, 0
    c = Image.new('RGB', (nW, nH), 'white'); c.paste(canvas, (dx, dy))
    sh = np.array([dx, dy], dtype=float)
    px = px + sh
    counts = [(t, (x + dx, y + dy)) for t, (x, y) in counts]
    words = [(t, (x + dx, y + dy)) for t, (x, y) in words]
    brackets = [(i, o, (x + dx, y + dy)) for i, o, (x, y) in brackets]
    return c, px, counts, brackets, words


def ends_clear(img, px, m, bond_px):
    """The line of a chain end (open end or plain terminal atom) stops at the atom: blank paper just beyond it. A fit
    shifted along the chain puts an end atom inside the drawing."""
    g = np.asarray(img.convert('L'))
    H, W = g.shape
    for a in m.GetAtoms():
        if a.GetDegree() != 1 or a.HasProp('_v2text') or a.GetAtomicNum() not in (0, 6):
            continue
        i, j = a.GetIdx(), a.GetNeighbors()[0].GetIdx()
        u = px[i] - px[j]; L = np.hypot(*u)
        if L < 1e-6:
            continue
        u = u / L
        for f in (0.3, 0.45):
            x, y = (px[i] + u * f * bond_px).round().astype(int)
            if 1 <= x < W - 1 and 1 <= y < H - 1 and g[y - 1:y + 2, x - 1:x + 2].min() < 160:
                return False
    return True


def bonds_inked(img, px, m, bond_px):
    """Every bond of the label has ink along its middle part (a fit shifted by one zigzag step puts some bonds on
    blank paper). Small drawings must have all bonds inked, larger ones 92 %."""
    g = np.asarray(img.convert('L'))
    H, W = g.shape
    w = max(2, int(round(0.12 * bond_px)))
    nb = ok = 0
    for b in m.GetBonds():
        p, q = px[b.GetBeginAtomIdx()], px[b.GetEndAtomIdx()]
        hits = 0
        for t in (0.35, 0.42, 0.5, 0.58, 0.65):
            x, y = (p + t * (q - p)).round().astype(int)
            win = g[max(0, y - w):max(0, y + w + 1), max(0, x - w):max(0, x + w + 1)]
            if win.size and win.min() < 235:  # thin anti-aliased lines (CDK) are light grey
                hits += 1
        nb += 1
        ok += hits >= 4
    if nb == 0:
        return True
    return ok == nb if nb <= 8 else ok / nb >= 0.92


def ink_explained(img, px, m, bond_px, thr=0.97):
    """Nearly all ink lies on a bond of the label or around an atom (its text): a fit at the wrong scale or offset
    (a zigzag fitted one period off, a chain compressed to half) leaves part of the drawing unexplained."""
    a = np.asarray(img.convert('L')) < 200
    ys, xs = np.nonzero(a)
    if not len(xs):
        return False
    if len(xs) > 40000:
        k = np.random.default_rng(0).choice(len(xs), 40000, replace=False); xs, ys = xs[k], ys[k]
    P = np.stack([xs, ys], 1).astype(float)
    near = np.zeros(len(P), bool)
    for at in m.GetAtoms():  # atom text (O, NH, OMe, C8H17 ...) and the end of each bond
        r = bond_px * (0.45 if at.GetSymbol() == 'C' and not at.HasProp('_v2text') else
                       0.75 + 0.22 * len(at.GetProp('_v2text')) if at.HasProp('_v2text') else 0.75)
        near |= ((P - px[at.GetIdx()]) ** 2).sum(1) < r * r
    for b in m.GetBonds():
        p, q = px[b.GetBeginAtomIdx()], px[b.GetEndAtomIdx()]
        d = q - p; L2 = float(d @ d) or 1.0
        t = np.clip(((P - p) @ d) / L2, 0, 1)
        near |= ((P - (p + t[:, None] * d)) ** 2).sum(1) < (bond_px * 0.3) ** 2
    return near.mean() >= thr


def bbox_ok(img, px, bond_px, tol=0.3):
    """Every atom lies inside the ink's bounding box (a fit shifted by one zigzag period puts an end atom outside)."""
    a = np.asarray(img.convert('L')) < 200
    ys, xs = np.nonzero(a)
    if not len(xs):
        return False
    lo = np.array([xs.min(), ys.min()]) - tol * bond_px
    hi = np.array([xs.max(), ys.max()]) + tol * bond_px
    return bool((px >= lo).all() and (px <= hi).all())


def pad_to(canvas, px, counts, brackets, words, k, rng):
    W, H = canvas.size
    nW, nH = int(W * k), int(H * k)
    dx, dy = int(rng.uniform(0.2, 0.8) * (nW - W)), int(rng.uniform(0.2, 0.8) * (nH - H))
    c = Image.new('RGB', (nW, nH), 'white'); c.paste(canvas, (dx, dy))
    return (c, px + np.array([dx, dy], dtype=float), [(t, (x + dx, y + dy)) for t, (x, y) in counts],
            [(i, o, (x + dx, y + dy)) for i, o, (x, y) in brackets], [(t, (x + dx, y + dy)) for t, (x, y) in words])
