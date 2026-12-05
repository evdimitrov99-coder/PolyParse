"""Renderers for v2. Each takes a display molecule with our 2D coords (bond length 1, y up) and returns
(PIL RGB image, Nx2 pixel coords of every atom). Brackets / index text / end styles are drawn later on the raster."""
import io, math, random
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D
import resvg_py


def svg_png(svg, scale=1.0):
    b = resvg_py.svg_to_bytes(svg_string=svg, zoom=float(scale), background='white')
    return Image.open(io.BytesIO(bytes(b))).convert('RGB')
from gen2 import svgfit

from gen2 import fonts as _fonts
FONTS_TTF = _fonts.files('sans') + _fonts.files('serif')
FONT_FAMILIES = _fonts.families()


def with_coords(m, xy):
    m = Chem.Mol(m)
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    conf.Set3D(False)
    for i, (x, y) in enumerate(xy):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), 0.0))
    m.AddConformer(conf, assignId=True)
    return m


def _no_either(mb):
    """RDKit writes bond stereo 3 ('either') on stereo-capable double bonds without a set geometry; Indigo and
    Open Babel then draw them crossed, which papers never do. Write 0."""
    lines = mb.split('\n')
    if len(lines) < 4:
        return mb
    na, nb = int(lines[3][:3]), int(lines[3][3:6])
    for k in range(4 + na, 4 + na + nb):
        L = lines[k]
        if len(L) >= 12 and L[6:9].strip() == '2' and L[9:12].strip() == '3':
            lines[k] = L[:9] + '  0' + L[12:]
    return '\n'.join(lines)


def molblock(m, xy):
    from gen2.layout import plain
    mm = with_coords(plain(m), xy)
    for b in mm.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            b.SetStereo(Chem.BondStereo.STEREONONE); b.SetBondDir(Chem.BondDir.NONE)
    try:
        return _no_either(Chem.MolToMolBlock(mm, kekulize=True))
    except Exception:
        return _no_either(Chem.MolToMolBlock(mm, kekulize=False))


# ---------------- RDKit ----------------
def render_rdkit(m, xy, bond_px, rng, st):
    from gen2.layout import plain
    mm = with_coords(plain(m), xy)
    try:
        Chem.Kekulize(mm, clearAromaticFlags=False)
    except Exception:
        pass
    d = rdMolDraw2D.MolDraw2DCairo(-1, -1)
    o = d.drawOptions()
    o.fixedBondLength = bond_px
    o.scalingFactor = bond_px
    o.padding = 0.05
    o.bondLineWidth = st['line_px']
    o.scaleBondWidth = False
    o.multipleBondOffset = st.get('dbl_off', 0.15)
    if st.get('rd_font_file'):
        o.fontFile = st['font_file']
    o.minFontSize = int(st['font_px']); o.maxFontSize = int(st['font_px']) + 2
    o.baseFontSize = st.get('rd_base_font', 0.6)
    o.annotationFontScale = 0.6
    o.additionalAtomLabelPadding = st.get('label_pad', 0.05)
    if not st['colour']:
        o.useBWAtomPalette()
    o.addStereoAnnotation = False
    o.prepareMolsBeforeDrawing = False
    o.includeRadicals = False
    for i, a in enumerate(mm.GetAtoms()):
        if a.HasProp('_v2label'):
            o.atomLabels[i] = a.GetProp('_v2label')
    o.includeChiralFlagLabel = False
    o.unspecifiedStereoIsUnknown = False
    d.DrawMolecule(mm)
    px = np.array([[d.GetDrawCoords(i).x, d.GetDrawCoords(i).y] for i in range(mm.GetNumAtoms())])
    d.FinishDrawing()
    img = Image.open(io.BytesIO(d.GetDrawingText())).convert('RGB')
    return img, px


# ---------------- generic SVG path ----------------
def _bonds(m):
    return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]


def _raster_svg(svg, xy, bonds, scale_out=1.0):
    segs = svgfit.segments(svg)
    s, t, res, hit = svgfit.fit_vote(xy, segs, bonds)
    img = svg_png(svg, scale_out)
    px = (s * (xy * np.array([1, -1])) + t) * scale_out
    return img, px, res, hit


# ---------------- CDK ----------------
def render_cdk(m, xy, bond_px, rng, st):
    from gen2 import cdkbridge
    mb = molblock(m, xy)
    svg = cdkbridge.depict_svg(mb, zoom=1.0, colors=st['colour'], font=(st['font_family'], 13),
                               bond_width=st.get('cdk_stroke', None), terminal_carbons=False)
    # CDK default bond length in px at zoom 1 ~ 26; we rescale on rasterisation
    segs = svgfit.segments(svg)
    s, t, res, hit = svgfit.fit_vote(xy, segs, _bonds(m))
    k = bond_px / s
    img = svg_png(svg, k)
    px = (s * (xy * np.array([1, -1])) + t) * k
    return img, px, res, hit


# ---------------- Indigo ----------------
_IND = None
def render_indigo(m, xy, bond_px, rng, st):
    global _IND
    from indigo import Indigo
    from indigo.renderer import IndigoRenderer
    if _IND is None:
        _IND = (Indigo(),)
        _IND = (_IND[0], IndigoRenderer(_IND[0]))
    ind, r = _IND
    ind.setOption('render-output-format', 'svg')
    ind.setOption('render-bond-length', float(bond_px))
    ind.setOption('render-relative-thickness', float(st.get('ind_thick', 1.0)))
    ind.setOption('render-coloring', bool(st['colour']))
    ind.setOption('render-label-mode', st.get('ind_label_mode', 'hetero'))
    ind.setOption('render-margins', 10, 10)
    ind.setOption('render-stereo-style', 'none')
    ind.setOption('render-implicit-hydrogens-visible', True)
    ind.setOption('render-valences-visible', False)  # else Indigo writes '(IV)' next to an Si/P/S with an odd valence
    im = ind.loadMolecule(molblock(m, xy))
    for a in m.GetAtoms():
        if a.HasProp('_v2text'):
            im.getAtom(a.GetIdx()).resetAtom(a.GetProp('_v2text'))  # an Indigo pseudoatom: drawn as the text
    svg = bytes(r.renderToBuffer(im)).decode()
    return _raster_svg(svg, xy, _bonds(m))


# ---------------- Open Babel ----------------
def render_obabel(m, xy, bond_px, rng, st):
    from openbabel import pybel
    ob = pybel.readstring('mol', molblock(m, xy))
    opts = {'P': '1000'}
    svg = ob.write('svg', opt={'C': None} if st['colour'] else {'C': None, 'u': None})  # u: black atoms  # without C, Open Babel writes CH3 at every chain end, open ends too
    segs = svgfit.segments(svg)
    s, t, res, hit = svgfit.fit_vote(xy, segs, _bonds(m))
    k = bond_px / s
    img = svg_png(svg, k)
    px = (s * (xy * np.array([1, -1])) + t) * k
    return img, px, res, hit


RENDERERS = {'rdkit': render_rdkit, 'cdk': render_cdk, 'indigo': render_indigo, 'obabel': render_obabel}


def sample_style(rng, bond_px):
    fi = rng.randrange(len(FONTS_TTF))
    return {
        'font_file': FONTS_TTF[fi],
        'font_family': rng.choice(FONT_FAMILIES),
        'font_px': max(9, int(bond_px * rng.uniform(0.45, 0.75))),
        'line_px': max(1, round(rng.choice([1.0, 1.5, 2.0, 2.3, 2.5, 3.0]) * bond_px / 30)),
        'colour': rng.random() < 0.15,  # heteroatoms are rarely coloured
        'rd_font_file': rng.random() < 0.5,
        'rd_base_font': rng.uniform(0.5, 0.8),
        'dbl_off': rng.uniform(0.12, 0.2),
        'ind_thick': rng.uniform(0.8, 1.6),
        'ind_label_mode': 'hetero',  # 'terminal-hetero' writes CH3 at open ends as well
        # CDK stroke in its own units (bond ~26): aim at 1.25-2.6 px on the page, never a hairline
        'cdk_stroke': max(1.25, rng.uniform(1.0, 2.6) * bond_px / 30) * 26 / bond_px,
    }
