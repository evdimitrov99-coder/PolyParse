"""CDK via JPype: layout and depiction."""
import jpype, jpype.imports, os
JAR = os.path.join(os.path.dirname(__file__), '..', 'lib', 'cdk.jar')
if not os.environ.get('JAVA_HOME') and os.name == 'nt':  # Windows: java on PATH is only Oracle's stub
    import glob
    _jdk = sorted(glob.glob(r'C:\Program Files\Java\jdk-*'))
    if _jdk:
        os.environ['JAVA_HOME'] = _jdk[-1]
if not jpype.isJVMStarted():
    jpype.startJVM('-Djava.awt.headless=true', classpath=[JAR])
from java.io import StringReader
from org.openscience.cdk.silent import SilentChemObjectBuilder, AtomContainer
from org.openscience.cdk.io import MDLV2000Reader
from org.openscience.cdk.layout import StructureDiagramGenerator
from org.openscience.cdk.depict import DepictionGenerator
from java.awt import Color, Font
import numpy as np
_B = SilentChemObjectBuilder.getInstance()


def read_molblock(mb):
    r = MDLV2000Reader(StringReader(mb))
    m = r.read(AtomContainer())
    from javax.vecmath import Point2d
    for i in range(m.getAtomCount()):
        a = m.getAtom(i)
        if a.getPoint2d() is None and a.getPoint3d() is not None:
            p = a.getPoint3d(); a.setPoint2d(Point2d(p.x, p.y))
    return m


def layout(mb):
    m = read_molblock(mb)
    for i in range(m.getAtomCount()):
        m.getAtom(i).setPoint2d(None)
    sdg = StructureDiagramGenerator()
    sdg.generateCoordinates(m)
    return np.array([[float(m.getAtom(i).getPoint2d().x), float(m.getAtom(i).getPoint2d().y)] for i in range(m.getAtomCount())])


def depict_svg(mb, zoom=1.0, colors=False, font=None, bond_width=None, terminal_carbons=False, pad=None, fill_to_fit=False):
    m = read_molblock(mb)
    dg = (DepictionGenerator(Font(font[0], Font.PLAIN, int(font[1]))) if font is not None else DepictionGenerator()).withZoom(float(zoom))
    if colors:
        dg = dg.withAtomColors()
    if terminal_carbons:
        dg = dg.withTerminalCarbons()
    if pad is not None:
        dg = dg.withMargin(float(pad))
    if bond_width is not None:
        from org.openscience.cdk.renderer.generators.standard import StandardGenerator
        dg = dg.withParam(StandardGenerator.StrokeRatio, jpype.JDouble(bond_width))
    d = dg.depict(m)
    return str(d.toSvgStr('px'))
