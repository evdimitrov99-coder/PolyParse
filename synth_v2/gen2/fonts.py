"""Font files on Linux (dev) and Windows (production)."""
import os, glob

_LINUX = {'sans': ['/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                   '/usr/share/fonts/truetype/freefont/FreeSans.ttf', '/usr/share/fonts/opentype/inter/Inter-Regular.otf'],
          'serif': ['/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/freefont/FreeSerif.ttf'],
          'italic': ['/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',
                     '/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf']}
_WD = os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')
_WIN = {'sans': ['arial.ttf', 'calibri.ttf', 'segoeui.ttf', 'tahoma.ttf', 'verdana.ttf', 'helvetica.ttf'],
        'serif': ['times.ttf', 'cambria.ttc', 'georgia.ttf', 'pala.ttf'],
        'italic': ['ariali.ttf', 'timesi.ttf', 'calibrii.ttf', 'georgiai.ttf']}


def files(kind):
    out = [p for p in _LINUX[kind] if os.path.exists(p)]
    out += [os.path.join(_WD, f) for f in _WIN[kind] if os.path.exists(os.path.join(_WD, f))]
    return out


FAMILIES_LINUX = ['Liberation Sans', 'Liberation Serif', 'DejaVu Sans', 'FreeSans', 'FreeSerif', 'Inter']
FAMILIES_WIN = ['Arial', 'Times New Roman', 'Calibri', 'Segoe UI', 'Tahoma', 'Verdana', 'Georgia', 'Cambria']


def families():
    return FAMILIES_WIN if os.name == 'nt' else FAMILIES_LINUX
