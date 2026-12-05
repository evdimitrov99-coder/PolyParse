"""2D coordinates without touching RDKit's process-global CoordGen preference (LPG defect 13).

CoordGen depictions come from ``rdCoordGen.AddCoords`` (a per-call API). RDKit's own depictor is used with
the preference off; if other code in the process has switched the preference on, it is switched off for the
call under a lock and restored, so concurrent callers never see each other's setting.
"""
from __future__ import annotations

import threading

from rdkit.Chem import rdCoordGen, rdDepictor

_LOCK = threading.Lock()


def rdkit_coords(mol, coord_map=None) -> None:
    """RDKit depictor coordinates (``coord_map``: fixed atom positions), never CoordGen."""
    with _LOCK:
        previous = rdDepictor.GetPreferCoordGen()
        try:
            if previous:
                rdDepictor.SetPreferCoordGen(False)
            if coord_map:
                rdDepictor.Compute2DCoords(mol, coordMap=coord_map, canonOrient=False)
            else:
                rdDepictor.Compute2DCoords(mol)
        finally:
            if previous:
                rdDepictor.SetPreferCoordGen(True)


def coordgen_coords(mol) -> None:
    """CoordGen coordinates (cleaner rings and macrocycles)."""
    rdCoordGen.AddCoords(mol)
