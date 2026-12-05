"""Polymer structure (identity) and polymer sample (batch) contracts.

The structure is the chain model of the NMR analyzer ``PolymerSpec`` (D4): building blocks with
``*`` attachment points (ends, repeat units, linkers, a core for stars, a closure for rings, side
ends for brushes), the backbone sequence and the side chains. It says *what* the chain is made of.
It never holds numbers: DPn, Mn, Mw, Đ and end-group fractions belong to a ``PolymerSample``, because
two batches of mPEG-N3 (2 kDa and 5 kDa) are the same chemistry and different samples.

``count`` on a unit is display text for the drawing only (the subscript at the bracket). The NMR
analyzer's quantitative fields (``PolymerBlock.known_dp``, ``PolymerSpec.expected_dp``) are read by
``split_nmr_spec`` into a sample; its fitting-only fields (``species``, ``monomer_of``,
``assume_per_chain``) are not part of the chain and are rejected with a clear message.
"""
from __future__ import annotations

import hashlib
import json

from typing import Any, Literal

from pydantic import Field

from synth.lp3poly._shim import Refusal
from synth.lp3poly._shim import Contract

PolymerPartKind = Literal["alpha", "omega", "unit", "linker", "core", "closure", "side_end"]
BlockArrangement = Literal["statistical", "random", "alternating", "gradient"]


class PolymerPart(Contract):
    """One building block. '*' count: alpha/omega/side_end 1; unit, linker, closure 2 (the '*' with
    the lowest atom index is the head, towards alpha); a branch unit 3 (head, tail, side chain); core
    >= 2 (one per arm). Every '*' has exactly one single bond."""
    name: str = Field(min_length=1, max_length=40)
    kind: PolymerPartKind
    smiles: str = Field(min_length=2, max_length=2000)
    count: str | None = Field(default=None, min_length=1, max_length=12,
                              description="Units only, display: the bracket subscript as drawn.")
    includes_unit: str | None = Field(default=None, description="alpha/omega/linker/closure: the part contains "
                                      "the terminal repeat unit of this name (it counts as one such unit).")
    residues: dict[str, str] = Field(default_factory=dict, description="Abbreviated residues: an isotope-labelled "
                                     "dummy [k*] drawn as residues['k'] (e.g. ODN). Such a part has no molar mass.")
    note: str | None = None


class PolymerBlock(Contract):
    name: str = Field(min_length=1, max_length=40)
    units: tuple[str, ...] = Field(min_length=1)
    arrangement: BlockArrangement | None = None
    note: str | None = None


class PolymerSideChain(Contract):
    name: str = Field(min_length=1, max_length=40)
    on: str
    units: tuple[str, ...] = Field(min_length=1)
    end: str | None = None
    note: str | None = None


class PolymerSpec(Contract):
    name: str = Field(min_length=1, max_length=80)
    parts: tuple[PolymerPart, ...] = Field(min_length=1)
    sequence: tuple[PolymerBlock | str, ...] | None = None
    side_chains: tuple[PolymerSideChain, ...] = ()
    note: str | None = None

    def part(self, name: str) -> PolymerPart:
        for p in self.parts:
            if p.name == name:
                return p
        raise Refusal("POLYMER_PART_UNKNOWN", f"no part named {name!r} in {self.name!r}", field="part")



# ---------------------------------------------------------------- canonical key
def polymer_key(spec: PolymerSpec) -> str:
    """Identity of the chain chemistry: parts (kind, canonical SMILES with '*', includes_unit, residue
    labels), sequence and side chains. Display text (counts, notes, the spec name) is excluded, so a
    drawing change never changes identity; batch numbers are not part of the spec at all."""
    from rdkit import Chem, rdBase

    def canon(smiles: str) -> str:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else smiles

    data: dict[str, Any] = {
        "parts": [{"name": p.name, "kind": p.kind, "smiles": canon(p.smiles), "includes_unit": p.includes_unit,
                   "residues": dict(sorted(p.residues.items()))} for p in spec.parts],
        "sequence": None if spec.sequence is None else [
            item if isinstance(item, str) else {"block": item.name, "units": list(item.units),
                                                "arrangement": item.arrangement} for item in spec.sequence],
        "side_chains": [{"name": s.name, "on": s.on, "units": list(s.units), "end": s.end} for s in spec.side_chains],
    }
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "polymer-sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
