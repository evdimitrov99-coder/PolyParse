"""A general vision-language model as an OCSR baseline (Qwen3-VL-8B-Instruct, Apache 2.0, local).

The model is asked for the drawing as one SMILES in which each bracketed repeat unit is wrapped in braces
followed by its subscript, e.g. ``*{CC(c1ccccc1)}n*`` (polystyrene with open ends) or
``CC(C)(C#N){CC(C)(C(=O)OC)}m{CC(c1ccccc1)}nBr`` (a diblock with end groups). ``to_cxsmiles`` turns that
into CXSMILES with SRU Sgroups, the format every model is scored in; a structure without braces is read as
plain SMILES. A copolymer word (co, ran, alt, stat) may follow a closing brace: ``{...}x-co-{...}y``.
"""
from __future__ import annotations

import re

from rdkit import Chem

PROMPT = (
    "You are an expert chemist reading a chemical structure drawing from a scientific paper.\n"
    "Write the structure exactly as drawn as ONE SMILES string, and nothing else.\n"
    "Rules:\n"
    "1. Abbreviations (Ph, OMe, CF3, COOH, R groups ...) are written out as atoms; generic groups R, R1, X, Ar as [*:1], [*:2] ...\n"
    "2. If the drawing is a polymer, wrap the atoms of each repeat unit (the part inside brackets or parentheses with a "
    "subscript such as n, m, x, y, 10) in curly braces and write the subscript right after the closing brace, "
    "for example *{CC(c1ccccc1)}n* or CC(C)(C#N){CC(C)C(=O)OC}m{CC(c1ccccc1)}nBr.\n"
    "3. A bond that leaves the drawing open (a chain end with nothing attached) is written as *.\n"
    "4. If the units are joined by 'co', 'ran', 'stat' or 'alt', write it after the subscript: {..}x-co-{..}y.\n"
    "Answer with the SMILES string only."
)

_ATOM = re.compile(r"(\[[^\]]+\]|Br|Cl|B|C|N|O|P|S|F|I|b|c|n|o|p|s|\*)")
_SUB = re.compile(r"\}([A-Za-z0-9/+\-]{1,6}?)(?=[^A-Za-z0-9/+\-]|$|-(?:co|ran|stat|alt)-)")


def _clean(text: str) -> str:
    t = text.strip().strip("`").strip()
    t = re.sub(r"^(smiles|answer)\s*[:=]\s*", "", t, flags=re.I)
    return t.split()[0] if t else ""


def to_cxsmiles(text: str) -> str | None:
    """Brace notation -> CXSMILES with SRU Sgroups (None if it does not parse)."""
    s = _clean(text)
    if not s:
        return None
    s = re.sub(r"\[\*:(\d+)\]", lambda m_: f"[{m_.group(1)}*]", s)  # R groups [*:1] -> [1*], not an open chain end
    cop = None
    m = re.search(r"-(co|ran|stat|alt)-", s)
    if m:
        cop = {"co": "RAN", "ran": "RAN", "stat": "RAN", "alt": "ALT"}[m.group(1)]
        s = re.sub(r"-(co|ran|stat|alt)-", "", s)
    groups, stack, plain, k = [], [], [], 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "{":
            stack.append((k, []))
            i += 1
            continue
        if ch == "}":
            j = i + 1
            label = ""
            while j < len(s) and (s[j].isalnum() or s[j] in "/") and len(label) < 6 and not (s[j].isupper() and label):
                if s[j] in "BCNOPSFI" and label == "" and s[j].isupper():
                    break
                label += s[j]
                j += 1
            if not stack:
                return None
            start, _ = stack.pop()
            groups.append((list(range(start, k)), label or "n"))
            i = j
            continue
        m = _ATOM.match(s, i)
        if m:
            plain.append(m.group(0))
            k += 1
            i = m.end()
            continue
        plain.append(ch)
        i += 1
    if stack:
        return None
    mol = Chem.MolFromSmiles("".join(plain))
    if mol is None:
        return None
    for atoms, label in groups:
        atoms = [a for a in atoms if a < mol.GetNumAtoms() and not (mol.GetAtomWithIdx(a).GetAtomicNum() == 0
                                                                       and not mol.GetAtomWithIdx(a).GetIsotope())]
        if not atoms:
            continue
        sg = Chem.CreateMolSubstanceGroup(mol, "SRU")
        for a in atoms:
            sg.AddAtomWithIdx(a)
        sg.SetProp("LABEL", label)
        sg.SetProp("CONNECT", "HT")
        for b in mol.GetBonds():
            if (b.GetBeginAtomIdx() in atoms) != (b.GetEndAtomIdx() in atoms):
                sg.AddBondWithIdx(b.GetIdx())
    if cop and len(groups) >= 2:
        sg = Chem.CreateMolSubstanceGroup(mol, "COP")
        sg.SetProp("SUBTYPE", cop)
        for a in sorted({a for atoms, _ in groups for a in atoms if a < mol.GetNumAtoms()}):
            sg.AddAtomWithIdx(a)
    return Chem.MolToCXSmiles(mol)


def qwen3vl(paths, dev, bs=1, weights=None):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from pathlib import Path
    w = weights or str(Path(__file__).resolve().parents[1] / "weights" / "Qwen3-VL-8B-Instruct")
    model = Qwen3VLForConditionalGeneration.from_pretrained(w, dtype=torch.bfloat16, device_map={"": dev})
    proc = AutoProcessor.from_pretrained(w)
    for p in paths:
        img = Image.open(p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
        raw = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        cx = to_cxsmiles(raw)
        yield dict(smiles=cx, cxsmiles=cx, raw=raw, error=None if cx else "unparsable answer")
