"""Second generator: hypothetical repeat units from two public polymer data sets (the DeepChem polymer sets, column
polym, and ChemFuse_polymer, column psmiles; download them from Hugging Face first), filtered to units like those of
articles. usage: python sample_hypo.py --hf HF_DATA_DIR --out PIECES_DIR --n 200000   (writes hypo_units.csv)
"""
import argparse, glob, os, random, csv
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
OK = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, 0}


def good(s, lo=4, hi=45):
    m = Chem.MolFromSmiles(s.replace('[*]', '*'))
    if m is None:
        return None
    if sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) != 2:
        return None
    if any(a.GetAtomicNum() not in OK for a in m.GetAtoms()):
        return None
    h = m.GetNumHeavyAtoms() - 2
    if not lo <= h <= hi:
        return None
    if rdMolDescriptors.CalcNumRings(m) > 5 or any(a.GetFormalCharge() for a in m.GetAtoms()) and random.random() < 0.7:
        return None
    # ChemFuse-style oddities: 3-membered rings, bridged bicycles, many stereo-ish sp3 rings
    ri = m.GetRingInfo()
    if any(len(r) == 3 for r in ri.AtomRings()) and random.random() < 0.85:
        return None
    if rdMolDescriptors.CalcNumBridgeheadAtoms(m) > 0 and random.random() < 0.85:
        return None
    return Chem.MolToSmiles(m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--hf', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200000); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
    out = {}
    dc = sorted(glob.glob(os.path.join(a.hf, '**', '*.parquet'), recursive=True))
    deep = [f for f in dc if 'DeepChem' in f and ('1_1M_inp_based_formed' in f or '2K_uni_output' in f)]
    cf = [f for f in dc if 'ChemFuse' in f and 'train' in f]
    for files, col, share, tag in ((deep, 'polym', 0.6, 'deepchem'), (cf, 'psmiles', 0.4, 'chemfuse')):
        want = int(a.n * share); got = 0
        for f in files:
            t = pq.read_table(f, columns=[c for c in (col, 'polymer_class') if c in pq.read_schema(f).names]).to_pandas()
            t = t.sample(frac=1.0, random_state=a.seed)
            for _, r in t.iterrows():
                s = good(str(r[col]))
                if s and s not in out:
                    out[s] = (tag, str(r.get('polymer_class', '')))
                    got += 1
                    if got >= want: break
            if got >= want: break
    with open(os.path.join(a.out, 'hypo_units.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['smiles', 'source', 'class'])
        for s, (tag, cl) in out.items():
            w.writerow([s, tag, cl])
    print(len(out))


if __name__ == '__main__':
    main()
