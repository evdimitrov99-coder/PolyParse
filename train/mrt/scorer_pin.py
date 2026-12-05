"""Sets the rule flags of polymer_eval.polymer explicitly (each off unless asked for) before any scoring, for scripts
that apply the rules through wrappers of their own (dev_score.py). pin() returns info(): the polymer_eval file in use,
the repository commit, the flag state and the number of onium labels installed."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import polymer_eval.polymer as P  # noqa: E402

FLAGS = ("NET_CUT", "R_END_BROAD", "ONIUM", "DATIVE_AS_SINGLE", "ABBREV_NBOC", "ARCH_2AXIS", "ABBREV_SIOSI", "TEXT_CHARGE",
         "FULL_NEEDS_CORE")
_REMOVED = []


def _onium_labels():
    try:
        from polymer_eval import onium as O
    except Exception:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import onium as O  # the copy next to this file (same labels)
    return O.labels()


def pin(net_cut=False, r_end_broad=False, onium=False):
    """Set the rule flags of the scorer explicitly; returns info()."""
    P.NET_CUT = bool(net_cut)
    P.R_END_BROAD = bool(r_end_broad)
    P.ONIUM = bool(onium)
    # the other rule flags of the scorer are on by default; dev_score.py applies these rules itself (--dative-single,
    # --dev-abbrev, --arch-2axis) or switches them on explicitly (--dev-siosi, --text-charge), so they are switched off here
    # main: polymer_full also needs core = True (FULL_NEEDS_CORE), True on main; pinned
    # OFF here, dev applies it with --full-needs-core at the end of score_dev, after its own net_cut and arch2axis steps
    for flag in ("DATIVE_AS_SINGLE", "ABBREV_NBOC", "ARCH_2AXIS", "ABBREV_SIOSI", "TEXT_CHARGE", "FULL_NEEDS_CORE"):
        if hasattr(P, flag):
            setattr(P, flag, False)
    if hasattr(P, "_abbrev_sync"):
        P._abbrev_sync()
    if hasattr(P, "_abbrev55_sync"):
        P._abbrev55_sync()
    if hasattr(P, "_onium_sync"):
        P._onium_sync()   # on: install now, before any scoring; off: remove keys main installed
    labels = _onium_labels()
    if not onium:
        present = [k for k in labels if k in P.SUPERATOMS]
        for k in present:
            P.SUPERATOMS.pop(k, None)
        _REMOVED.extend(present)
    elif not hasattr(P, "_onium_sync"):
        for k, v in labels.items():
            P.SUPERATOMS.setdefault(k, v)
    return info()


def onium_keys_present():
    labels = _onium_labels()
    return sum(1 for k in labels if k in P.SUPERATOMS)


def _git(*a):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return f"git failed: {e}"


def info():
    return dict(polymer_eval_file=str(Path(P.__file__).resolve()),
                main_head=_git("rev-parse", "HEAD"),
                polymer_eval_last_commit=_git("log", "-1", "--format=%H %cI", "--", "polymer_eval"),
                polymer_eval_uncommitted=_git("status", "--porcelain", "--", "polymer_eval").splitlines(),
                flags={f: getattr(P, f, None) for f in FLAGS}, OPEN_CH3_ENDS=getattr(P, "OPEN_CH3_ENDS", None),
                onium_keys_in_SUPERATOMS=onium_keys_present(), onium_keys_removed_at_pin=len(_REMOVED))


def header(tag=""):
    import json
    return f"# scorer {tag}: " + json.dumps(info(), ensure_ascii=False)
