"""Depth knowledge from monster_stats.csv: which monsters can appear on a floor, and what that implies.

Pure Python (no numpy / torch) so it can be tested and used by tools.

Rules
* Only non-unique monsters that have a min_depth / max_depth are *depth evidence*. Uniques (Lilith, Samson, Amos King,
  Shamir) have no depth range and never narrow the depth or count as progress. Shamir in particular is a unique but
  normal enemy (not a boss; it only moves on wall tiles): seeing or killing it says nothing about how far the bot got.
* movespeed is game ticks per move: lower is faster (30 fast, 60 normal).
"""
MAX_DEPTH = 28
N_DEPTH_SCALARS = 5

# fixed normalisers (from the CSV: highest hit 11 (Doll 12), highest AC 15, HP of ordinary monsters <= 120)
_HIT, _HP, _AC = 12.0, 110.0, 15.0


def is_depth_evidence(entry):
    """True when seeing this monster tells us something about the floor (non-unique, has a depth range)."""
    return bool(entry) and not entry.get("unique") and entry.get("min_depth") is not None \
        and entry.get("max_depth") is not None


def out_of_depth(book, name, depth):
    """True when a monster with this (legend) name cannot spawn on `depth`: a disguised Mimic. Uniques and unknown
    names are never out of depth, so Shamir is never mistaken for a mimic."""
    e = book.get(name)
    return is_depth_evidence(e) and not (e["min_depth"] <= depth <= e["max_depth"])


def spawn_pool(book, depth):
    """[(name, entry)] of the ordinary monsters that can appear on `depth`."""
    return [(k, v) for k, v in book.monsters.items()
            if is_depth_evidence(v) and v["min_depth"] <= depth <= v["max_depth"]]


def samson_stats(depth):
    """Samson scales with depth: s = max(0, depth - 10)."""
    s = max(0, depth - 10)
    return {"hp": 55 + 7 * s, "hit": 2 + round(0.5 * s), "ac": 5 + round(0.5 * s)}


def depth_bounds(book, names):
    """(lo, hi) depth range consistent with having seen all of `names`, or None if nothing in them is depth
    evidence. Uniques (Shamir included) and unknown names are ignored. lo > hi means the sightings are inconsistent."""
    lo, hi = None, None
    for n in names:
        e = book.get(n)
        if is_depth_evidence(e):
            lo = e["min_depth"] if lo is None else max(lo, e["min_depth"])
            hi = e["max_depth"] if hi is None else min(hi, e["max_depth"])
    return None if lo is None else (lo, hi)


def pool_worst_atk(book, depth):
    """Highest max-damage among the floor's spawnable monsters whose ATK card is known, else None."""
    atks = [v["atk"][1] for _, v in spawn_pool(book, depth) if v.get("atk")]
    return max(atks) if atks else None


def expected_features(book, depth):
    """5 scalars in 0..1 describing what this floor can spawn:
    depth / 28, worst HIT, mean HP, worst AC, share of fast (movespeed < 60) monsters."""
    d = max(1, min(int(depth or 1), MAX_DEPTH))
    pool = spawn_pool(book, d)
    if not pool:
        return [d / MAX_DEPTH, 0.0, 0.0, 0.0, 0.0]
    hits = [v.get("hit", 0) for _, v in pool]
    hps = [v["hp"] for _, v in pool if "hp" in v]
    acs = [v.get("ac", 0) for _, v in pool]
    fast = sum(1 for _, v in pool if (v.get("movespeed") or 60) < 60)
    return [d / MAX_DEPTH, min(max(hits) / _HIT, 1.0), min((sum(hps) / len(hps) if hps else 0) / _HP, 1.0),
            min(max(acs) / _AC, 1.0), fast / len(pool)]
