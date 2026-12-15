"""The type tree (metis-lang spec 21): subtypes, types whose members
arrive at run time, and the interfaces a type must implement. Mirrors
metisc's catalog.ml and interfaces.ml.

A tree is {type: (parent or None, open?, its own constants)}, in
declaration order, which is semantic: a type's members are its own
constants, then each subtype's."""

from typing import Dict, List, Optional, Tuple

from .horn import HornClause, HornDB

Tree = Dict[str, Tuple[Optional[str], bool, List[str]]]


def is_type_atom(pred: str) -> bool:
    """`X : lamp` is an atom of the reserved static predicate ":lamp"."""
    return pred[:1] == ":"


def star(t: str) -> str:
    """What a static row calls every run-time member of t."""
    return "*" + t


def with_stars(t, entry):
    parent, opened, consts = entry
    return list(consts) + ([star(t)] if opened else [])


def own_only(t, entry):
    return list(entry[2])


def children(tree: Tree, t: str) -> List[str]:
    return [n for n, (p, _, _) in tree.items() if p == t]


def members(tree: Tree, t: str, own=own_only) -> List[str]:
    out = dict.fromkeys(own(t, tree[t]) if t in tree else ())
    for c in children(tree, t):
        out.update(dict.fromkeys(members(tree, c, own)))
    return list(out)


def under(tree: Tree, a: str, b: str) -> bool:
    """Every member of a is one of b."""
    while a != b:
        a = tree[a][0] if a in tree else None
        if a is None:
            return False
    return True


def is_open(tree: Tree, t: str) -> bool:
    """Members may arrive at run time: in t or in a type under it."""
    return (t in tree and tree[t][1]) \
        or any(is_open(tree, c) for c in children(tree, t))


def position(tree: Tree, t: str, sig) -> Optional[int]:
    """Where a signature takes a member of t."""
    for i, a in enumerate(sig):
        if under(tree, a, t) or under(tree, t, a):
            return i
    return None


def static_world(clauses: List[HornClause], tree: Tree,
                 own=own_only) -> List[HornClause]:
    """The static clauses, and a fact `:t(c)` for each member of a type
    that an `X : t` premise names."""
    named = sorted({b[0] for c in clauses for b in c.body
                    if is_type_atom(b[0])})
    return list(clauses) + [
        HornClause(f"{p}({c})", (p, (c,)))
        for p in named for c in members(tree, p[1:], own)]


def per_kind(tree: Tree, at: int, found) -> int:
    """How many rows a member has, counted per kind of thing they are over
    (metisc interfaces.ml rows_of): a row whose other cells name members yet
    to come (`*t`) is one row for each type under t, and a row over t and
    one over a type under it are one row for a member of the latter."""
    found = sorted(set(found))

    def kinds(r):
        return [x[1:] for j, x in enumerate(r)
                if j != at and str(x).startswith("*")]
    ts = sorted({t for r in found for t in kinds(r)})
    if not ts:
        return len(found)
    return max(len({tuple(star(k) if j != at and str(x).startswith("*")
                          else x for j, x in enumerate(r))
                    for r in found if all(under(tree, k, t) for t in kinds(r))})
               for k in ts)


def based(tree: Tree, top: str, t: str, c: str, n: int) -> bool:
    """A type with no rows of its own, its members arriving in the types
    under it, which have them: the interface's own type, or any under it
    with types under it (metisc interfaces.ml based)."""
    return n == 0 and c == star(t) and (t == top or bool(children(tree, t)))


def wrong_rows(interfaces, clauses, tree: Tree, sigs):
    """What has not the rows an interface asks for: (interface, its type,
    the type, a constant or `*type`, the predicate, how many rows): none,
    or more than one where it asks for `one`; in metisc's order."""
    if not interfaces:
        return []
    db = HornDB(static_world(clauses, tree, with_stars))

    def rows(p, i, n, c, one):
        goal = (p, tuple(c if k == i else f"?{k}" for k in range(n)))
        if one:
            return per_kind(tree, i, [tuple(sub[str(k)] if k != i else c
                                            for k in range(n))
                                      for sub in db.solutions((goal,))])
        return int(db.derivable(goal))
    out = []
    for name, top, preds, marks in interfaces:
        asked = dict(marks)
        at = [(p, position(tree, top, sigs[p]), len(sigs[p]),
               asked.get(p) == "one")
              for p in preds if asked.get(p) != "may"]
        for t, entry in tree.items():
            if under(tree, t, top):
                out.extend((name, top, t, c, p, got)
                           for c in with_stars(t, entry)
                           for p, i, n, one in at
                           if (got := rows(p, i, n, c, one)) != 1
                           and not based(tree, top, t, c, got))
    return out
