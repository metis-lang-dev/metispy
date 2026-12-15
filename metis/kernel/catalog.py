"""The catalog: the authored unit — typed vocabulary, layered rights,
entries with provenance — and its two operations: typecheck and admit.

A catalog owns: a Signature (finite types), namespaces with layer
rights (typing.py), a predicate->namespace map, the bwd predicate set,
stage order, and ENTRIES (schemas, links, horn clauses, priors,
bindings), each carrying a mandatory human-approvable comment and a
provenance record (hand | surprise | template) — inherited verbatim
from the wayplan catalog doctrine.

admit(base, pack) is containment by construction: a pack may only ADD —
new namespaces, new predicates in ITS OWN new namespaces, new bwd
predicates, new types, new entries. It may never redeclare or extend
anything existing; therefore no pack entry can acquire produce/consume
rights on a base namespace, and the typechecker rejects any attempt.

ground() instantiates the whole catalog against an initial situation
into a kernel Program."""

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple, Union

from .clause import Clause, Link                     # noqa: F401
from .diagnostics import Diagnostic, Loc, Source
from .ground import ground_program
from .horn import HornClause, HornDB
from .program import Program
from .schema import ClauseSchema, LinkSchema, Signature
from .types import (Tree, children, is_open, is_type_atom, members,
                    star, static_world, under, wrong_rows)
from .typing import Namespace, check_entry

KINDS = ("schema", "link", "horn", "prior", "binding")


@dataclass(frozen=True)
class Provenance:
    source: str          # hand | surprise | template
    ref: str             # human-readable origin
    date: str            # YYYY-MM-DD


@dataclass
class Entry:
    name: str            # layer-qualified, e.g. "rss/dmin-floor"
    layer: str
    kind: str            # one of KINDS
    comment: str         # NL intent/trigger/effect — mandatory
    provenance: Provenance
    payload: Union[ClauseSchema, LinkSchema, HornClause, dict, None] \
        = None
    # the declaration's precomputed diagnostic slice (loc + subject +
    # context, spec 08): kernel checks far from the AST copy it
    src: Optional[Source] = field(default=None, compare=False,
                                  repr=False)


def _layer_order(space) -> List[str]:
    """A namespace's layers in a deterministic order (sorted — the
    frozensets keep no declaration order; metisc sorts identically)."""
    return sorted(space.produce | space.consume)


class CatalogError(ValueError):
    def __init__(self, findings: List[str],
                 diagnostics: Optional[List[Diagnostic]] = None):
        super().__init__("catalog failed checks:\n  "
                         + "\n  ".join(findings))
        self.findings = findings
        # the structured findings that are migrated (spec 08); the
        # strings above stay the text rendering
        self.diagnostics = list(diagnostics or [])


@dataclass
class Catalog:
    name: str
    version: int
    layers: Tuple[str, ...]                  # authority order
    stages: Tuple[str, ...]                  # program stage order
    sig: Signature
    namespaces: Dict[str, Namespace]
    preds: Dict[str, str]                    # predicate -> namespace
    bwd: FrozenSet[str] = frozenset()
    entries: List[Entry] = field(default_factory=list)
    # abstract types (spec 12): declared by `types (…)`, completed by no
    # `type t {…}` — in the signature with no constants; grounding
    # refuses while one is left (an instance, or a pack, completes it)
    abstract: Tuple[str, ...] = ()
    # the type tree, each predicate's argument types, the interfaces
    # (name, type, static predicates): spec 21
    tree: Tree = field(default_factory=dict)
    sigs: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    interfaces: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = ()
    # the members the open types have now, when a host says them (the
    # shell's `member`): grounding is over these. None = nobody said
    given: Optional[Dict[str, List[str]]] = None
    # decl slices for catalog-level / admission diagnostics (spec 08),
    # keyed "pred/x", "bwd/x", "namespace/y", "type/t", "types/t"; filled by the
    # compiler, never compared
    srcs: Dict[str, Source] = field(default_factory=dict, compare=False,
                                    repr=False)

    # -- typecheck -------------------------------------------------------

    def typecheck(self, diags: Optional[List[Diagnostic]] = None) \
            -> List[str]:
        from .typing import _emit
        f: List[str] = []
        for p, space in self.preds.items():
            if space not in self.namespaces:
                _emit(f, diags, "pred-namespace-unknown",
                      f"predicate '{p}': unknown namespace '{space}'",
                      self.srcs.get(f"pred/{p}"),
                      (("pred", p), ("namespace", space)))
            if p in self.bwd:
                _emit(f, diags, "pred-resource-and-bwd",
                      f"predicate '{p}' declared both resource and bwd",
                      self.srcs.get(f"pred/{p}"), (("pred", p),))
        for space in self.namespaces.values():
            for layer in _layer_order(space):
                if layer not in self.layers:
                    _emit(f, diags, "namespace-layer-unknown",
                          f"namespace '{space.name}': unknown layer "
                          f"'{layer}'",
                          self.srcs.get(f"namespace/{space.name}"),
                          (("namespace", space.name), ("layer", layer)))
        for e in self.entries:
            if e.kind not in KINDS:
                _emit(f, diags, "kind-unknown",
                      f"{e.name}: unknown kind '{e.kind}'", e.src,
                      (("kind", e.kind),))
                continue
            f.extend(check_entry(e, self.layers, self.stages,
                                 self.namespaces, self.preds, self.bwd,
                                 self.sig.types, diags))
        return f

    def incomplete(self, diags: Optional[List[Diagnostic]] = None) \
            -> List[str]:
        """type-incomplete (spec 12 P3): one finding per abstract type
        still abstract, in declaration order, at its `types (…)` line —
        what grounding refuses with."""
        from .typing import _emit
        f: List[str] = []
        for t in self.abstract:
            src = self.srcs.get(f"types/{t}")
            decl = src.subject[0][:-1] if src is not None and src.subject \
                else f"types ({t})"
            _emit(f, diags, "type-incomplete",
                  f"type '{t}' has no members: declared by `{decl}`, "
                  f"completed by no `type {t} {{…}}` — the instance that "
                  f"includes this file supplies it", src, (("type", t),))
        return f

    def opened(self, diags: Optional[List[Diagnostic]] = None) \
            -> List[str]:
        """type-open (spec 21 §3): a variable over an open type cannot be
        grounded, its values are not all here. An open type no variable
        ranges over changes no event."""
        from .typing import _emit
        f: List[str] = []
        ranged = set()
        for e in self.entries:
            if e.kind in ("schema", "link"):
                ranged.update(e.payload.vars.values())
            elif e.kind == "horn":
                for p, args in (e.payload.head, *e.payload.body):
                    sig = (p[1:],) if is_type_atom(p) else self.sigs.get(p, ())
                    if len(sig) == len(args):
                        ranged.update(t for a, t in zip(args, sig)
                                      if a in e.payload.vars)
        for t, (_, opened, _) in self.tree.items():
            if opened and any(under(self.tree, t, v) for v in ranged):
                _emit(f, diags, "type-open",
                      f"type '{t}' is open: its members arrive at run "
                      f"time, so no table of events holds the program",
                      self.srcs.get(f"type/{t}"), (("type", t),))
        return f

    def unimplemented(self, diags: Optional[List[Diagnostic]] = None) \
            -> List[str]:
        """interface-incomplete and interface-many (spec 21 §4): one finding
        per type or constant and static predicate it gives no row of, or
        more than the one asked for. The interface's own type may lack
        them, and so may a type under it with types under it: it is a
        base, no member arrives in it."""
        from .typing import _emit
        f: List[str] = []
        horn = [e.payload for e in self.entries if e.kind == "horn"]
        for name, top, t, c, p, n in wrong_rows(
                self.interfaces, horn, self.tree, self.sigs):
            whole = c == star(t)
            about = (("interface", name), ("type", t),
                     ("member", t if whole else c), ("pred", p))
            if n > 1:
                who = (f"type '{t}' gives" if whole
                       else f"'{c}' (type {t}) has")
                _emit(f, diags, "interface-many",
                      f"interface {name}: {who} {n} rows of {p}, one is "
                      f"asked for",
                      self.srcs.get(f"type/{t}"),
                      about + (("rows", str(n)),))
                continue
            _emit(f, diags, "interface-incomplete",
                  f"interface {name}: type '{t}' gives no row of {p}"
                  if whole else
                  f"interface {name}: '{c}' (type {t}) has no row of {p}",
                  self.srcs.get(f"type/{t}"), about)
        return f

    def with_members(self, given: Dict[str, List[str]]) -> "Catalog":
        """The program over stated members: every type closed, the stated
        ones after every declared one, bytewise, whatever type they are
        of, as the runtime places a member that arrived (spec 21 §5)."""
        from dataclasses import replace
        here = {c for _, _, cs in self.tree.values() for c in cs}
        stated = set()
        for t, cs in given.items():
            if t not in self.tree:
                raise ValueError(f"members {t}: no such type")
            if not self.tree[t][1]:
                raise ValueError(f"members {t}: the type is closed")
            for c in cs:
                if c in here:
                    raise ValueError(f"members {t}: '{c}' is declared in "
                                     f"the program")
                if c in stated:
                    raise ValueError(f"members {t}: '{c}' is stated twice")
                stated.add(c)
        tree = {t: (p, False, list(cs) + list(given.get(t, ())))
                for t, (p, _, cs) in self.tree.items()}

        def placed(t):
            ms = members(tree, t)
            return [c for c in ms if c not in stated] \
                + sorted((c for c in ms if c in stated),
                         key=lambda c: c.encode())
        return replace(self, tree=tree, given=None, sig=Signature(
            {t: cs if t in self.abstract or t not in tree else placed(t)
             for t, cs in self.sig.types.items()}))

    def checked(self) -> "Catalog":
        diags: List[Diagnostic] = []
        f = self.typecheck(diags)
        if f:
            raise CatalogError(f, diags)
        return self

    # -- the prune (metis-lang spec 21 §11) -------------------------------

    def pruned(self, dead) -> "Catalog":
        """This catalog without the members `dead`: out of every type's
        constants and the tree, and every Horn row naming one dropped
        (metisc src/prune.ml `drop`). What the image's sidecar lists as
        "pruned", so a member grounded here from source is the program the
        image linked. The rules never name one (the prune keeps those)."""
        import dataclasses
        dead = set(dead)
        if not dead:
            return self

        def bad(p):
            return any(a in dead for a in p[1])
        sig = Signature({t: [m for m in ms if m not in dead]
                         for t, ms in self.sig.types.items()})
        tree = {t: (p, o, [m for m in ms if m not in dead])
                for t, (p, o, ms) in self.tree.items()}
        entries = [e for e in self.entries
                   if not (isinstance(e.payload, HornClause)
                           and (bad(e.payload.head)
                                or any(bad(b) for b in e.payload.body)))]
        return dataclasses.replace(self, sig=sig, tree=tree, entries=entries)

    # -- admission (containment by construction) -------------------------

    def admit(self, pack: "Catalog") -> "Catalog":
        from .typing import _emit
        f: List[str] = []
        d: List[Diagnostic] = []
        src = pack.srcs.get
        for t in pack.sig.types:
            # a pack may complete the base's abstract type (spec 12 P5)
            if t in self.sig.types and t not in self.abstract \
                    and t not in pack.abstract:
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares type '{t}'", src(f"type/{t}"),
                      (("kind", "type"), ("name", t)))
        for n, *_ in pack.interfaces:
            if any(n == b for b, *_ in self.interfaces):
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares interface '{n}'",
                      src(f"interface/{n}"),
                      (("kind", "interface"), ("name", n)))
        for n in pack.namespaces:
            if n in self.namespaces:
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares namespace '{n}'",
                      src(f"namespace/{n}"),
                      (("kind", "namespace"), ("name", n)))
        for p, space in pack.preds.items():
            if p in self.preds or p in self.bwd:
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares predicate '{p}'", src(f"pred/{p}"),
                      (("kind", "predicate"), ("name", p)))
            elif space in self.namespaces:
                _emit(f, d, "pack-claims-base-namespace",
                      f"pack claims base namespace '{space}' for '{p}' — "
                      f"packs own only their namespaces", src(f"pred/{p}"),
                      (("pred", p), ("namespace", space)))
        for p in pack.bwd:
            if p in self.bwd or p in self.preds:
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares bwd predicate '{p}'",
                      src(f"bwd/{p}"),
                      (("kind", "bwd predicate"), ("name", p)))
        short = lambda n: n.rsplit("/", 1)[-1]
        base_rules = {short(e.name) for e in self.entries if e.kind == "schema"}
        base_links = {short(e.name) for e in self.entries if e.kind == "link"}

        def head(n):                  # an alternative head's rule: `turn-1` is `turn`'s
            base, dash, k = n.rpartition("-")
            return base if dash and base and k and all("0" <= c <= "9" for c in k) else n

        any_rule = {x for e in self.entries if e.kind == "schema"
                    for x in (short(e.name), head(short(e.name)))}
        for e in pack.entries:
            if (e.kind == "schema" and (short(e.name) in any_rule
                                        or head(short(e.name)) in base_rules
                                        or short(e.name) in base_links
                                        or head(short(e.name)) in base_links)) \
                    or (e.kind == "link" and (short(e.name) in base_links or short(e.name) in any_rule)):
                n = short(e.name)
                _emit(f, d, "pack-redeclares",
                      f"pack redeclares rule '{n}'", e.src,
                      (("kind", "rule"), ("name", n)))
        for s in pack.stages:
            if s not in self.stages:
                _emit(f, d, "pack-adds-stage",
                      f"pack adds stage '{s}' — stage set is the kernel's",
                      Source(Loc("", 0, 0, "stages"),
                             (f"stages ({' '.join(pack.stages)}).",), ()),
                      (("stage", s),))
        # a pack's type under the base's adds members to it: only an open
        # one takes them
        for t, (parent, _, _) in pack.tree.items():
            if parent in self.tree and not is_open(self.tree, parent):
                _emit(f, d, "pack-extends-closed",
                      f"pack puts type '{t}' under '{parent}', which is "
                      f"closed", src(f"type/{t}"),
                      (("type", t), ("parent", parent)))
        if f:
            raise CatalogError(f, d)
        completes = {t for t in pack.sig.types if t not in pack.abstract}
        tree = {**self.tree,
                **{t: e for t, e in pack.tree.items()
                   if t in completes or t not in self.tree}}
        types = {**self.sig.types,
                 **{t: cs for t, cs in pack.sig.types.items()
                    if t in completes or t not in self.sig.types}}
        types = {t: members(tree, t) if children(tree, t) else cs
                 for t, cs in types.items()}
        merged = Catalog(
            name=f"{self.name}+{pack.name}",
            version=self.version,
            layers=self.layers,
            stages=self.stages,
            sig=Signature(types),
            tree=tree,
            sigs={**self.sigs, **pack.sigs},
            interfaces=self.interfaces + pack.interfaces,
            namespaces={**self.namespaces, **pack.namespaces},
            preds={**self.preds, **pack.preds},
            bwd=self.bwd | pack.bwd,
            entries=self.entries + pack.entries,
            abstract=tuple(t for t in self.abstract if t not in completes)
            + tuple(t for t in pack.abstract if t not in self.sig.types),
            srcs={**self.srcs, **pack.srcs},
            given=self.given)
        return merged.checked()

    # -- grounding -------------------------------------------------------

    # A catalog is never mutated after construction (packs and
    # revisions build NEW catalogs), so its Horn world is cached on the
    # instance and keeps its variant tables across groundings. The
    # GROUND PROGRAM is not cached here: callers may treat it as a
    # fresh mutable value (e.g. planting clause weights) — read-only
    # callers cache it themselves (metis.loop.wire._scene_prog).

    def over_given(self) -> "Catalog":
        """The program over the members a host said; itself when none."""
        if self.given is None:
            return self
        c = self.__dict__.get("_over_given")
        if c is None:
            c = self.__dict__["_over_given"] = self.with_members(self.given)
        return c

    def start(self, init) -> Dict[str, int]:
        """What the program starts with (spec 21 §3): an `#init` atom with
        a variable counts for each member of the variable's type; an atom
        named outright keeps its own count."""
        if self.given is not None:
            return self.over_given().start(init)
        init, at = dict(init), {}
        for atom in init:
            pred, paren, rest = atom.partition("(")
            args = rest[:-1].split(",") if paren else []
            free = [i for i, a in enumerate(args) if "A" <= a[:1] <= "Z"]
            if not free:
                continue
            sig = self.sigs.get(pred)
            why = "one variable, at one place" if len(free) > 1 else \
                f"no predicate {pred}" if sig is None else \
                f"not {pred} as it is declared" \
                if len(sig) != len(args) or pred in self.bwd else None
            if why:
                raise ValueError(f"#init {atom}: {why}")
            i = free[0]
            at[atom] = [f"{pred}({','.join([*args[:i], c, *args[i + 1:]])})"
                        for c in self.sig.types.get(sig[i], ())]
        named = {a for a in init if a not in at}
        out: Dict[str, int] = {}
        for atom, n in init.items():
            for a in at.get(atom, (atom,)):
                if atom not in at or a not in named:
                    out.setdefault(a, n)
        return {a: n for a, n in out.items() if n > 0}

    def horn_db(self) -> HornDB:
        if self.given is not None:
            return self.over_given().horn_db()
        db = self.__dict__.get("_horn_db")
        if db is None:
            db = HornDB(static_world([e.payload for e in self.entries
                                      if e.kind == "horn"], self.tree))
            self.__dict__["_horn_db"] = db
        return db

    def ground(self, init_atoms, init_stage: Optional[str] = None) \
            -> Program:
        if self.given is not None:
            return self.over_given().ground(init_atoms, init_stage)
        self.checked()
        diags: List[Diagnostic] = []
        f = self.incomplete(diags) or self.opened(diags) \
            or self.unimplemented(diags)
        if f:
            raise CatalogError(f, diags)
        if isinstance(init_atoms, dict):
            init_atoms = self.start(init_atoms)
        schemas = [e.payload for e in self.entries if e.kind == "schema"]
        links = [e.payload for e in self.entries if e.kind == "link"]
        return ground_program(self.stages, schemas, links, self.sig,
                              self.horn_db(),
                              init_stage or self.stages[0], init_atoms)
