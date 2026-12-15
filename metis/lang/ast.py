"""The lossless AST and its canonical printer.

The interpretability contract (inherited from rulescript R1): the
printed catalog is the reviewable artifact, and parse(pretty(ast)) ==
ast for every AST the parser produces. Docs (%% lines) are part of the
AST — a rule's doc is the unit a human approves."""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union


@dataclass(frozen=True)
class Term:
    kind: str            # "var" (Uppercase-first) | "const"
    value: str

    def __str__(self):
        return self.value


@dataclass(frozen=True)
class Atom:
    pred: str
    terms: Tuple[Term, ...] = ()
    persist: bool = False        # $-premise

    def __str__(self):
        if self.pred[:1] == ":":     # a type premise `X : lamp` (spec 21)
            return f"{','.join(map(str, self.terms))} : {self.pred[1:]}"
        base = self.pred if not self.terms else \
            f"{self.pred}({','.join(map(str, self.terms))})"
        return f"${base}" if self.persist else base


@dataclass(frozen=True)
class Distinct:
    a: str
    b: str

    def __str__(self):
        return f"{self.a} <> {self.b}"


@dataclass(frozen=True)
class Not:
    """`~p` in a premise: p one of a declared pair (a two-member family, or
    an invariant summing to 1, neither member taking arguments); read as
    `$q`, its partner. resolve_includes and compile_catalog rewrite it;
    what is left is the finding negation-not-pair (metis-lang spec/00
    §5b). Nothing of it reaches the program, its key or the wire."""
    atom: Atom

    def __str__(self):
        return f"~{self.atom}"


@dataclass(frozen=True)
class Weight:
    value: Optional[float] = None        # static @w 0.55
    factor: Optional[str] = None         # port  @w beh(ego,keep)
    args: Tuple[Term, ...] = ()
    complement: bool = False             # @w ~cpt(C)

    def __str__(self):
        if self.factor is None:
            return f"@w {self.value:g}"
        a = "" if not self.args else \
            f"({','.join(map(str, self.args))})"
        return f"@w {'~' if self.complement else ''}{self.factor}{a}"


@dataclass(frozen=True)
class Rule:
    name: str
    layer: str
    doc: str
    body: Tuple[Union[Atom, Distinct, Not], ...]
    head: Tuple[Atom, ...]
    weight: Optional[Weight] = None
    # source line (diagnostics only: excluded from equality/hash, so
    # the round-trip contract parse(pretty(ast)) == ast is untouched)
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class Stage:
    name: str
    rules: Tuple[Rule, ...]


@dataclass(frozen=True)
class LinkDecl:
    name: str
    layer: str
    doc: str
    pre: str
    pre_atoms: Tuple[Atom, ...]
    post: str
    post_atoms: Tuple[Atom, ...]
    weight: Optional[float] = None    # `@w 3`: its odds against the links it is drawn with
    first: bool = False        # `@first`: before the stage's other links
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class TypeDecl:
    """`type t < p {a b} open.`: the type it is under, and whether
    members may arrive at run time (spec 21)."""
    name: str
    consts: Tuple[str, ...]
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)
    parent: Optional[str] = None
    opened: bool = False


@dataclass(frozen=True)
class TypesDecl:
    """`types (a b).`: abstract types (spec 12) — names whose members an
    instance that includes this file supplies with `type a {…}.`"""
    names: Tuple[str, ...]
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class NamespaceDecl:
    name: str
    produce: Tuple[str, ...]
    consume: Optional[Tuple[str, ...]] = None    # None -> same as produce
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class PredDecl:
    name: str
    args: Tuple[str, ...]        # argument TYPES
    namespace: str
    # the atom's %% doc in the person's words ("a free hand"; RAG §11.1):
    # optional, unlike a rule's
    doc: str = ""
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)
    # its marks, in source order: (name, args) (spec 00 §pred; the host's)
    marks: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()


def marks_text(marks) -> str:
    """A pred's marks as written: " @kept @ends(pursuing)" ("" none)."""
    return "".join(f" @{m}" if not a else f" @{m}({','.join(a)})"
                   for m, a in marks)


@dataclass(frozen=True)
class BwdDecl:
    name: str
    args: Tuple[str, ...]
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class FamilyDecl:
    """`family NAME (p q r).`: a HOST-published exclusive family of
    propositions (exactly one member holds at every tick: the closure a
    rule may rely on). The rules only read a member; a trace instrument
    checks the exclusivity (patterns CHECKS.md §4). `over`: the types it is
    over, `family NAME(t, u) (p q).`: one member per tuple of t x u, each
    member declared over exactly (t, u); () holds one member overall."""
    name: str
    members: Tuple[str, ...]
    over: Tuple[str, ...] = ()
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class InvariantDecl:
    """`invariant NAME (p q r) : N.`: a linear P-invariant over the
    member's OWN atoms: every rule and link keeps the token sum over the
    members (consumed minus produced = 0), and the init holds exactly N.
    Proved on the rule text, so it holds in every reachable state. `over`:
    the types it is over, the sum then per tuple (as FamilyDecl's)."""
    name: str
    members: Tuple[str, ...]
    total: int
    over: Tuple[str, ...] = ()
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class InterfaceDecl:
    """`interface NAME (type) : p q.`: each type under `type` has rows
    of the static predicates p and q; exactly one, of those written
    `one p`; or none, of those written `may p` (spec 21 §4)."""
    name: str
    type: str
    preds: Tuple[str, ...]
    marks: Tuple[Tuple[str, str], ...] = ()
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class ReadPattern:
    """One element of a weight port's declared read-scope: a state
    atom over the port's formal args, optionally guarded by bwd atoms
    that enumerate its free vars (`prev(D) if adj(C,D)`)."""
    atom: Atom
    guards: Tuple[Atom, ...] = ()

    def __str__(self):
        if not self.guards:
            return str(self.atom)
        return f"{self.atom} if {' * '.join(map(str, self.guards))}"


@dataclass(frozen=True)
class PortDecl:
    kind: str                    # weight | guard | input | output
    name: str
    args: Tuple[str, ...] = ()
    # weight ports only. None = undeclared (binding opaque); a tuple —
    # possibly empty — is the CONTRACT: the binding reads exactly these
    # atoms. The factored evaluator admits only declared ports.
    reads: Optional[Tuple[ReadPattern, ...]] = None
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class IncludeDecl:
    path: str
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)
    hiding: Tuple[str, ...] = ()   # spec/18 §3: rule names, sorted, each once


@dataclass(frozen=True)
class Fact:
    atom: Atom
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class HornRule:
    head: Atom
    body: Tuple[Atom, ...]
    line: int = field(default=0, compare=False, repr=False)
    col: int = field(default=0, compare=False, repr=False)
    file: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class Catalog:
    name: str
    version: int
    provenance: Optional[Tuple[str, str, str]]   # source, ref, date
    layers: Tuple[str, ...]
    stages: Tuple[str, ...]
    extends: Optional[str] = None                # pack mode: base name
    decls: Tuple[object, ...] = field(default_factory=tuple)


# ---- canonical printer -------------------------------------------------

def _doc(txt: str) -> str:
    return "".join(f"%% {line}\n" for line in txt.splitlines()) if txt \
        else ""


def _atoms(atoms) -> str:
    return " * ".join(str(a) for a in atoms)


def _head(atoms) -> str:
    """A sole LL-unit head prints as '()' (spec 07 P4, the canonical
    spelling; the parser reads both spellings onto the atom 'one')."""
    if len(atoms) == 1 and atoms[0].pred == "one" \
            and not atoms[0].terms and not atoms[0].persist:
        return "()"
    return _atoms(atoms)


def over_str(ts) -> str:
    """A family's or an invariant's types, as a pred's: "(job, place)", or ""."""
    return f"({', '.join(ts)})" if ts else ""


def rule_line(r: Rule) -> str:
    """One clause, canonical, no doc and no indent (the pretty() body
    of a stage line; the diagnostic SUBJECT of a rule)."""
    w = f"  {r.weight}" if r.weight else ""
    return (f"{r.name} [{r.layer}] : {_atoms(r.body)} -o "
            f"{_head(r.head)}{w}.")


def hiding_str(names) -> str:
    return f" hiding ({' '.join(names)})" if names else ""


def rule_base(name: str) -> str:
    """The rule an alternative head belongs to: `turn-1` is `turn`'s."""
    base, dash, k = name.rpartition("-")
    return base if dash and base and k and all("0" <= c <= "9" for c in k) else name


def decl_line(d) -> str:
    """One top-level declaration on one canonical line, no doc (stages
    are multi-line: use rule_line per clause)."""
    if isinstance(d, IncludeDecl):
        return f'include "{d.path}"{hiding_str(d.hiding)}.'
    if isinstance(d, TypeDecl):
        under = f" < {d.parent}" if d.parent else ""
        own = "" if d.opened and not d.consts \
            else f" {{{' '.join(d.consts)}}}"
        return f"type {d.name}{under}{own}{' open' if d.opened else ''}."
    if isinstance(d, TypesDecl):
        return f"types ({' '.join(d.names)})."
    if isinstance(d, NamespaceDecl):
        line = f"namespace {d.name} produce ({' '.join(d.produce)})"
        if d.consume is not None:
            line += f" consume ({' '.join(d.consume)})"
        return line + "."
    if isinstance(d, PredDecl):
        a = "" if not d.args else f"({','.join(d.args)})"
        return f"pred {d.name}{a} : {d.namespace}{marks_text(d.marks)}."
    if isinstance(d, BwdDecl):
        a = "" if not d.args else f"({','.join(d.args)})"
        return f"bwd {d.name}{a}."
    if isinstance(d, FamilyDecl):
        return f"family {d.name}{over_str(d.over)} ({' '.join(d.members)})."
    if isinstance(d, InvariantDecl):
        return f"invariant {d.name}{over_str(d.over)} ({' '.join(d.members)}) : {d.total}."
    if isinstance(d, InterfaceDecl):
        marks = dict(d.marks)
        ps = " ".join(f"{marks[q]} {q}" if q in marks else q
                      for q in d.preds)
        return f"interface {d.name} ({d.type}) : {ps}."
    if isinstance(d, PortDecl):
        a = "" if not d.args else f"({','.join(d.args)})"
        r = "" if d.reads is None else \
            f" reads {{{', '.join(map(str, d.reads))}}}"
        return f"{d.kind} {d.name}{a}{r}."
    if isinstance(d, Fact):
        return f"{d.atom}."
    if isinstance(d, HornRule):
        return f"{d.head} :- {', '.join(str(b) for b in d.body)}."
    if isinstance(d, LinkDecl):
        pre = d.pre if not d.pre_atoms else \
            f"{d.pre} * {_atoms(d.pre_atoms)}"
        post = d.post if not d.post_atoms else \
            f"{d.post} * {_atoms(d.post_atoms)}"
        first = " @first" if d.first else ""
        w = "" if d.weight is None else f" @w {d.weight:g}"
        return f"qui {d.name} [{d.layer}] : {pre} -o {post}{w}{first}."
    raise TypeError(f"decl_line: {type(d).__name__}")


def pretty(cat: Catalog) -> str:
    out = [f"catalog {cat.name} {cat.version}."]
    if cat.extends:
        out.append(f"extends {cat.extends}.")
    if cat.provenance:
        s, r, d = cat.provenance
        out.append(f'provenance {s} "{r}" "{d}".')
    if cat.layers:
        out.append(f"layers ({' '.join(cat.layers)}).")
    if cat.stages:
        out.append(f"stages ({' '.join(cat.stages)}).")
    for d in cat.decls:
        if isinstance(d, Stage):
            out.append(f"stage {d.name} {{")
            for r in d.rules:
                out.append(f"{_doc(r.doc)}  {rule_line(r)}")
            out.append("}")
        elif isinstance(d, (LinkDecl, PredDecl)):
            out.append(f"{_doc(d.doc)}{decl_line(d)}")
        else:
            out.append(decl_line(d))
    return "\n".join(out) + "\n"
