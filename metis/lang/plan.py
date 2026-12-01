"""plan GOAL: which deeds, in which order, would bring a state about from here (the metis shell's verb).

Over a sandbox catalog whose effect rules say what a deed would DO (nina-narratives ontology/plan). A plan rule
is known by its shape, not its name: it takes an `option(D, K)` token (a deed she may try, once) and leaves
`did(D, K)`. The verb forks the session, gives the options, and SEARCHES: from the fork's start it branches on
every enabled event, keeps the states it has seen, and stops at a bound. So the answer never depends on the seed.
It reads the steps of each run that reaches the goal, and goes `back`: the session's world is unchanged.

    plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] [alternatives M]

- The goal already so: "already so: no step is needed", before anything else.
- Options default to every deed the role may do on a class, as the sandbox's declaration says which rules allow
  it; `with` names them instead, `without` takes some away.
- NOT REACHABLE only when the search ran out of states within N steps (it is exact there). When it hit its bound:
  "not found within …", never NOT REACHABLE.
- A step that takes a cause away (ending or lowering it) is rejected while another cause of the same quality
  and level is still there (asked of the sandbox's own "why is it so?" rules); that cause is named as lacking.
- Up to three plans, not ranked, each a different list of steps.
- For every step, the gate's answer in the state that step would start from (imagined): for another role, its
  request (go, held: needs a person's yes, doubted, turned away); for her own, her idea (propose, suggest).
- No number that looks like a probability.

The declaration, `plan.yaml` beside the catalog, holds every name the verb asks the catalog about: which rules
say a role may do a deed, the gate's question and answers, and the cause check. Without it the verb plans with
every option, asks no gate and checks no other cause, and says so.
"""
import re
from pathlib import Path

_OPT = re.compile(r"^(?P<d>[a-z_][a-z0-9_]*)[:(](?P<k>[a-z_][a-z0-9_]*)\)?$")
CAP = 7          # a plan longer than this is said to be too long to offer as one
BOUND = 20000    # states the search may visit


def _args(atom):
    """option(begin,airing) -> ('option', ['begin', 'airing'])"""
    m = re.match(r"^([a-z_]+)\((.*)\)$", atom)
    return (m[1], [x.strip() for x in m[2].split(",")]) if m else (atom, [])


def _words(s):
    return s.replace("_", " ")


def _pat(p):
    """'cause({Q},{L},{C},{S})' -> a regex with named groups."""
    out, pos = "", 0
    for m in re.finditer(r"\{(\w+)\}", p):
        out += re.escape(p[pos:m.start()]) + f"(?P<{m[1]}>[a-z0-9_]+)"
        pos = m.end()
    return re.compile("^" + out + re.escape(p[pos:]) + "$")


def _fill(p, **b):
    return re.sub(r"\{(\w+)\}", lambda m: b[m[1]], p)


def _bind(name):
    return dict(x.split("=", 1) for x in name.partition("[")[2].rstrip("]").split(",") if "=" in x)


class PlanVerbs:
    """The `plan` verb, mixed into the shell (metis.lang.repl.Repl)."""

    # -- the catalog: its plan rules, by shape; its declaration ---------------

    def _plan_clauses(self):
        def shaped(c):
            takes = any(a.startswith("option(") for a in list(c.consume) + list(c.persist))
            return takes and any(a.startswith("did(") for a in c.produce)
        return [c for kind, _, c in self.events_tbl if kind == "clause" and shaped(c)]

    def _plan_decl(self):
        """plan.yaml beside the catalog, or None."""
        f = Path(self.path).resolve().parent / "plan.yaml"
        if not f.exists():
            return None
        import yaml
        return yaml.safe_load(f.read_text()) or {}

    def _plan_universe(self):
        """Every option a plan rule can use: (deed, class)."""
        out = []
        for c in self._plan_clauses():
            for a in list(c.consume) + list(c.persist):
                p, xs = _args(a)
                if p == "option" and tuple(xs) not in out:
                    out.append(tuple(xs))
        return out

    def _role_allows(self, role, decl):
        """(deed, class) the role may do, from the rules the declaration names (`roles`: rule, and which of its
        bindings is the role, the deed and the class; a role written in lower case is that role)."""
        allowed = set()
        rules = {r["rule"]: r for r in (decl or {}).get("roles", [])}
        for kind, _, c in self.events_tbl:
            r = rules.get(c.name.partition("[")[0]) if kind == "clause" else None
            if not r:
                continue
            b = _bind(c.name)
            who = r["role"] if r["role"].islower() else b.get(r["role"])
            if who == role:
                allowed.add((b.get(r["deed"]), b.get(r["class"])))
        return allowed

    def _rule_docs(self):
        """rule name -> its %% meaning, over the catalog file and everything it includes."""
        if getattr(self, "_plan_docs", None) is not None:
            return self._plan_docs
        docs, seen = {}, set()

        def read(p):
            p = p.resolve()
            if p in seen or not p.exists():
                return
            seen.add(p)
            doc = None
            for line in p.read_text().splitlines():
                t = line.strip()
                m = re.match(r'^include\s+"([^"]+)"', t)
                if m:
                    read(p.parent / m[1])
                    continue
                if t.startswith("%%"):
                    doc = t[2:].strip()
                    continue
                m = re.match(r"^([a-z_][a-z0-9_]*)\s*\[", t)
                if m and doc:
                    docs.setdefault(m[1], doc)
                if not t.startswith("%"):
                    doc = None
        read(Path(self.path))
        self._plan_docs = docs
        return docs

    # -- the verb ----------------------------------------------------------

    def do_plan(self, arg):
        """plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] [alternatives M]
        — which deeds, in which order, would bring GOAL about from here: forks, gives the options,
        searches every way from the fork's start (bounded; no seed), prints the steps, what is lacking
        when it cannot be done, up to M (3) plans not ranked, and the gate's answer for each step in
        the state it would start from; then goes back (the session's world is untouched). Needs a
        sandbox with effect rules (ontology/plan) and its declaration (plan.yaml)."""
        try:
            goal, opts = self._plan_parse(arg)
        except ValueError as e:
            self._say(f"usage: plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] "
                      f"[alternatives M] ({e})")
            return
        if self.shelf is not None:
            self._say("plan: already forked — 'back' first (a plan forks the session itself)")
            return
        if self.counts.get(goal, 0) > 0:
            self._say(f"plan {goal}\n  already so: no step is needed.")
            return
        if not self._plan_clauses():
            self._say("plan: this catalog has no effect rules (a sandbox: ontology/plan/sandbox.llp)")
            return
        decl = self._plan_decl()
        before = (self.stage, dict(self.counts), frozenset(self.masks), len(self.fired))
        role, within = opts["as"] or (decl or {}).get("self"), opts["within"]   # no declaration: no role
        universe = self._plan_universe()
        if opts["with"]:
            options = list(opts["with"])
        elif decl and decl.get("roles"):
            allows = self._role_allows(role, decl)
            options = [o for o in universe if o in allows]
        else:
            options = list(universe)
        options = [o for o in options if o not in opts["without"]]
        unknown = [o for o in options if o not in universe]
        self._plan_ctx = {"role": role, "without": set(opts["without"]),
                          "not_role": set() if opts["with"] else {o for o in universe if o not in options}}
        out = [f"plan {goal}  (" + (f"as {role}; " if role else "no role; ") + "options: "
               + (", ".join(f"{d} {k}" for d, k in options) or "none") + ")"]
        if decl is None:
            out.append("  note: no plan.yaml beside the catalog: every option, no gate, no check of other causes")
        if unknown:
            out.append("  note: no effect rule uses " + ", ".join(f"{d} {k}" for d, k in unknown))
        got = self._plan_run(goal, options, within, decl, opts["alternatives"], role)
        after = (self.stage, dict(self.counts), frozenset(self.masks), len(self.fired))
        if got["plans"]:
            for n, p in enumerate(got["plans"], 1):
                out.append("  REACHABLE. Plan:" if n == 1 else f"  Alternative {n - 1} (not ranked):")
                for j, (d, k) in enumerate(p["steps"], 1):
                    g = p["gates"][j - 1]
                    out.append(f"    {j}. {d} {_words(k)}" + (f"  — {g}" if g else ""))
                for a in p["assumed"]:
                    out.append(f"     assumes, by her rules: {a}")
                if len(p["steps"]) > CAP:
                    out.append(f"     note: {len(p['steps'])} steps, more than {CAP}: too long to offer as one plan")
            if decl and (decl.get("gate") or decl.get("own")):
                out.append("  (each answer is the gate's in the state that step would start from, imagined: "
                           "the real gate is asked again when a step is really taken)")
            if opts["alternatives"] > 1:
                out.append("  (alternatives, not ranked)" if len(got["plans"]) > 1 else
                           "  (one plan: no other way with these options"
                           + ("" if got["exhausted"] else f", within the {got['states']} states searched") + ")")
        elif got["rejected"]:
            out.append("  NOT REACHABLE: every way ends one cause while another still holds the quality.")
            for line in got["rejected"]:
                out.append("  lacking: " + line)
        elif got["exhausted"]:
            out.append(f"  NOT REACHABLE from here within {within} steps.")
            for line in self._plan_lacking(goal, options) or ["no rule of this sandbox can bring it about"]:
                out.append("  lacking: " + line)
        else:
            out.append(f"  NOT FOUND within the {got['states']} states searched (the search was cut, not "
                       f"exhausted: it may still be reachable; try within N)")
        out.append(f"  searched {got['states']} states" + ("" if got["exhausted"] else " (cut at the bound)"))
        out.append("  the session's world: " + ("unchanged" if before == after else "CHANGED (a bug: report it)"))
        self._say("\n".join(x for x in out if x))

    def _plan_parse(self, arg):
        words = arg.split()
        if not words:
            raise ValueError("no goal")
        goal, opts, key = words[0], {"with": [], "without": [], "within": 30, "as": None,
                                     "alternatives": 3}, None
        for w in words[1:]:
            if w in ("with", "without", "within", "as", "alternatives"):
                key = w
                continue
            if key in ("with", "without"):
                m = _OPT.match(w.rstrip(","))
                if not m:
                    raise ValueError(f"an option is DEED:CLASS, not {w}")
                opts[key].append((m["d"], m["k"]))
            elif key in ("within", "alternatives"):
                opts[key] = int(w)
            elif key == "as":
                opts["as"] = w
            else:
                raise ValueError(f"unexpected {w}")
        if opts["alternatives"] > 3:
            opts["alternatives"] = 3
        return goal, opts

    # -- the search --------------------------------------------------------

    def _plan_run(self, goal, options, within, decl, want, role):
        """In a fork: the options given, every way searched; the plans, each step's gate answer."""
        res = {"plans": [], "rejected": [], "exhausted": False, "states": 0}
        said = self._quiet("fork")
        if self.shelf is None:
            res["rejected"] = ["the session could not fork: " + said.strip()]
            return res
        try:
            for d, k in options:
                self._quiet(f"assert option({d},{k})")
            found, parent, rejected, exhausted = self._plan_search(goal, within, decl)
            res["exhausted"], res["states"] = exhausted, len(parent)
            seen = []
            for st in found:
                path = []
                while parent[st] is not None:
                    st, i = parent[st]
                    path.append((st, i))
                path.reverse()
                p = self._plan_steps(goal, path)
                if p["steps"] and p["steps"] not in [q["steps"] for q in seen]:
                    seen.append(p)
                if len(seen) >= max(1, want):
                    break
            if not seen:
                res["rejected"] = list(dict.fromkeys(rejected))
            for p in seen:
                p["gates"] = [self._plan_gate(role, d, k, st, decl) for (d, k), st in zip(p["steps"], p["starts"])]
            res["plans"] = seen
            return res
        finally:
            self._quiet("back")

    def _plan_search(self, goal, within, decl):
        """Breadth first from the fork's start over (stage, counts), every enabled event a branch, each state
        once: (goal states in the order found, parent links, rejected steps' reasons, exhausted)."""
        plan_ev = {c.name for c in self._plan_clauses()}
        start = (self.stage, frozenset(self.counts.items()))
        parent, found, rejected = {start: None}, [], []
        frontier, depth = [start], 0
        while frontier and depth < within:
            nxt = []
            for st in frontier:
                self.stage, self.counts = st[0], dict(st[1])
                for i, _w in self._candidates():
                    kind, _, ev = self.events_tbl[i]
                    if ev.name in plan_ev:
                        why = self._plan_other_causes(ev, st, decl)
                        if why:
                            rejected.extend(why)
                            continue
                    c = dict(st[1])
                    for q, n in ev.consume.items():
                        c[q] = c.get(q, 0) - n
                    for q, n in ev.produce.items():
                        c[q] = c.get(q, 0) + n
                    new = (ev.post if kind == "link" else st[0], frozenset((q, n) for q, n in c.items() if n > 0))
                    if new in parent:
                        continue
                    parent[new] = (st, i)
                    if dict(new[1]).get(goal, 0) > 0:
                        found.append(new)
                    else:
                        nxt.append(new)
                    if len(parent) >= BOUND:
                        return found, parent, rejected, False
            frontier, depth = nxt, depth + 1
        return found, parent, rejected, not frontier

    def _plan_other_causes(self, ev, st, decl):
        """A step that takes a cause away (its deed is one the declaration's causes.removes names), while the
        sandbox's own "why is it so?" rules find another cause of the same quality and level: the reasons."""
        cz = (decl or {}).get("causes")
        dids = [_args(a)[1] for a in ev.produce if a.startswith("did(")]
        if not cz or not dids or dids[0][0] not in cz.get("removes", ()):
            return []
        k = dids[0][1]
        lvl = _pat(cz["level"])
        ql = next((m.groupdict() for a in list(ev.consume) + list(ev.persist) for m in [lvl.match(a)] if m), None)
        if not ql:
            return []
        # asked in the state AFTER the step: an occurrence it takes away (end) is gone, one it only eases
        # (lower) is still there, so a cause of its own class counts only beyond that one occurrence
        h = dict(st[1])
        for q, n in ev.consume.items():
            h[q] = h.get(q, 0) - n
        for q, n in ev.produce.items():
            h[q] = h.get(q, 0) + n
        ask = _fill(cz["ask"], **ql)
        h[ask] = h.get(ask, 0) + 1
        others = [_pat(p) for p in cz["other"]]
        out = []
        for kind, _, c in self.events_tbl:
            if kind != "clause":
                continue
            if any(h.get(a, 0) < n for a, n in list(c.consume.items()) + list(c.persist.items())):
                continue
            for a in c.produce:
                for o in others:
                    m = o.match(a)
                    if not m:
                        continue
                    b = m.groupdict()
                    if b.get("Q") != ql["Q"] or b.get("L") != ql["L"]:
                        continue
                    if b.get("C") == k:   # its own class: only another occurrence than the one the step eases
                        kept = [x for x in c.consume.keys() | c.persist.keys() if x in ev.persist]
                        need = {**c.persist, **c.consume}
                        if any(h.get(x, 0) < need[x] + 1 for x in kept):
                            continue
                    q, s = _words(ql["Q"]), _words(b.get("S", ""))
                    who = "another" if b.get("C") == k else "a"
                    src = (f"{who} {_words(b['C'])} {s} still pushes it" if b.get("C") else
                           f"it is {ql['L']} {s} too, and comes in")
                    out.append(f"'{dids[0][0]} {_words(k)}' leaves {q} {ql['L']}: {src}")
        return list(dict.fromkeys(out))

    def _plan_steps(self, goal, path):
        """The plan's steps from one path: the plan events the goal depends on (walked back from it over what
        each event takes and leaves), in order; the rules' meanings; the state each step starts from."""
        plan_ev = {c.name for c in self._plan_clauses()}
        need, keep = {goal}, []
        for st, i in reversed(path):
            ev = self.events_tbl[i][2]
            if need & set(ev.produce):
                keep.append((st, ev))
                need |= set(ev.consume) | set(ev.persist)
        keep.reverse()
        docs = self._rule_docs()
        steps, assumed, starts = [], [], []
        for st, ev in keep:
            if ev.name not in plan_ev:
                continue
            for a in ev.produce:
                if a.startswith("did("):
                    steps.append(tuple(_args(a)[1]))
                    starts.append(st)
            head = ev.name.partition("[")[0]
            if head in docs:
                b = _bind(ev.name)
                assumed.append(re.sub(r"\{(\w+)\}", lambda m: _words(b.get(m[1], m[1])), docs[head]))
        return {"steps": steps, "assumed": list(dict.fromkeys(assumed)), "starts": starts}

    def _plan_lacking(self, goal, options, depth=3):
        """Why the goal cannot be assembled from here (the options given): for each rule that could make it,
        the premise nothing provides — an option not given, or an atom no rule makes."""
        plan_ev = {c.name for c in self._plan_clauses()}
        held = dict(self.counts)
        for d, k in options:
            held[f"option({d},{k})"] = 1
        makers = {}
        for kind, _, c in self.events_tbl:
            if kind == "clause":
                for a in c.produce:
                    makers.setdefault(a, []).append(c)
        out = []

        def missing(atom, d, seen):
            if held.get(atom, 0) > 0:
                return []
            if atom.startswith("option("):
                dd, kk = _args(atom)[1]
                ctx = getattr(self, "_plan_ctx", {})
                if (dd, kk) in ctx.get("without", ()):
                    return [f"'{dd} {_words(kk)}' is left out (without)"]
                if (dd, kk) in ctx.get("not_role", ()):
                    return [f"'{dd} {_words(kk)}' is not {ctx['role']}'s to do (no rule allows it): "
                            "a step for somebody else"]
                return [f"the deed '{dd} {_words(kk)}' is not among the options"]
            ms = [c for c in makers.get(atom, []) if c.name not in seen]
            if not ms:
                return [f"{atom}: nothing here makes it, and it is not so now"]
            if d == 0:
                return [f"{atom}: not so now"]
            best = None
            for c in ms[:12]:
                need = [a for a in list(c.consume) + list(c.persist) if held.get(a, 0) <= 0]
                why = [x for a in need for x in missing(a, d - 1, seen | {c.name})]
                if best is None or len(why) < len(best[1]):
                    best = (c, why)
            return best[1] if best else []

        for c in makers.get(goal, [])[:20]:
            if c.name not in plan_ev:
                continue
            need = [a for a in list(c.consume) + list(c.persist) if held.get(a, 0) <= 0]
            why = [x for a in need for x in missing(a, depth - 1, {c.name})]
            line = f"by {c.name}: " + ("; ".join(dict.fromkeys(why)) if why else
                                        "every premise is there, but no run within the steps given reaches it")
            if line not in out:
                out.append(line)
        if not out:
            out = [f"no effect rule makes {goal}: it cannot be planned for in these terms"]
        return out[:6]

    # -- the gate ----------------------------------------------------------

    def _plan_gate(self, role, d, k, st, decl):
        """The gate's answer for one step, in the state it would start from (the plan's bookkeeping taken
        out): the declaration's `own` question for the self role (her idea), `gate` for any other (a request
        from that role, every other asker removed first). "" when the declaration has none."""
        decl = decl or {}
        g = decl.get("own" if role == decl.get("self") else "gate")
        if not g:
            return ""
        if self._quiet("fork") and self.shelf is None:
            return "not asked (no fork)"
        try:
            asker = _pat(decl["asker"]) if decl.get("asker") else None
            c = {a: n for a, n in st[1] if not a.startswith(("option(", "did("))
                 and not (asker and asker.match(a))}
            if asker and g is decl.get("gate"):
                c[_fill(decl["asker"], R=role)] = 1
            q = _fill(g["ask"], D=d, K=k)
            c[q] = c.get(q, 0) + 1
            self.stage, self.counts = st[0], c
            for _ in range(60):
                if "quiescent" in self._quiet("step"):
                    break
            for atom, says in g["answers"]:
                if self.counts.get(_fill(atom, D=d, K=k), 0):
                    return says
            return g.get("none", "no answer")
        finally:
            self._quiet("back")
