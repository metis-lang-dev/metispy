"""plan GOAL: which deeds, in which order, would bring a state about from here (the metis shell's verb).

Over a sandbox catalog whose effect rules say what a deed would DO (nina-narratives ontology/plan): each deed
she may try is an `option(D, K)` token, and a plan rule that uses one leaves `did(D, K)`. The verb forks the
session, gives the options, asks whether the goal is reachable (`query`), takes one run that reaches it, reads
the steps from `why GOAL` in order, and goes `back`: the session's world is the same before and after.

    plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] [alternatives M]

- Options default to every deed the asker's role may do on a class (the composed ontology's admit and bar
  rules, from the image); `with` names them instead, `without` takes some away.
- Not reachable: what is lacking (the premise no deed provides, the option that is missing), never a bare
  "impossible".
- Up to three alternative plans: the first step of each is blocked (`do ~EVENT`) and the goal asked again.
  They are alternatives, not ranked.
- For every step, whether the director would let her do it now (go, held, doubted, turned away), asked of the
  same ontology in a fork of the session.
- No number that looks like a probability: reachable or not.
"""
import re
from pathlib import Path

PLAN_RULES = ("fix", "draw", "lower", "stop", "buy", "make", "then")
_OPT = re.compile(r"^(?P<d>[a-z_]+)[:(](?P<k>[a-z_]+)\)?$")
_P = re.compile(r"\]?\s*=\s*([0-9.]+)")
_TRACK = re.compile(r"tracking (\d+) of (\d+) atoms · (\d+) of (\d+) events")


def _args(atom):
    """option(begin,airing) -> ('option', ['begin', 'airing'])"""
    m = re.match(r"^([a-z_]+)\((.*)\)$", atom)
    return (m[1], [x.strip() for x in m[2].split(",")]) if m else (atom, [])


def _words(s):
    return s.replace("_", " ")


class PlanVerbs:
    """The `plan` verb, mixed into the shell (metis.lang.repl.Repl)."""

    # -- the catalog's ground plan rules ----------------------------------

    def _plan_clauses(self):
        return [c for kind, _, c in self.events_tbl
                if kind == "clause" and c.name.partition("[")[0] in PLAN_RULES]

    def _plan_universe(self):
        """Every option a plan rule can use: (deed, class)."""
        out = []
        for c in self._plan_clauses():
            for a in list(c.consume) + list(c.persist):
                p, xs = _args(a)
                if p == "option" and tuple(xs) not in out:
                    out.append(tuple(xs))
        return out

    def _role_allows(self, role):
        """(deed, class) the role may ask for, from the director's admit and bar clauses (their names carry
        the role): admit and admit_lasting allow it; None when the catalog has no such rules."""
        allowed, any_rule = set(), False
        for kind, _, c in self.events_tbl:
            if kind != "clause":
                continue
            head, _, b = c.name.partition("[")
            if head not in ("admit", "admit_lasting", "own", "own_lasting"):
                continue
            any_rule = True
            bind = dict(x.split("=", 1) for x in b.rstrip("]").split(",") if "=" in x)
            if head.startswith("own") and role == "nina" or bind.get("R") == role:
                allowed.add((bind.get("D"), bind.get("K")))
        return allowed if any_rule else None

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
                    doc = None if not m else None
        read(Path(self.path))
        self._plan_docs = docs
        return docs

    # -- the verb ----------------------------------------------------------

    def do_plan(self, arg):
        """plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] [alternatives M]
        — which deeds, in which order, would bring GOAL about from here: forks, gives the options,
        asks, prints the steps (from `why GOAL`), what is lacking when it cannot be done, up to M (3)
        alternatives, and whether the director would let her do each step now; then goes back (the
        session's world is untouched). Needs a sandbox with effect rules (ontology/plan)."""
        try:
            goal, opts = self._plan_parse(arg)
        except ValueError as e:
            self._say(f"usage: plan GOAL [with D:K ...] [without D:K ...] [within N] [as ROLE] "
                      f"[alternatives M] ({e})")
            return
        if self.shelf is not None:
            self._say("plan: already forked — 'back' first (a plan forks the session itself)")
            return
        if not self._plan_clauses():
            self._say("plan: this catalog has no effect rules (a sandbox: ontology/plan/sandbox.llp)")
            return
        before = (self.stage, dict(self.counts), frozenset(self.masks), len(self.fired))
        role, within = opts["as"], opts["within"]
        universe = self._plan_universe()
        if opts["with"]:
            options = list(opts["with"])
        else:
            allows = self._role_allows(role)
            options = [o for o in universe if allows is None or o in allows]
        options = [o for o in options if o not in opts["without"]]
        unknown = [o for o in options if o not in universe]
        # why an option is missing, for "what is lacking": left out by the person, or not the role's to do
        self._plan_ctx = {"role": role, "without": set(opts["without"]),
                          "not_role": set() if opts["with"] else {o for o in universe if o not in options}}
        out = [f"plan {goal}  (as {role}; options: "
               + (", ".join(f"{d} {k}" for d, k in options) or "none") + ")"]
        if unknown:
            out.append("  note: no effect rule uses " + ", ".join(f"{d} {k}" for d, k in unknown))
        plans, lacking, track = [], None, None
        blocked = []
        for i in range(max(1, opts["alternatives"])):
            got = self._plan_once(goal, options, within, blocked)
            if got["track"] and track is None:
                track = got["track"]
            if not got["steps"]:
                if i == 0:
                    lacking = got["lacking"]
                break
            if any(p["steps"] == got["steps"] for p in plans):
                break
            plans.append(got)
            blocked = blocked + [got["first_event"]]
        after = (self.stage, dict(self.counts), frozenset(self.masks), len(self.fired))
        if not plans:
            out.append("  NOT REACHABLE from here" + (f" within {within} steps" if within else "") + ".")
            for line in lacking or ["no rule of this sandbox can bring it about"]:
                out.append("  lacking: " + line)
        else:
            gates = self._plan_gate(role, {s for p in plans for s in p["steps"]})
            for n, p in enumerate(plans, 1):
                head = "  REACHABLE. Plan:" if n == 1 else f"  Alternative {n - 1} (not ranked):"
                out.append(head)
                for j, (d, k) in enumerate(p["steps"], 1):
                    out.append(f"    {j}. {d} {_words(k)}  — the director: {gates.get((d, k), 'not asked')}")
                for a in p["assumed"]:
                    out.append(f"     assumes, by her rules: {a}")
            out.append("  (alternatives, not ranked)" if len(plans) > 1 else
                       "  (one plan: no other way with these options)" if opts["alternatives"] > 1 else "")
        if track:
            out.append(f"  tracked {track[0]} of {track[1]} atoms and {track[2]} of {track[3]} events")
        out.append("  the session's world: " + ("unchanged" if before == after else "CHANGED (a bug: report it)"))
        self._say("\n".join(x for x in out if x))

    def _plan_parse(self, arg):
        words = arg.split()
        if not words:
            raise ValueError("no goal")
        goal, opts, key = words[0], {"with": [], "without": [], "within": 30, "as": "nina",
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

    def _plan_once(self, goal, options, within, blocked):
        """One plan in a fork: {steps, assumed, first_event, track, lacking}; the session is restored."""
        res = {"steps": [], "assumed": [], "first_event": None, "track": None, "lacking": None}
        said = self._quiet("fork")
        if self.shelf is None:
            res["lacking"] = ["the session could not fork: " + said.strip()]
            return res
        try:
            for d, k in options:
                self._quiet(f"assert option({d},{k})")
            for ev in blocked:
                self._quiet(f"do ~{ev}")
            q = self._quiet(f"query {goal} {within}")
            m = _TRACK.search(q)
            if m:
                res["track"] = tuple(int(x) for x in m.groups())
            p = _P.search(q)
            if not p or float(p[1]) == 0.0:
                res["lacking"] = self._plan_lacking(goal)
                return res
            for _ in range(5):  # a run that reaches it (the sampler may wander; a few draws)
                for _ in range(within):
                    if self.counts.get(goal, 0) > 0:
                        break
                    if "quiescent" in self._quiet("step"):
                        break
                if self.counts.get(goal, 0) > 0:
                    break
            if self.counts.get(goal, 0) <= 0:
                res["lacking"] = ["reachable in principle, but no run reached it within "
                                  f"{within} steps (try within N)"]
                return res
            res.update(self._plan_steps(goal))
            return res
        finally:
            self._quiet("back")

    def _plan_steps(self, goal):
        """The plan's events from `why GOAL`, in order: their did(D,K), the rules' meanings."""
        res = self._why(goal)
        steps, assumed, first = [], [], None
        if isinstance(res, str):
            return {"steps": steps, "assumed": assumed, "first_event": first}
        _, members, _ = res
        docs = self._rule_docs()
        for k in sorted(m for m in members if m > 0):
            name = self.fired[k - 1] if isinstance(self.fired[k - 1], str) else str(self.fired[k - 1])
            head = name.partition("[")[0]
            if head not in PLAN_RULES:
                continue
            clause = next((c for c in self._plan_clauses() if c.name == name), None)
            dids = [_args(a)[1] for a in (clause.produce if clause else {}) if a.startswith("did(")]
            for d, kk in dids:
                steps.append((d, kk))
            if first is None:
                first = name
            if head in docs:
                bind = dict(x.split("=", 1) for x in name.partition("[")[2].rstrip("]").split(",") if "=" in x)
                assumed.append(re.sub(r"\{(\w+)\}", lambda m: _words(bind.get(m[1], m[1])), docs[head]))
        return {"steps": steps, "assumed": assumed, "first_event": first}

    def _plan_lacking(self, goal, depth=3):
        """Why the goal cannot be assembled from here (inside the fork, the options given): for each rule
        that could make it, the premise nothing provides — an option not given, or an atom no rule makes."""
        clauses = self._plan_clauses() + [c for kind, _, c in self.events_tbl if kind == "clause"]
        makers = {}
        for c in clauses:
            for a in c.produce:
                makers.setdefault(a, []).append(c)
        out = []

        def missing(atom, d, seen):
            if self.counts.get(atom, 0) > 0:
                return []
            if atom.startswith("option("):
                dd, kk = _args(atom)[1]
                ctx = getattr(self, "_plan_ctx", {})
                if (dd, kk) in ctx.get("without", ()):
                    return [f"'{dd} {_words(kk)}' is left out (without)"]
                if (dd, kk) in ctx.get("not_role", ()):
                    return [f"'{dd} {_words(kk)}' is not {ctx['role']}'s to do (the director has no mark for it): "
                            "a step for somebody else"]
                return [f"the deed '{dd} {_words(kk)}' is not among the options"]
            ms = [c for c in makers.get(atom, []) if c.name not in seen]
            if not ms:
                return [f"{atom}: nothing here makes it, and it is not so now"]
            if d == 0:
                return [f"{atom}: not so now"]
            best = None
            for c in ms[:12]:
                need = [a for a in list(c.consume) + list(c.persist) if self.counts.get(a, 0) <= 0]
                why = [x for a in need for x in missing(a, d - 1, seen | {c.name})]
                if best is None or len(why) < len(best[1]):
                    best = (c, why)
            return best[1] if best else []

        for c in makers.get(goal, [])[:20]:
            if c.name.partition("[")[0] not in PLAN_RULES:
                continue
            need = [a for a in list(c.consume) + list(c.persist) if self.counts.get(a, 0) <= 0]
            why = [x for a in need for x in missing(a, depth - 1, {c.name})]
            line = f"by {c.name}: " + ("; ".join(dict.fromkeys(why)) if why else "nothing lacking (blocked?)")
            if line not in out:
                out.append(line)
        if not out:
            out = [f"no effect rule makes {goal}: it cannot be planned for in these terms"]
        return out[:6]

    def _plan_gate(self, role, steps):
        """(deed, class) -> go | held | doubted | turned away | no answer: the composed ontology asked in a
        fork of the session (the director's admit, admit_lasting, bar; a doubt keeps a held one held)."""
        out = {}
        for d, k in steps:
            if self._quiet("fork") and self.shelf is None:
                out[(d, k)] = "not asked (no fork)"
                continue
            try:
                if not any(a.startswith("asker(") for a, n in self.counts.items() if n > 0):
                    self._quiet(f"assert asker({role})")
                self._quiet(f"assert asked({d},{k})")
                for _ in range(40):
                    if "quiescent" in self._quiet("step"):
                        break
                c = self.counts
                if c.get(f"turned_away({d},{k})", 0):
                    out[(d, k)] = "turned away"
                elif c.get(f"doubt({d},{k})", 0):
                    out[(d, k)] = "doubted (held: something is against it now)"
                elif c.get(f"held({d},{k})", 0):
                    out[(d, k)] = "held (lasting: weighed, nothing against it found)"
                elif c.get(f"go({d},{k})", 0):
                    out[(d, k)] = "go"
                else:
                    out[(d, k)] = "no answer (the deed is not marked on this class: declined)"
            finally:
                self._quiet("back")
        return out
