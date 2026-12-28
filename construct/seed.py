"""Step 1 - seed facts.  No model.  ConfiQA records -> facts.jsonl + pools.json

Only the *facts and templates* of the seed are used: subject, relation,
question, cloze template, answer and aliases.  Its passages are not read -
every context sentence is later produced by filling a cloze template.

    facts.jsonl   one fact per record
    pools.json    {relation: {qid: {name, aliases}}} - every entity that
                  appears as an answer of the relation (original or
                  counterfactual in ConfiQA); candidate values for `b`

The pools are cleaned before use (`clean_pool`), because every answer is read
through them:

  canonical   entities that are the same answer are merged into one
              ("Catholic" / "Catholicism", "American English" / "English"):
              the others get `canon: <qid>`, and only canonical entries are
              ever matched or offered as `b`.  Always go through `canon()`.
  aliases     an alias is dropped when it would name another entity: it sits
              inside another entity's name ("peso" in "Argentine convertible
              peso"), it is a short lower-case code ("fra"), a common word
              ("CAN" for Canada), or relations.yaml lists it (`drop_aliases`,
              e.g. "American" for American English).
  hierarchy   `parents` in relations.yaml ("Baptists" -> "Protestantism") and
              `vague` values make two different answers compatible; see
              `compatible()`.  A compatible value is never used as `b`.
"""
import ast
import json
from collections import Counter, defaultdict

import yaml

from conflict_bench.construct import match
from conflict_bench.construct.common import (ROOT, resolve, seed_dir,
                                             write_jsonl)

RELATIONS = ROOT / "construct" / "relations.yaml"


def load_relations() -> dict:
    return yaml.safe_load(RELATIONS.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the pools
#: short aliases that are ordinary words once lower-cased ("CAN" for Canada)
COMMON_SHORT = {"can", "guy", "por", "dan", "fin", "mal", "bel", "sid", "ben",
                "jan", "art", "war", "bar", "car", "sun", "con", "pro", "gel",
                "ves", "man", "bee", "baa", "yen", "eth", "ned", "mul"}


def canon(pool, qid):
    """The canonical id of `qid` in one relation's pool."""
    e = pool.get(qid)
    return e.get("canon", qid) if e else qid


def canonical_qids(pool) -> list:
    return sorted(q for q, e in pool.items() if "canon" not in e)


def compatible(pool, q1, q2) -> bool:
    """Can both answers be true at once?  Same answer, one is an ancestor of
    the other (Christianity / Baptists), or either is vague."""
    c1, c2 = canon(pool, q1), canon(pool, q2)
    if c1 == c2:
        return True
    e1, e2 = pool.get(c1, {}), pool.get(c2, {})
    if e1.get("vague") or e2.get("vague"):
        return True
    return c1 in e2.get("ancestors", ()) or c2 in e1.get("ancestors", ())


def _keep_alias(alias, dropped) -> bool:
    n = match.norm(alias)
    if n in dropped:
        return False
    if len(n.replace(" ", "")) <= 3:        # codes: keep "USA", drop "fra", "CAN"
        return alias.strip(" .()").isupper() and n not in COMMON_SHORT
    return True


def clean_pool(pool, meta) -> dict:
    """Merge duplicate answers, drop colliding aliases, attach the hierarchy.
    Returns counts for the log."""
    ids = sorted(pool)
    nn = {q: match.norm(pool[q]["name"]) for q in ids}
    na = {q: {match.norm(a) for a in pool[q]["aliases"]} for q in ids}
    by_name = defaultdict(list)
    for q in ids:
        by_name[nn[q]].append(q)

    up = {q: q for q in ids}                     # union-find
    def find(q):
        while up[q] != q:
            up[q] = up[up[q]]
            q = up[q]
        return q
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            up[max(ra, rb)] = min(ra, rb)

    for qs in by_name.values():                  # same name
        for q in qs[1:]:
            union(qs[0], q)
    for q in ids:                                # an alias is another's name
        for a in na[q]:
            for r in by_name.get(a, ()):
                union(q, r)
    preferred = {}
    for group in meta.get("synonyms", []):       # hand-written synonyms
        names_ = [match.norm(n) for n in group]
        qs = [q for n in names_ for q in by_name.get(n, ())]
        for q in qs[1:]:
            union(qs[0], q)
        if qs:
            preferred[find(qs[0])] = qs[0]       # the first name listed wins

    comps = defaultdict(list)
    for q in ids:
        comps[find(q)].append(q)
    rep_of = {}
    for root, qs in comps.items():
        rep = preferred.get(root, min(qs))
        for q in qs:
            rep_of[q] = rep

    dropped = {match.norm(a) for a in meta.get("drop_aliases", [])}
    merged = 0
    for rep, qs in ((r, [q for q in ids if rep_of[q] == r]) for r in set(rep_of.values())):
        e = pool[rep]
        extra = set()
        for q in qs:
            if q != rep:
                pool[q]["canon"] = rep
                extra |= {pool[q]["name"], *pool[q]["aliases"]}
                merged += 1
        e["aliases"] = sorted(a for a in set(e["aliases"]) | extra
                              if match.norm(a) != nn[rep])

    n_drop = 0
    reps = sorted(set(rep_of.values()))
    for rep in reps:
        # names of every OTHER answer: an alias inside one of them would win
        # the match for the wrong entity ("peso" in "Argentine ... peso")
        others = [nn[q] for q in ids if rep_of[q] != rep]
        keep = []
        for a in pool[rep]["aliases"]:
            n = match.norm(a)
            inside = any(f" {n} " in f" {o} " for o in others)
            if _keep_alias(a, dropped) and not inside:
                keep.append(a)
            else:
                n_drop += 1
        pool[rep]["aliases"] = keep

    rep_by_name = {nn[q]: rep_of[q] for q in ids}
    parent = {}
    for child, par in (meta.get("parents") or {}).items():
        c, p = rep_by_name.get(match.norm(child)), rep_by_name.get(match.norm(par))
        if c and p and c != p:
            parent[c] = p
    for rep in reps:
        chain, q = [], parent.get(rep)
        while q and q not in chain and q != rep:
            chain.append(q)
            q = parent.get(q)
        if chain:
            pool[rep]["ancestors"] = chain
    for v in meta.get("vague", []):
        r = rep_by_name.get(match.norm(v))
        if r:
            pool[r]["vague"] = True
    return {"merged": merged, "aliases dropped": n_drop}


def cloze_stem(template):
    """The cloze sentence up to its blank, or None when the blank is not at
    the end (868 of 6000 records) - those facts are short-answer only."""
    t = template.strip()
    for blank in ("____.", "____"):
        if t.endswith(blank):
            return t[: -len(blank)].rstrip()
    return None


def assign_folds(counts: dict, n_folds: int) -> dict:
    """relation -> fold.  Largest relation first, each into the lightest fold,
    so folds are balanced in facts and no relation is ever split."""
    load = [0] * n_folds
    out = {}
    for rel, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        k = load.index(min(load))
        out[rel] = k
        load[k] += n
    return out


def fold_map(facts, n_folds: int) -> dict:
    """Balance the folds on the single-valued relations: only their facts are
    ever on an answer path, so only they are instances.  The multi-valued
    relations (fillers, hop 1) are balanced separately."""
    out = {}
    for flag in (True, False):
        out.update(assign_folds(
            Counter(f["relation"] for f in facts if f["single_valued"] == flag),
            n_folds))
    return out


def run(cfg):
    src = resolve(cfg.get("seed_data", "data/ConfiQA_cloze_clustered"))
    files = sorted(src.glob("P*.json"))
    if not files:
        raise FileNotFoundError(f"no P*.json under {src}")
    rels = load_relations()
    facts, rejected, pools = [], [], {}

    def add_to_pool(rel, qid, name, aliases):
        if not match.names(name):
            return
        e = pools.setdefault(rel, {}).setdefault(qid, {"name": name, "aliases": []})
        e["aliases"] = sorted(set(e["aliases"]) | set(aliases or []))

    for f in files:
        rel = f.stem
        meta = rels.get(rel)
        if meta is None:
            raise KeyError(f"{rel} is missing from construct/relations.yaml")
        for i, r in enumerate(json.loads(f.read_text(encoding="utf-8"))):
            fid = f"{rel}:{i}"
            s_qid, _, o_qid = ast.literal_eval(r["orig_path"])[0]
            subject = str(ast.literal_eval(r["orig_path_labeled"])[0][0])
            cf_qid = ast.literal_eval(r["cf_path"])[0][2]
            add_to_pool(rel, o_qid, r["orig_answer"], r.get("orig_alias"))
            add_to_pool(rel, cf_qid, r["cf_answer"], r.get("cf_alias"))
            cloze = r["cloze_template"].strip()
            reason = None
            if not match.names(r["orig_answer"]):
                reason = "answer shorter than 3 characters"
            elif cloze.count("____") != 1 or subject not in cloze:
                reason = "cloze template has no single blank or no subject"
            elif match.has(subject, match.names(r["orig_answer"])):
                reason = "answer is contained in the subject"
            if reason:
                rejected.append({"step": "seed", "fact_id": fid, "reason": reason})
                continue
            facts.append({
                "fact_id": fid, "relation": rel, "relation_label": meta["label"],
                "single_valued": bool(meta.get("single_valued")),
                "subject": subject, "subject_qid": s_qid,
                "gold": r["orig_answer"], "gold_qid": o_qid,
                "gold_aliases": list(r.get("orig_alias") or []),
                "question": r["question"].strip(), "cloze": cloze,
                "cloze_stem": cloze_stem(cloze)})

    log = Counter()
    for rel, pool in pools.items():
        log.update(clean_pool(pool, rels.get(rel, {})))
    print(f"[seed] pools: {dict(log)}")

    folds = fold_map(facts, int(cfg.get("n_folds", 5)))
    for f in facts:
        f["fold"] = folds[f["relation"]]

    out = seed_dir(cfg)
    write_jsonl(out / "facts.jsonl", facts)
    write_jsonl(out / "rejected.jsonl", rejected)
    (out / "pools.json").write_text(json.dumps(pools, ensure_ascii=False),
                                    encoding="utf-8")
    print(f"[seed] {len(facts)} facts, {len(rejected)} rejected, "
          f"{len(pools)} relations -> {out}")
    return facts, pools


def load(cfg):
    """(facts, pools) from disk, running the step if it has not been run."""
    from conflict_bench.construct.common import read_jsonl
    out = seed_dir(cfg)
    if not (out / "facts.jsonl").exists():
        return run(cfg)
    return (read_jsonl(out / "facts.jsonl"),
            json.loads((out / "pools.json").read_text(encoding="utf-8")))
