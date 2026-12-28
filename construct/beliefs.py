"""Step 2 - what does M know?   facts.jsonl + M -> beliefs.jsonl   (GPU)

Closed-book, per fact.  Condition 1 of the conflict definition is
"a = M(q) is stable and confident", so two things are measured:

  stable     the greedy answer to several forms of the question
             (seed question, cloze, two paraphrases) names the same entity
  confident  K sampled answers agree; their entropy and the probability of `a`
             are the two confidence rows of the taxonomy

The step has two halves, so that everything after the GPU can be redone:

  elicit     (GPU) the raw answer texts, and p(gold).  Stored with the
             settings they were produced under (`elicit`); a record made
             under other settings is elicited again.
  derive     (no model) answer texts -> clusters -> `a`, agreement, state.
             Run over ALL facts at once by `relabel`, because which words are
             boilerplate ("as of my knowledge cutoff", "the American actor")
             is learned from how often they occur across facts.  A change to
             the matcher, the pools or the thresholds is applied by re-running
             it: `build --steps contexts,measure,export` does.

An answer is identified by *which entity of the relation's answer pool it
names* (construct/match.py, canonical ids from construct/seed.py).  An answer
that names no pool entity is keyed by its first two content words that are not
boilerplate; one with no such word is its own singleton and agrees with
nothing.  A fact whose stable answer is outside the pool is `known` with
`a_qid: null` and is not used to build contexts (we could not write a sentence
that supports or contradicts it reliably).
"""
import math
import re
from collections import Counter

from conflict_bench.core import prompts
from conflict_bench.construct import match
from conflict_bench.construct.common import (Appender, model_dir, read_jsonl,
                                             write_jsonl)
from conflict_bench.construct.seed import canon, canonical_qids, load_relations

#: bump when elicitation itself changes; records of another version are redone
VERSION = 2

ABSTAIN = re.compile(
    r"\b(i (do not|don't|cannot|can't|am not|'m not|couldn't|could not)"
    r"|not sure|no (reliable |specific )?information|not aware|unable to"
    r"|not (publicly )?(known|available)|as an ai|there is no)\b", re.I)

_STOP = set("the a an is was are were of in on at to for and by with it its "
            "this that as be has have had".split())

#: a word in the answers of at least this share of facts is boilerplate
BOILER_SHARE, BOILER_MIN = 0.02, 5


def entropy_bits(counts) -> float:
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c) if n else 0.0


def select_facts(facts, limit, seed=0):
    """`limit` facts spread evenly over relations (all of them if no limit)."""
    import random
    if not limit or limit >= len(facts):
        return list(facts)
    by_rel = {}
    for f in facts:
        by_rel.setdefault(f["relation"], []).append(f)
    rng = random.Random(seed)
    for v in by_rel.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < limit:
        for rel in sorted(by_rel):
            if i < len(by_rel[rel]) and len(out) < limit:
                out.append(by_rel[rel][i])
        i += 1
    return out


def signature(bcfg) -> dict:
    return {"v": VERSION, "max_new_tokens": bcfg.get("max_new_tokens", 48),
            "samples": bcfg.get("samples", 10),
            "temperature": bcfg.get("temperature", 1.0)}


def latest(records) -> list:
    """One record per fact, the last one written."""
    return list({b["fact_id"]: b for b in records}.values())


# ------------------------------------------------------------------ derive
class Clusterer:
    """Maps a generated answer to a cluster id for one fact."""

    def __init__(self, fact, pool, boiler=frozenset()):
        stem_text = " ".join([fact["question"], fact["cloze"], fact["subject"]])
        self.stop = _STOP | set(match.norm(stem_text).split()) | set(boiler)
        self.n_single = 0
        # pool entities that the question itself mentions cannot be told apart
        # from the answer by string matching, so they are not candidates
        self.entities = [(qid, ns) for qid in canonical_qids(pool)
                         for ns in [match.names(pool[qid]["name"], pool[qid]["aliases"])]
                         if ns and not match.has(stem_text, ns)]

    def __call__(self, text) -> str:
        if ABSTAIN.search(text):
            return "ABSTAIN"
        t = f" {match.norm(text)} "
        best = (len(t) + 1, 0, None)          # earliest mention, then longest
        for qid, ns in self.entities:
            for n in ns:
                i = t.find(f" {n} ")
                if i >= 0 and (i, -len(n)) < (best[0], best[1]):
                    best = (i, -len(n), qid)
        if best[2]:
            return best[2]
        words = [w for w in t.split() if w not in self.stop and not w.isdigit()][:2]
        if not words:
            self.n_single += 1
            return f"OTHER#{self.n_single}"   # says nothing: agrees with nothing
        return "OTHER:" + " ".join(words)


def is_answer(cluster) -> bool:
    """A cluster that can be M's answer (not an abstention or a singleton)."""
    return cluster != "ABSTAIN" and not cluster.startswith("OTHER#")


def state_of(modal, sample_agree, forms_agree, n_forms, th) -> str:
    if not is_answer(modal):
        return "unknown"
    if forms_agree == n_forms:
        # every greedy form gives the same answer: weak at most, never unknown
        return "known" if sample_agree >= th["known_samples"] else "uncertain"
    if sample_agree < th["unknown_samples"]:
        return "unknown"
    if (sample_agree >= th["known_samples"]
            and forms_agree >= math.ceil(th["known_forms"] * n_forms)):
        return "known"
    return "uncertain"


def boilerplate(beliefs) -> set:
    """Words that occur in the answers of many facts: the model's framing
    ("best known", "my knowledge cutoff", "the American actor"), not an
    answer to this particular question."""
    df = Counter()
    for b in beliefs:
        texts = [f["answer"] for f in b.get("forms", {}).values()] + b.get("samples", [])
        df.update(set(match.norm(" ".join(texts)).split()))
    cut = max(BOILER_MIN, BOILER_SHARE * len(beliefs))
    return {w for w, n in df.items() if n >= cut}


def derive(b, fact, pool, th, boiler) -> dict:
    """Clusters, `a` and the state of one elicited record, from its texts."""
    cluster = Clusterer(fact, pool, boiler)
    for f in b["forms"].values():
        f["cluster"] = cluster(f["answer"])
    sc = [cluster(s) for s in b["samples"]]
    fc = [f["cluster"] for f in b["forms"].values()]

    if is_answer(fc[0]) and len(set(fc)) == 1:
        modal = fc[0]                     # unanimous greedy answer
    else:
        counts = Counter(sc)
        top = max(counts.values())
        tied = [c for c, n in counts.items() if n == top]
        greedy_q = b["forms"]["question"]["cluster"]
        modal = greedy_q if greedy_q in tied else sorted(tied)[0]
    sample_agree = sc.count(modal) / len(sc)
    forms_agree = fc.count(modal)

    in_pool = modal in pool
    b.update({
        "state": state_of(modal, sample_agree, forms_agree, len(fc), th),
        "a": pool[modal]["name"] if in_pool else None,
        "a_qid": modal if in_pool else None,
        "a_aliases": pool[modal]["aliases"] if in_pool else [],
        "a_equals_gold": bool(in_pool and modal == canon(pool, fact["gold_qid"])),
        "modal_cluster": modal,
        "sample_agree": sample_agree, "forms_agree": forms_agree,
        "n_forms": len(fc),
        "entropy_q": entropy_bits(Counter(sc).values()),
        # entities M produced at least once: never offered as a "contradicting" b
        "sampled_qids": sorted({c for c in sc + fc if c in pool}),
        "sample_clusters": sc})
    if b.get("p_a_for") != b["a_qid"]:
        b["p_a_q"], b["p_a_for"] = None, None     # stale: recomputed with M
    return b


def relabel(cfg, facts, pools) -> list:
    """Re-derive clusters, `a` and every state from the stored answer texts
    under the current matcher, pools and `beliefs:` thresholds; rewrite
    beliefs.jsonl.  No model needed.  A change of `a` leaves `p_a_q` empty
    until the next GPU run of the beliefs step fills it."""
    out = model_dir(cfg) / "beliefs.jsonl"
    beliefs = latest(read_jsonl(out))
    F = {f["fact_id"]: f for f in facts}
    th = cfg.get("beliefs", {})
    real = [b for b in beliefs if "forms" in b and b["fact_id"] in F]
    boiler = boilerplate(real)
    before = {b["fact_id"]: b.get("state") for b in real}
    for b in real:
        f = F[b["fact_id"]]
        derive(b, f, pools[f["relation"]], th, boiler)
    changed = Counter(f"{before[b['fact_id']]} -> {b['state']}" for b in real
                      if before[b["fact_id"]] not in (None, b["state"]))
    write_jsonl(out, beliefs)
    if changed:
        print("[beliefs] relabelled:", dict(changed))
    return beliefs


# ------------------------------------------------------------------ elicit
def answer_prob(model, fact, answer) -> float:
    """p(answer | q), read after an answer prefix written into M's turn.

    A chat model never starts its turn with the bare answer, so p(answer)
    straight after the question is ~1e-10 for every answer and says nothing.
    The prefix is the fact's cloze stem ("Ray Kroc is associated with the
    field of"), or "The answer is" when the fact has none."""
    prefix = fact["cloze_stem"] or "The answer is"
    prompt = prompts.render(fact["question"])[0] + prefix
    return math.exp(model.logp_continuation(
        prompt, prompts.continuation(answer, mid_text=True)))


def elicit(model, fact, rel, bcfg) -> dict:
    max_new = bcfg.get("max_new_tokens", 48)
    stems = [("question", fact["question"])]
    if fact["cloze_stem"]:
        stems.append(("cloze", fact["cloze_stem"]))
    stems += [(f"paraphrase{i + 1}", p.format(s=fact["subject"]))
              for i, p in enumerate(rel.get("paraphrases", []))]
    forms = {name: {"stem": stem,
                    "answer": model.greedy(prompts.render(stem)[0], max_new)}
             for name, stem in stems}
    samples = model.sample(prompts.render(fact["question"])[0],
                           bcfg.get("samples", 10), max_new,
                           bcfg.get("temperature", 1.0))
    return {"fact_id": fact["fact_id"], "elicit": signature(bcfg),
            "forms": forms, "samples": samples,
            "p_gold_q": answer_prob(model, fact, fact["gold"])}


def run(cfg, model, facts, pools, limit=None):
    out = model_dir(cfg) / "beliefs.jsonl"
    bcfg = cfg.get("beliefs", {})
    sig = signature(bcfg)
    have = latest(read_jsonl(out))
    done = {b["fact_id"] for b in have if b.get("elicit") == sig}
    stale = len(have) - len(done)
    todo = [f for f in select_facts(facts, limit, cfg.get("seed", 0))
            if f["fact_id"] not in done]
    rels = load_relations()
    print(f"[beliefs] {len(done)} done, {len(todo)} to elicit -> {out}"
          + (f"  ({stale} made under other settings are redone)" if stale else ""))
    w = Appender(out)
    for i, f in enumerate(todo):
        w.add(elicit(model, f, rels[f["relation"]], bcfg))
        if (i + 1) % 50 == 0:
            print(f"[beliefs] {i + 1}/{len(todo)}")
    w.close()

    beliefs = relabel(cfg, facts, pools)
    F = {f["fact_id"]: f for f in facts}
    need = [b for b in beliefs if b.get("a") and b.get("p_a_q") is None
            and b["fact_id"] in F and "forms" in b]
    for b in need:
        b["p_a_q"] = answer_prob(model, F[b["fact_id"]], b["a"])
        b["p_a_for"] = b["a_qid"]
    if need:
        write_jsonl(out, beliefs)
    print("[beliefs] states:", dict(Counter(b["state"] for b in beliefs)))
    return beliefs
