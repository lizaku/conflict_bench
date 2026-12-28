# ROADMAP.md: planned work on the code, and open ideas

What is built is in `DECISIONS.md`; what the builds found is in `FINDINGS.md`;
the paper's schedule is `PAPER_PLAN.md` (which points back here for code
items). Ordered by what blocks results first.

## 1. Before any number is reported

- **Rebuild Phi and Gemma** with the 2026-12-18 fixes (48-token answers, clean
  pools, `seed.compatible`, the `nov` filter). Check each `card.md` against
  FINDINGS.md §1.
- **Verify the CAA / ActAdd fix (DECISIONS #57)** on the full run: read `x`
  at each strength, check `norm_ratio_L*` in the saved vectors, and that the
  random control stays fluent and near 0% success. Cause found 2026-12-18: the
  vectors were as long as the hidden state and added at three layers. The
  harness fits them only on the instances it was given, so a `--limit 100` run
  refuses them (too few per class); fitting on every built instance of the
  training folds would fix that and also help the probes.
- **Explain `bow` at 0.20 vs `nov` on Gemma.** A text-only model separating `con`
  from `nov` (inverted) means the text differs between the two recipes. Suspects:
  `nov` facts come from other relations than `con` facts, so the relation mix
  leaks through the template; the 50/50 gold/swap choice; filler sets. Compare
  relation shares of `con` and `nov` per fold. If that is the cause, match `nov`
  to `con` by relation or report the AUROC within each relation.
- **Reliability (FINDINGS O3).** Add a `--resample` option, or a small script,
  that re-elicits N SV facts with another sampling seed into a separate file, and
  report κ on states. Sampling is HF `generate` and is not seeded today
  (`core/model.py::sample`): seed it per fact so a resumed build reproduces.
- **50-fact manual audit per model.** Export a sheet of (question, greedy
  answers, `a`, state, gold) to fill by hand.

## 2. Evaluation that the paper needs

- **Confidence intervals.** A cluster bootstrap over relations (items within a
  relation are not independent), 1000 resamples, on every AUROC, success and
  collateral rate. For "beats `bow`", a paired bootstrap on the difference.
- **Strength selection on training folds.** Pick each steerer's strength on the
  training relations and report it on held-out ones. Every strength is its own
  row now (DECISIONS #38), and a maximum over rows is biased upward.
- **Fluency of steered answers** (DECISIONS #39): perplexity under the unsteered
  model, or the share of `x` naming no candidate.
- **Relation base rate** next to each detector, for the cross-relation folds
  (DECISIONS #30 dropped it as a constant; a per-relation stratified AUROC is
  the replacement).
- **Cross-model comparison on shared facts**: the facts both models know with the
  same `a`.

## 3. Not built yet

- **The entailment reference baseline**: `a = M(q)`, then an NLI model checks
  each sentence against `statement(a)`, keeping contradicts / entails / neutral
  apart. It needs a choice of NLI model. Report it on `con` vs `nov`, on
  localization and on 2-hop, where it should break.
- **The component family** (activation patching, head attribution; PH3, JUICE,
  IRCAN): a student topic, `methods/components.py`.
- Repetition 2–3× (needs paraphrased statement templates); k = 3 (the seed has
  934 3-hop chains); long-form output; `π_both`.
- Fact dynamics (temporal, disputable); numeric deviation and negation as
  conflict forms. Negation would bring multi-valued relations into `con`.
- Natural (non-templated) passages: the ConFiQA counterfactual passages whose
  only edit is the answer swap, as one extra recipe valid where `a` = gold.
- A 7–8B model (Llama-3-8B-Instruct).
- SAE features, fine-tuned methods (Context-DPO and the like).

## 4. Engineering

- **KV cache in `ModelWrapper.greedy`.** Every token re-runs the full prompt;
  with 48 tokens the steering loop is the slow part of a run. A cache must work
  under hooks and logits processors alike, so test it against the cache-free
  loop on the tiny model first (identical `x`).
- **Batching** of candidate scoring: the decoding detectors recompute the same
  no-context logits, and every candidate answer is its own forward pass. A
  `(prompt, continuation) → log p` cache gives the same numbers for less.
- **The harness does not resume.** Write predictions per method and skip methods
  whose predictions exist under the same instance set.
- `pyproject.toml` with the real dependencies, so the package installs instead
  of depending on its parent folder being on `sys.path`.

## 5. Open questions

- **Unknown fact + silent context** is `irrelevant` (the breakdown's text) rather
  than `novel` (its flowchart): DECISIONS #2.
- **2-hop folds**: an instance takes its last hop's fold, so its hop-1 relation
  can be on both sides of a split (DECISIONS #25).
- **Label stability across definitions of "known"** (breakdown item 6b): every
  raw signal is stored, so states under other rules (entropy only, `p(a)` only,
  greedy forms only) can be re-derived with `beliefs.relabel` and the method
  ranking compared. Worth doing only if rankings look fragile.
- **Thresholds** (DECISIONS #6) are still the starting values. With K = 10,
  `sample_agree` has a standard error ≈ 0.13 at 0.8; a larger K for facts near
  the threshold is cheaper than a larger K everywhere.

## The previous design

`IDEAS.md` (an audit of the N/S/C/R harness, 2026-09) and the original `PLAN.md`
are in git history. The rebuild settled most of IDEAS.md:
- F1, the alias matcher: done (`construct/match.py`).
- F2 and F8, the R correction and its controls: the design was retired.
- F4 and F5, mismatched fits and stale caches: fixed by the new contract and the
  content keys.
- F6 and F7: `sampling_entropy` and the oracle flag on `margin`.

Still open from it: F3 (intervals, held-out strength) and F11b (batching), both
listed above.
