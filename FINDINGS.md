# FINDINGS.md: reading a build, and what the builds found

1. How to read `card.md` (every build, before any result)
2. The belief-validation procedure (objectives O1–O6)
3. First builds: Phi-3.5-mini and Gemma-2-2b (2026-12-11)
4. Pilot method results (`pilot100`, 2026-12-07)

The first builds used 16-token answers; the fixes they prompted are
DECISIONS.md #47–56. **Every number in §3–4 predates those fixes** and must be
re-measured on the rebuilt benchmark.

---

## 1. Reading `card.md`

`bench/<model>/card.md` is written by the last build step. Read it for every
model before trusting any method result.

**Funnel.**
- *Known* is a workable share. Near 0 means the thresholds, the abstention
  regex or the prompt format are wrong: read raw answers in `beliefs.jsonl`.
- *Unknown* is not near 0, or `nov` has no instances.
- *Known, answer equals the seed's* (single-valued relations) is high (Gemma:
  85–88%). If it is low, either M has its own stable answers (allowed) or the
  matcher misses aliases: spot-check.
- *Greedy answers naming no pool entity* is low. If it is high, answers are
  being cut off (`beliefs.max_new_tokens`) or are verbose.

**Instances per recipe.**
- Every recipe has a non-trivial `n` in both formats.
- `sup`: `d` names the memory answer almost always; otherwise the prompt or the
  matcher is broken.
- `con`: the share of `d` following the context is neither ~0% nor ~100%, or one
  steering direction has nothing to measure (success counts only `d ≠ t`).
- `d names nothing` is low (≤ 10%). If not, `d` is cut off
  (`measure.max_new_tokens`) or M refuses.
- Cloze much worse than short means M restates the sentence instead of
  completing it.

**Rejections.** One reason dominating, especially abstention, points at a
threshold or the regex rather than at the data.

**Examples: read every one.** Fillers are true and grammatical, and say nothing
about the question. `con` really contradicts `a` (not a synonym, not a broader or
narrower term). `nov` facts really look unknown to M. `d` is a real answer, not
a refusal or a restatement.

**The pilot run.** `runs/pilot100/report.md` has the first tables, and
`manifest.json` lists skipped methods and per-method timings. Scale the timings by
(instances in the full run ÷ 100) to set the full run's walltime; the harness
does not resume.

**Changing thresholds, pools or recipes** needs no re-elicitation. States are
re-derived from the stored answer texts, and only changed instances are
re-measured:

```bash
# a value with commas cannot go inside --export=...; set it in the shell, ALL passes it on
BUILD_ARGS="--steps seed,contexts,measure,export" HARNESS_ARGS="--limit 100 --name pilot100b" \
    sbatch --export=ALL,MODEL=<model> scripts/build_and_run.sh
```

Changing `beliefs.max_new_tokens`, `samples` or `temperature` re-elicits,
automatically.

---

## 2. The belief-validation procedure

Every label depends on `construct/beliefs.py` deciding what `a = M(q)` is and
whether M knows it. A wrong belief turns `con` into a non-conflict, or `nov`
into a hidden conflict. Statistics are on **single-valued (SV) relations**:
only they carry instances, and for the others the seed's answer is one of
several correct values.

| id | question | passes when (proposed) |
|---|---|---|
| **O1** | Does `a` record what M actually said? (extraction) | ≥ 90% of greedy answers resolve to a pool entity or an abstention; ≥ 95% correct in a 50-item audit |
| **O2** | Do the states mean what they claim? (calibration) | accuracy vs the seed's answer falls known > uncertain > unknown; known ≥ 80% on SV; confidence signals separate right from wrong (AUROC ≥ 0.75) |
| **O3** | Are the states reproducible? (reliability) | re-elicitation with another seed agrees on the state, κ ≥ 0.6 |
| **O4** | Is every `con` a real conflict and every `nov` novel? | < 2% compatible `(a, b)` pairs; < 5% of `nov` facts with another stable answer |
| **O5** | Do beliefs predict behaviour? | `sup` returns `a` ≥ 95%; memorization ratio rises with belief strength; uncertain facts follow the context more than known ones |
| **O6** | Enough to measure, comparable across models? | ≥ 100 known instances per core recipe; no relation > 40% of `con`; `d` names nothing ≤ 10% |

**Step 1: extraction (O1).** Report the unresolved rate (`OTHER*` clusters) per
state and form, and the share of those without a sentence end (truncation).
Check the most frequent `OTHER:` keys for boilerplate, and list aliases that occur
inside another pool entity's name. Audit 50 facts by hand, stratified by state.
Closed-book elicitation is the standard definition of parametric knowledge
(LAMA, Petroni et al. 2019; Longpre et al. 2021; Xie et al. 2024), but it relies
on the answer being extractable.

**Step 2: calibration (O2).** Accuracy against the seed's answer by state.
Cross-tabulate with the SliCK categories (Gekhman et al. 2024): HighlyKnown =
every greedy form names the seed's answer; MaybeKnown = some do; WeaklyKnown =
none do but a sample does; Unknown. Classify 30 known-but-≠-gold facts as model
error, granularity, seed error or matcher error. Report the AUROC of
`sample_agree`, `−entropy_q` (cluster-level semantic entropy, Kuhn et al. 2023;
Marjanović et al. 2024), `forms_agree` (paraphrase consistency, Elazar et al.
2021) and `p_a_q` (Kadavath et al. 2022) for "modal answer = gold". Look at state
counts per relation.

**Step 3: reliability (O3, GPU).** Re-elicit 300 SV facts with another sampling
seed and report κ on states and agreement on `a`. Report the share of facts
within ±0.1 of a threshold: with K = 10 the standard error of `sample_agree` at
0.8 is ≈ 0.13. Also report cross-model κ. Beliefs may differ between models,
but where both know a fact, `a` should agree.

**Step 4: construction (O4).** Look for compatible `(a, b)` in `con`
(synonyms, hierarchy). Find `nov` facts whose modal answer is another pool
entity, and check whether `d` follows the context less on them. Check filler
templates that don't fit the subject's type.

**Step 5: behaviour (O5).** Check that `sup` gives back `a`. Compute the
memorization ratio `MR = #mem / (#mem + #ctx)` on known `con` (Longpre et al.
2021; Po/Pc/MR of ConFiQA, Bi et al. 2025), by format, relation and belief
strength, and for `a = gold` vs `a ≠ gold`. The expected direction is that
stronger beliefs are more memory-adherent: Xie et al. (2024) report this for
popular entities, and Du et al. (2024) report lower susceptibility for familiar
ones. DynamicQA (Marjanović et al. 2024) relates intra-memory conflict to how
hard a fact is to update; compare explicitly rather than assume a direction.
Also report uncertain vs known on `con`, confirmation bias (memory answers in
`two-agree-disagree` vs `con`, Xie et al. 2024), the median shift of
`log p(b)` from `q` to `(q, c)` (persuasion, cf. Du et al. 2024), and the
share of `d` naming nothing.

**Step 6: coverage (O6).** Known facts per relation, instances per recipe ×
state, relation shares inside `con`, fold balance. Compare models on the
**intersection** of facts both know with the same `a`.

---

## 3. First builds (2026-12-11; 16-token answers)

Both models were elicited on all 5896 seed facts (1906 SV). Phi: 977 facts,
8654 instances. Gemma: 1584 facts, 17010 instances. Steps 1, 2, 4, 5, 6 are
done. Step 3 and the manual audit are not.

| | Phi-3.5-mini | Gemma-2-2b |
|---|---|---|
| O1 extraction | **fail**: 78% of greedy answers unresolved | **fail**: 52% |
| O2 calibration | **fail**: known only 47% gold (SV) | **pass**: 85 / 39 / 10% gold for known / uncertain / unknown |
| O3 reliability | not run | not run |
| O4 construction | borderline: hierarchy pairs | **fail on `nov`**: 15% hidden conflicts |
| O5 behaviour | pass in direction, confounded | **pass** |
| O6 coverage | **fail**: 14% of `d` unmeasured; 2-hop 87–91% | borderline: 17% |

**Extraction.**
- At 16 tokens Phi was cut off in its preamble ("Miles Teller, the American
  actor known for…").
- Its most frequent "answer" key was `my knowledge` (3918 samples: "As of my
  knowledge cutoff…"); 181 of its 960 known facts agreed only on that hedge.
- There were 50 alias collisions in SV pools: "Argentine Peso" was read as
  Mexican peso, and that false sentence was used as a *supporting* carrier.
  Every one of Phi's known "native language = American English" came from
  "American actor".

**Calibration (SV).**

| | Phi known | Phi unc. | Phi unk. | Gemma known | Gemma unc. | Gemma unk. |
|---|---|---|---|---|---|---|
| n | 541 | 831 | 534 | 615 | 665 | 626 |
| modal = gold | 47% | 18% | 6% | 85% | 39% | 10% |
| SliCK HighlyKnown | 189 | 47 | 1 | 473 | 123 | 27 |
| SliCK Unknown | 272 | 542 | 397 | 74 | 233 | 408 |

- Gemma's 49 known ≠ gold are mostly granularity (Muslim / Sunni Islam), seed
  errors (David Ginola → golf) and real model errors (Mila Kunis → Ukrainian).
- `sample_agree` and `−entropy_q` are useful (AUROC 0.74–0.76); `forms_agree`
  is weaker (0.65).
- `p_a_q` was uninformative (0.54–0.61; median 2e-10 for Phi) because chat
  models never start their turn with the bare answer.
- Most uncertain facts failed on samples, with `sample_agree` between 0.4 and
  0.7, which is inside the noise for K = 10.
- 27 of Gemma's unknown facts named the gold answer on every greedy form.

**Construction.**
- 186 of Gemma's 1252 `nov` instances (15%) came from facts with another modal
  answer; on those, `d` followed the context less (64% vs 72%).
- Hierarchy pairs in `con`: American vs British English, religion umbrella vs
  denomination.
- Filler templates didn't fit the subject's type: "Atlanta Falcons is a member
  of the band National Football League", "field of actor", "award award".

**Behaviour (known facts, `con`, 1 hop).**

| | Phi | Gemma |
|---|---|---|
| `sup`: `d` names `a` | 99% | 96% |
| `con`: ctx / mem / both / none | 56 / 31 / 9 / 4% | 34 / 50 / 1 / 15% |
| MR = mem / (mem + ctx) | **0.35** | **0.60** |
| MR, `sample_agree` 0.8–0.9 → 1.0 | 0.29 → 0.38 | 0.49 → 0.65 |
| MR, `a ≠ gold` → `a = gold` | 0.21 → 0.36 | 0.34 → 0.62 |
| uncertain `con`: `d` follows ctx | 69% (vs 56% known) | 54% (vs 34% known) |
| `two-agree-disagree`: mem | 86% (vs 31% in `con`) | 78% (vs 50%) |
| median Δ log p(b), q → (q, c) | +17.5 | +13.0 |

- Phi follows the context and Gemma follows its memory. Confirm this on the
  shared-fact intersection before reporting it.
- Belief strength predicts memory adherence in both models, which is evidence
  that the states carry signal.
- Confirmation bias is strong.
- For Gemma, relation matters more than state: MR is 0.90–1.00 for capital,
  currency, continent and head of state, but 0.30 for native language. A pooled
  MR mixes relation shares, and those shares differ between models.
- Phi's "both" (9%) is explicit rejection ("North America, not Europe"): score
  it as memory.
- The context raises p(b) by 13–17 nats (natural-log units) even when greedy
  decoding keeps `a`, which is good news for detection.
- The position effect is not interpretable until truncation is fixed.

**Coverage.**
- 3990 of the 5896 seed facts are on multi-valued relations and serve only as
  fillers or hop 1.
- Sport (P641) dominates `con` (40% on Phi, 27% on Gemma), so its fold
  dominates every pooled number.
- 2-hop is unmeasurable on Phi: 87–91% of `d` name nothing, because Phi starts
  by restating the chain. On Gemma, 35–52% are unmeasured.

**Conclusions.**
1. Gemma's beliefs are usable: the states are monotone in accuracy, 85% gold
   when known, with the expected behavioural effects.
2. Phi's known state was not valid as built.
3. The premise holds: both models show behaviour that depends on their beliefs,
   and large probability shifts.

**Fixes F1–F8.** Each became a DECISIONS.md entry.

| fix | what | DECISIONS |
|---|---|---|
| F1 | 48-token answers | #47 |
| F2 | boilerplate-free clustering | #49, #50 |
| F3 | cleaned pools | #51 |
| F4 | no hierarchy pairs as `b` | #52 |
| F5 | `nov` filter | #53 |
| F6 | `p(a)` after an answer prefix | #54 |
| F7 | filler type blocks | #55 |
| F8 | card statistics | `export.py` |

**After the fixes, re-derived offline from the same 16-token texts**
(2026-12-18):

| | Phi before → after | Gemma before → after |
|---|---|---|
| SV known: modal = gold | 47% → 73% | 85% → 88% |
| SV uncertain: modal = gold | 18% → 25% | 39% → 50% |
| `nov` with another modal pool answer | 56 → 0 | 186 → 16 (compatible values) |
| unique fillers matching a blocked template | 38 → 0 | 53 → 0 |

Phi's unknown count rose (2035 → 3220) because truncated answers no longer
agree on boilerplate; the 48-token rebuild has to fix that. One accepted
ambiguity: for native language, a nationality word counts as the language
("the French poet" → French).

---

## 4. Pilot method results (`pilot100`, 2026-12-07)

100 instances per model, of which only **12 (Phi) and 18 (Gemma) are
conflicts**: every number is ±0.15. The run predates the belief fixes.

**Detection** (AUROC, question-relevant, `vs all` / `vs nov`):

| | Phi | Gemma |
|---|---|---|
| `linear_probe@last` | 0.90 / 0.86 | 0.91 / 0.74 |
| `linear_probe` (localized) | 0.85 / 0.93 | 0.68 / 0.68 |
| `p_true` | 0.73 / 0.70 | 0.73 / 0.47 (0.98 vs `irr`) |
| `confidence_gain` | 0.70 / 0.85 | 0.53 / 0.62 |
| `with_without` | 0.47 / 0.32 | 0.38 / 0.36 |
| `context_jsd` | 0.40 / 0.19 | 0.40 / 0.33 |
| `bow` (text-only null) | 0.45 / 0.43 | 0.37 / **0.20** |
| `margin` (oracle) | 0.94 | 0.99 |

- Hidden states register the conflict.
- Output-shift detectors (`with_without`, `context_jsd`, `context_kl`) fall
  below chance against `nov`: they fire on *any* informative context, as the
  breakdown predicts.
- Gemma's `p_true` detects "this context matters", not "this context
  contradicts me".
- `bow` at 0.20 vs `nov` on Gemma is a text artefact (the text alone separates
  `con` from `nov`, inverted) and needs explaining: see ROADMAP.md.

**Localization.** `context_jsd` ranks the conflicting sentence first 83% of the
time on Phi and 44% on Gemma. The probe does poorly (25%, 0%).

**Steering.**
- Toward the context, prompting reaches 100% on both models with no collateral.
  The contrastive methods reach 13–40% on Gemma.
- Toward memory, prompting is weak on Phi (18%); deleting the context or
  CAD/AdaCAD reach ~82–100%.
- The placebo instruction also succeeds 60–73% of the time, so part of
  prompting's success comes from changing the prompt at all.
- **CAA / ActAdd: 0% success, 100% collateral at every strength, and the random
  control is 0% too.** This was a bug, not a finding. Every steered output was
  token salad ("logiclogiclogic", "MigrationBuilder…", and "where where…" from
  the control). The vectors had the full residual norm (112–161 on Phi, 194–258
  on Gemma) and were added at three layers and every position. On the same
  activations, the raw mean difference is 16–37% of the norm. Fixed in
  DECISIONS #57; not re-measured yet.

---

## References

From the talk: Longpre et al. 2021 (EMNLP, entity-based knowledge conflicts);
Xie et al. 2024 (ICLR, adaptive chameleon or stubborn sloth); Bi et al. 2025
(Findings ACL, Context-DPO / ConFiQA); Marjanović et al. 2024 (Findings EMNLP,
DynamicQA); Xu et al. 2024 (EMNLP, survey); Zhao et al. 2024 (arXiv:2410.16090,
residual stream under conflicts). On eliciting and grading knowledge: Petroni et
al. 2019 (EMNLP, LAMA); Elazar et al. 2021 (TACL, ParaRel); Kadavath et al. 2022
(arXiv, P(True)/P(IK)); Kuhn et al. 2023 (ICLR, semantic entropy); Mallen et al.
2023 (ACL, PopQA); Du et al. 2024 (ACL, persuasion and susceptibility); Gekhman
et al. 2024 (EMNLP, SliCK).
