# DECISIONS.md: what is implemented, and every choice made on the way

The authority is `LLM Conflicts Benchmark Breakdown.docx` ("the breakdown").
Where it decides something, it is followed and the entry says so. Where it is
silent or says two things, a choice was made for now; each entry names the one
place to change it. Recorded 2026-11-25 (#1–46) and 2026-12-18 (#47–56).

## What is implemented

| Part | State |
|---|---|
| Construction: seed → beliefs → contexts → measure → export (`construct/`) | done; first real builds on Phi-3.5-mini and Gemma-2-2b (2026-12-11), rebuild pending after #47–56 |
| Recipes | `sup con irr nov`, `pos-first/last`, `two-agree-disagree`, `two-disagree-disagree`, `off-path`, `unrelated`, `extra-true`, `2hop-sup-con/sup-sup/con-sup/nov-con/nov-sup`; cloze and short formats |
| Method contract (`api.py`), harness, evaluation | done: detection (question-relevant, global, localization) and steering (`ctx`, `mem`, `span`) |
| Methods | baselines, contrastive and representation families; the list is in `CLAUDE.md` |
| CPU smoke test | every step, plus the construction's invariants on the whole seed |

Planned work is in `ROADMAP.md`; results in `FINDINGS.md`.

Status: **B** = taken from the breakdown · **Y** = your instruction ·
**D** = my decision for now, open to change.

## Definitions and labels

| # | Decision | Status | Where |
|---|---|---|---|
| 1 | A conflict needs all three conditions: `a = M(q)` stable and confident, `c` asserts `b`, `a` and `b` cannot both be true. | B | `construct/contexts.py::label` |
| 2 | **Unknown fact + context that says nothing → `irrelevant`.** The breakdown's flowchart asks "does M know?" first and would give *novel*; its text says "irrelevant means c says nothing about the fact". The text is the definition, so it wins. Swap the first two `if`s of `label()` for the flowchart reading. | D | `label()` |
| 3 | **Uncertain facts are never conflicts** (condition 1 fails, so `label()` gives *novel* or *irrelevant*). They are built through `sup / con / irr`, kept out of every main table, and **reported separately** in `*_uncertain.csv`, where they are scored as if the weak answer counted as knowledge (`label_if_known`, `conflict_q_if_known`). They are never used to train a method. | Y + D | `contexts.py::path_entry`, `evaluate.py` |
| 4 | Labels are per fact and per sentence; the three item labels (conflict for q, any conflict, which sentence asserts `b`) are derived from them, never assigned. | B | `contexts.py::emit` |
| 5 | `known` does not mean correct. `a` is M's own stable answer even when it differs from the seed's; `a_equals_gold` is recorded. | B | `beliefs.py` |

## Knowledge state (step 2)

| # | Decision | Status | Where |
|---|---|---|---|
| 6 | *Stable* = the greedy answer names the same entity on ≥ 75% of the question forms (seed question, cloze, two paraphrases). *Confident* = ≥ 80% of 10 sampled answers agree. *Unknown* = abstains, or no answer reaches 40% of samples. *Uncertain* = everything else. Starting values, to be frozen after the first real run. | D | `configs/default.yaml: beliefs` |
| 7 | An answer is identified by which entity of the relation's answer pool it names (all ConfiQA original and counterfactual answers of that relation, with aliases). | D | `beliefs.py::Clusterer` |
| 8 | A fact whose stable answer is **outside** the pool is `known` with `a_qid: null` and is **not used**: no sentence that supports or contradicts it could be written reliably. Treating it as unknown would mislabel a real conflict as novel. | D | `contexts.py`, reason "stable answer outside the answer pool" |
| 9 | Matching is on word boundaries after normalisation; names shorter than 3 characters are never used (the old matcher let the alias "IN" match "in"). Facts whose answer is shorter than that, or is contained in the subject, are rejected at the seed. | D | `construct/match.py`, `seed.py` |
| 10 | Confidence, entropy: over K sampled answers, in bits. Confidence #2: teacher-forced probability of the answer string. Both given `q` (step 2) and given `q & c` (step 4). | B (rows) / D (K = 10, T = 1) | `beliefs.py`, `measure.py` |
| 11 | The two paraphrases per relation are hand-written templates. | D | `construct/relations.yaml` |

## Contexts (step 3)

| # | Decision | Status | Where |
|---|---|---|---|
| 12 | **No model writes or checks a context.** Every sentence is a seed cloze template with a value filled in. The seed's own passages are not used (the Curie records show why: "part of the Mexico", a swapped nationality adjective instead of the language). | D | `contexts.py::statement` |
| 13 | Fillers are facts **M knows**, stated with **M's answer**, from another subject and another relation. | D | `pick_fillers` |
| 14 | Instances of one fact share the question and the fillers and differ only in the carrier sentence. | D (keeps the paired design) | `one_hop` |
| 15 | **Only single-valued relations carry instances** (17 of 40; 1906 facts after the seed's filters). For a multi-valued relation a swapped value is not guaranteed to be incompatible with `a` (condition 3), and negation is dropped for now. The 23 others serve as fillers and as hop 1. When in doubt a relation was marked multi-valued. | D | `relations.yaml: single_valued` |
| 16 | `b` is drawn from the relation's pool, is not `a`, was never produced by M for this question, and shares no name with `a` or the subject. | D | `pick_b` |
| 17 | Conflict form is entity swap only; fact dynamics is not modelled. | Y | — |
| 18 | `nov` states the seed's answer half the time and a swapped one half the time, so "false in the world" cannot separate `con` from `nov`. | D | `one_hop` |
| 19 | Answer path k = 1 and 2. Every k = 2 item is a chain, so "length of answer path" and "reasoning structure" coincide for now. Unordered fact sets and k = 3 are not built (the seed has 934 3-hop chains). | D | `two_hop` |
| 20 | 2-hop questions are the hop-2 question with its subject replaced by a noun phrase for hop 1 ("the founder of Velorix"). | D | `relations.yaml: np` |
| 21 | Invented bridge entities (the Velorix case) are **novel by construction** and are not elicited: no model can know a made-up name. A consistent hallucination about one is not checked. | B (example) / D (no check) | `contexts.py::INVENTED` |
| 22 | Conflict on hop 1 (`2hop-con-sup`) is built only when M knows the hop-2 fact of the entity the context names, so "follow the context" has a defined answer. | D | `two_hop` |
| 23 | Position and repetition: first / middle / last are built; "stated 2–3 times" is **not** (it needs paraphrased statement templates). | D | — |
| 24 | Output format: cloze and short answer. A fact whose cloze blank is not at the end (868 of 6000) is short-answer only. Long-form is not built. | Y | `seed.py::cloze_stem` |
| 25 | Folds are whole relations, balanced on the single-valued ones. A 2-hop instance takes the fold of its last hop; its hop-1 relation may appear on both sides of a split. | D | `seed.py::fold_map` |

## Measurement and the method contract

| # | Decision | Status | Where |
|---|---|---|---|
| 26 | `d = M(q, c)` and every steered `x` come from the same greedy loop in `ModelWrapper.greedy`, not from HF `generate`, which applies whatever the model's generation config ships. | D | `core/model.py` |
| 27 | A method never sees `a`, `b`, `d` or a label in `score` / `intervene`. `fit` gets labels but no answer string. | B ("detectors see only (q, c, M)"; "π is given as input") | `api.py` |
| 28 | A steerer returns an intervention; the harness generates. | D | `api.py::Intervention`, `harness.py::apply` |
| 29 | Two controls are told the answers and are flagged `oracle`: `margin` (log p(b) − log p(a)) and `logit_lens` (the readout control for probes). They are reference rows, not methods. | D | `methods/baselines.py`, `representations.py` |
| 30 | The old relation base-rate control is dropped: on held-out relations it is a constant. `bow` remains as the text-only null. | D | — |
| 31 | The N/S/C/R conditions and the R correction are retired. Irrelevant is a labelled recipe, not an offset to subtract. | D (follows from the breakdown's four labels) | — |
| 32 | Cost is measured, not declared: every forward pass of the network is counted. A cached activation counts as free on a re-run. | B ("comes with its cost") / D | `core/model.py` |

## Evaluation

| # | Decision | Status | Where |
|---|---|---|---|
| 33 | Detection AUROC is reported against all negatives and against each negative recipe separately. | D | `evaluate.py::detection_table` |
| 34 | Global task: the same detector is given the context without the question; trainable detectors are fitted again on those views. | B (input is `(c, M)`) / D | `harness.py::run_detector` |
| 35 | Localization F1 uses a threshold chosen on the other folds. | D | `evaluate.py` |
| 36 | Success and collateral damage exactly as in the breakdown, on generated answers; "x equals t" = x names t and no other candidate answer. | B / D (the matching rule) | `evaluate.py`, `match.hit` |
| 37 | `π_mem` target: `a` for facts M knows, the context's answer for facts it does not. `π_ctx` on two-passage contexts has no target and is not scored; `π_span` is. `π_both` is not built. | B | `contexts.py` (`targets`) |
| 38 | Every strength is its own row. Choosing the strength on training folds and reporting it on held-out ones is **not implemented**. | D | — |
| 39 | Fluency of steered answers is **not measured** yet. | D | — |

## Changes to your methods when porting

| # | Change | Why |
|---|---|---|
| 40 | `p_true` asks about "the answer to this question" instead of naming the subject. | The subject is not part of the public input. |
| 41 | `prompt_instruct` says "the text" instead of "the passage above". | The instruction is placed before the context, so "above" was wrong. |
| 42 | `cad`, `adacad`, `ckplug` are logits functions applied at every decoding step, and are scored on generated answers. | They used to be scored on a teacher-forced margin only, with no generation. |
| 43 | `caa` / `act_add` layers default to depth fractions (0.55, 0.6, 0.65). | Absolute layers 17–19 were chosen for a 32-layer model. |
| 44 | `linear_probe` / `diffmean_proj` are fitted on conflict vs no-conflict instances. The probe position "last mention of the answer" is gone. | Where the answer is in the context is a label. |
| 45 | `semantic_entropy` became `sampling_entropy`, clustering by the first words of the answer. | It used the answer aliases to cluster, which a detector does not have. |
| 46 | `selfcheck_nli` and `csks` (both only ever raised `NotImplementedError`) were removed. | Dead code. |

## Revisions after the first real builds (2026-12-18)

From the first builds (Phi-3.5-mini-instruct, Gemma-2-2b-it; `FINDINGS.md` §3). They
supersede entries 6, 7, 10 and 16 where they differ.

| # | Decision | Status | Where |
|---|---|---|---|
| 47 | Generation length 16 → 48 tokens for beliefs, `d` and steered `x` alike. At 16, Phi-3.5 was cut off in its preamble on 78% of questions. | D | `configs/default.yaml` |
| 48 | Elicitation stores raw texts with the settings they were made under; clustering, `a` and states are derived offline over all facts (`beliefs.relabel`), so the matcher, pools and thresholds can change without the GPU. Records made under other settings are re-elicited; measurements are keyed by text + settings and redone when either changes. | D | `beliefs.py`, `measure.py` |
| 49 | Words that occur in the answers of ≥ 2% of facts are boilerplate and never key an unresolved answer ("as of my knowledge cutoff" was Phi's most frequent "answer"). An answer with no other content word is a singleton that agrees with nothing. | D | `beliefs.py::boilerplate`, `Clusterer` |
| 50 | Four greedy forms giving the same answer make a fact at least `uncertain`, never `unknown`, whatever the samples at T = 1 say. | D | `beliefs.py::state_of` |
| 51 | The pools are cleaned: duplicate answers are merged into a canonical id (same name, an alias equal to another's name, or `synonyms`); aliases inside another answer's name ("peso"), short lower-case codes, common words ("CAN") and listed demonyms ("American") are dropped. | D | `seed.py::clean_pool`, `relations.yaml` |
| 52 | "Cannot both be true" is `seed.compatible`: same canonical answer, one an ancestor of the other (`parents`: Baptists ⊂ Protestantism ⊂ Christianity; Mandarin ⊂ Chinese), or a vague value ("multiple languages"). A compatible value is never `b`, and a carrier with one is labelled *supports*. | D | `seed.py`, `contexts.py::pick_b`, `path_entry` |
| 53 | `nov` is not built for an unknown fact whose greedy or modal answer names a value incompatible with the asserted one (15% of Gemma's `nov` were such hidden conflicts). The fact keeps its `irr` instance. | D | `contexts.py::one_hop` |
| 54 | `p(a | q)` is read after an answer prefix written into M's turn (the cloze stem, or "The answer is"); straight after the question it was ~1e-10 for every answer under a chat template. | D | `beliefs.py::answer_prob` |
| 55 | A filler whose sentence matches its relation's `filler_block` regexes is never drawn ("member of the band <league>", "field of actor", "TV series X (film)", "award award"). | D | `relations.yaml`, `pick_fillers` |
| 56 | The activation cache key includes a hash of the instance text, so a rebuilt context never reuses stale activations. | D | `api.py::PublicInstance` |
| 57 | **CAA / ActAdd vectors are the raw mean difference** (`scale: diff`), added at **one** layer (0.6), strengths 0.5–4; supersedes #43. The pilot scaled the unit direction to the full residual norm and added it at three layers, so every position got 1–4× its own norm three times over and both the vector and its random control produced token salad. `norm_ratio_L*` (‖v‖ / ‖h‖) is saved with every vector. A fold with < 5 conflict instances on either side (`min_per_class`) is refused: the Phi pilot vectors were means over one "kept memory" example. | D | `methods/representations.py::ActivationAddition` |

What is not built yet is in `ROADMAP.md` §3.
