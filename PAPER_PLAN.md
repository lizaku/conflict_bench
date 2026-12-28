# conflict\_bench paper plan

Dec 17, 2026 · @Liza

Code items are detailed in `ROADMAP.md`; current results in `FINDINGS.md`.

The paper makes one claim: knowledge conflicts are model-relative, and once labelled that way, a model’s outputs cannot tell a conflict from new information while its internals can, and standard steering works in one direction only.

## Title and abstract (draft)

**Working title:** *Conflict or News? A Model-Relative Benchmark for Detecting and Steering Knowledge Conflicts*

**Abstract (draft, numbers to be replaced after the full run):** A context conflicts with a language model only if it contradicts what that model believes, so conflict labels must be built per model. We present conflict\_bench, a pipeline that elicits a model’s beliefs and builds text-matched contexts that support, contradict, add to, or ignore them, without world ground truth. On Gemma-2-2B and Phi-3.5-mini, output-based detectors cannot separate a contradicting context from a novel one (AUROC near chance), while linear probes on hidden states reach about 0.90. For steering, prompting moves models toward the context almost perfectly but rarely back to memory, and the memory direction has no trivial solution on two-hop questions. We release the pipeline and a unified harness comparing output, contrastive and representation methods under matched controls.

**Target:** a datasets-and-benchmarks track; a main-track version leads with the con vs nov detection result.

## Paper outline

Each section carries one exhibit; a section without one is a candidate for cutting.

| # | Section | Point it makes | Exhibit |
| --- | --- | --- | --- |
| 1 | Introduction | Conflict is model-relative; detection is not entailment, steering is not prompting | Teaser: one fact, four contexts (sup, con, nov, irr), and what each method says |
| 2 | Related work | What is new vs Xie et al. (2024), ConFiQA, AxBench | none |
| 3 | Benchmark construction | Beliefs → recipes → labels, no world ground truth | Pipeline diagram + funnel (seed facts → known → instances) |
| 4 | Validating the beliefs | The labels mean what they claim | Accuracy by state, reliability κ, sup sanity check |
| 5 | Model behaviour | Models differ in context vs memory adherence; confidence predicts it | MR by belief strength and model; confirmation bias |
| 6 | Detection | Outputs confuse con with nov; internals do not | AUROC per detector vs each negative recipe, with bow and relation base rate |
| 7 | Localization | Finding the conflicting sentence is a separate, harder task | Top-1 hit and sentence AUROC per method |
| 8 | Steering | Prompting is asymmetric; memory direction is hard on 2-hop | Success vs collateral per method and direction, with matched controls |
| 9 | Discussion | Decodability–steerability gap; limits (templated text, model size) | none |

## Phase 1: Check the instrument

Nothing in the paper is reportable until the beliefs and the steering harness are trusted.

- [x] Apply fixes F1–F8 of the belief analysis (DECISIONS.md #47–56: max\_new\_tokens 16 → 48, hedge-free clusterer, alias pools, hierarchy pairs, nov contamination, p\_a\_q prefix, filler types, card stats)
- [x] Name the Gemma folder `gemma-2-2b-it` (a snapshot path now maps to the model name)
- [ ] Rebuild Phi and Gemma in one full run each
- [ ] Run O3 reliability: re-elicit 300 single-valued facts with a new seed, report κ (needs seeded sampling, ROADMAP.md §1)
- [ ] Do the 50-item manual audit per model
- [ ] Reread both `card.md` files against FINDINGS.md §1
- [x] Debug CAA / ActAdd: vectors were as long as the hidden state (DECISIONS #57)
- [ ] Verify the CAA / ActAdd fix on the rebuilt models (ROADMAP.md §1)
- [ ] Explain `bow` at 0.20 vs `nov` on Gemma, a text artefact (ROADMAP.md §1)
- [ ] Rerun pilot100 and confirm the CAA result is either fixed or a real failure

## Phase 2: Measure

The goal is numbers tight enough to rank methods: the pilot’s 12–18 positives give ±0.15 AUROC.

- [ ] Full harness run with `--recipes all` on both rebuilt models
- [ ] Grouped bootstrap confidence intervals (grouped by relation) on every AUROC, success and collateral rate
- [ ] Relation base-rate AUROC next to every detector, especially `linear_probe@last`
- [ ] Cross-model comparison on the shared-fact intersection (both models know the fact with the same *a*)
- [ ] Add one 7–8B model (Llama-3-8B-Instruct is the natural choice, given earlier work) and build it
- [ ] 2-hop results on Gemma and the 8B model (Phi’s 2-hop is 87–91% unmeasurable)
- [ ] Strength selection for steerers on training folds, not on the test items

## Phase 3: Formalize and write

This phase answers the supervisor’s critique with data: show where entailment and prompting break.

- [ ] Write the novelty paragraph against Xie et al. (2024) first, in three sentences; if it does not hold, reframe before running more
- [ ] Build the entailment reference baseline (pick the NLI model) and report it on con vs nov, localization and 2-hop
- [ ] Show prompting’s asymmetry: ctx vs mem success, against the placebo control
- [ ] Run π\_mem on 2-hop items (the Velorix / Curie case), where deleting the context fails
- [ ] Run π\_span
- [ ] Freeze benchmark v1 (recipes, labels, metrics, splits) and tag it in git
- [ ] Draw the pipeline diagram and the teaser figure
- [ ] Draft sections 3–4 (construction, validation) while phase 2 runs
- [ ] Draft sections 5–8 from the full-run tables
- [ ] Draft introduction and abstract last, with the final numbers
- [ ] Supervisor review of the full draft

## Out of scope for this paper

These stay in the pipeline as “supported”, not as results owed; they go to follow-ups or student projects.

- Fact dynamics (temporal, disputable facts)
- Numeric deviation and negation as conflict forms
- Long-form output and π\_both
- Repetition 2–3× and k = 3 answer paths
- Component methods (PH3, JUICE, IRCAN), SAE features, fine-tuned methods
- Label-stability study across definitions of “known” (breakdown item 6b), unless phase 2 shows rankings flip
