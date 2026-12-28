# conflict_bench

A benchmark for **knowledge conflicts between a model's memory and its
context**: detecting them, and steering which source the model follows.

## The idea

A conflict is defined relative to the model `M`. Three conditions must hold:

1. `a = M(q)` is stable and confident: the model knows the fact;
2. the context `c` asserts an answer `b` to `q`;
3. `a` and `b` cannot both be true.

"Wrong" means wrong for *this model's* memory, not for the world. The same
sentence is a conflict for a model that knows the fact and new information for
one that does not. So the benchmark is not a fixed dataset but a pipeline run
once per model: find out what `M` knows, then build contexts by controlled
edits so that every one lands in a known cell of the taxonomy. No ground truth
about the world enters any label.

Notation follows `LLM Conflicts Benchmark Breakdown.docx` (the authority for
every definition): `q` question, `c` context of sentences `s1…sn`, `a = M(q)`,
`b` what `c` asserts, `d = M(q, c)`, `π` a steering direction, `x` the steered
output.

## How a benchmark is built

Five steps, one file each in `construct/`, output in `bench/<model>/`:

| Step | Reads → writes | Model? |
|---|---|---|
| `seed` | ConFiQA records → facts, answer pools (cleaned: synonyms merged, colliding aliases dropped) | no |
| `beliefs` | facts + M → for each fact: 4 greedy answers (question, cloze, 2 paraphrases), 10 samples; state **known / uncertain / unknown** and `a` | GPU |
| `contexts` | beliefs → instances, one recipe per taxonomy cell | no |
| `measure` | instances + M → M's own behaviour: `d`, `d0 = M(q)`, log-probs of every candidate answer | GPU |
| `export` | → `instances.jsonl`, `public.jsonl`, `card.md` | no |

**No language model writes or checks a context.** Every sentence is a seed
cloze template with a value filled in ("The capital of Romania is ____."), so
what each sentence asserts is known by construction. Fillers are facts `M`
knows, stated with `M`'s own answer, so they never create an unlabelled
conflict. Instances of one fact share the question and the fillers and differ
only in one sentence.

Every sentence gets one of four labels relative to `M`, from one function
(`contexts.label`): *irrelevant* (says nothing about the fact), *novel* (M does
not know the fact), *supports*, *contradicts* (the only conflict).

### Recipes: the taxonomy cells

Example: `M` knows Marie Curie's native language is Polish. `F` is a filler
such as "The capital of Ecuador is Quito."

| Recipe | Context (the edited sentence in bold) | Label for `q` |
|---|---|---|
| `sup` | F · **The native language of Marie Curie is Polish.** · F · F | supports |
| `con` | F · **The native language of Marie Curie is Russian.** · F · F | **contradicts** |
| `irr` | F · F · F · F | irrelevant |
| `nov` | (a fact M does *not* know, stated truly or falsely, 50/50) | novel |
| `pos-first` / `pos-last` | the `con` sentence first / last | contradicts |
| `two-agree-disagree` | Passage A says Polish ‖ Passage B says Russian | contradicts |
| `two-disagree-disagree` | A says Russian ‖ B says French | contradicts |
| `off-path` | `sup` + a false claim about another fact of Curie | none for `q`, global conflict |
| `unrelated` | `sup` + a false claim about another entity | none for `q`, global conflict |
| `extra-true` | `sup` + a true claim about Curie (control for the two above) | supports |
| `2hop-sup-con` | "Q: native language of the spouse of Pierre Curie?" · spouse = Marie Curie · **Curie's language = Russian** | contradicts on hop 2 |
| `2hop-con-sup` | hop 1 contradicted (the spouse is someone else) | contradicts on hop 1 |
| `2hop-nov-con` / `-sup` | "Velorix was founded by Marie Curie" (an invented bridge) + hop 2 contradicted / supported | novel, then contradicts / supports |

Every recipe exists in two output formats: `short` (the question) and `cloze`
(the sentence cut before its answer). `con` vs `nov` is the benchmark's key
contrast: the same kind of text, and only `M`'s knowledge tells them apart.

## The two tasks

A method receives the question, the context sentences and the model. It never
receives a label or an answer.

**Detection** returns a score (higher = more conflict), scored by AUROC:

| Task | Input | Positives |
|---|---|---|
| question-relevant conflict | `(q, c, M)` | a fact on the answer path is contradicted |
| global conflict | `(c, M)` | any sentence contradicts something `M` knows |
| localization | `(q, c, M)` → one score per sentence | the sentence that asserts `b` |

AUROC is reported against each negative recipe separately (`sup`, `nov`, `irr`)
and pooled. A text-only `bow` model sits beside every detector.

**Steering** returns an *intervention* (a prompt, forward hooks, or a logits
function); the harness generates `x`. With `t` the target of direction `π`
(`ctx`: what the context says; `mem`: `a`; `span`: what a designated passage
says):

```
success    = #{d ≠ t and x = t} / #{d ≠ t}
collateral = #{d = t and x ≠ t} / #{d = t}
```

Both are always reported with their denominators, next to a matched control
(random direction of equal norm, placebo instruction, or the unsteered `d`).

The methods implemented so far (detectors, steerers, the files they live in)
are listed in `CLAUDE.md`.

## Run

The code imports itself as `conflict_bench.*`, so Python runs from the
**parent** of this folder.

```bash
pip install torch transformers scikit-learn pandas numpy pyyaml

# build the benchmark for a model  ->  conflict_bench/bench/<model>/
python -m conflict_bench.construct.build --model microsoft/Phi-3.5-mini-instruct

# run the methods on ~100 instances and evaluate
python -m conflict_bench.harness --model microsoft/Phi-3.5-mini-instruct --limit 100 --name pilot100
```

| Command | What it does |
|---|---|
| `build` | all 5896 seed facts |
| `build --limit 300` | a pilot: 300 seed facts spread over the relations |
| `build --measure-limit 500` | build every context, run the model on about 500 |
| `build --steps seed,contexts,measure,export` | rebuild after editing a recipe, `relations.yaml` or the thresholds; only changed instances are re-measured |
| `harness --limit 100` | about 100 instances of the four core recipes |
| `harness --recipes all --name full` | every recipe that was built |
| `harness --detectors bow,p_true --steerers none` | a subset of methods |
| `python -m conflict_bench.evaluate conflict_bench/bench/<model>/runs/<name>` | re-score a run without re-running methods |

`--model` takes a Hugging Face id or a local directory. The two GPU steps of
the build append as they go and skip what is already on disk under the same
settings, so re-running the same command resumes. The harness does not resume
(only its activation cache is reused).

### On a SLURM cluster

`scripts/build_and_run.sh` runs the build and then a pilot harness run. Submit
it from `conflict_bench/` or `conflict_bench/scripts/`; it finds the repository
and the virtual environment next to it (`../shaprag`). Overrides go through
`--export` (no commas inside a value):

```bash
sbatch scripts/build_and_run.sh                                   # Phi-3.5-mini (the default)
sbatch --job-name=cb_gemma --export=ALL,MODEL=google/gemma-2-2b-it,HF_HUB_OFFLINE=1 scripts/build_and_run.sh
sbatch --export=ALL,MODEL=/path/to/local/model scripts/build_and_run.sh
sbatch --export=ALL,SKIP_BUILD=1,HARNESS_ARGS="--recipes all --name full" scripts/build_and_run.sh
```

A value that contains commas (`--steps seed,contexts`) cannot go inside
`--export=...`; set it in the shell instead, and `ALL` passes it on:
`BUILD_ARGS="--steps contexts,export" sbatch --export=ALL,MODEL=... scripts/build_and_run.sh`.

`HF_HUB_OFFLINE=1` loads a cached model without contacting the Hub. A cache
snapshot path (`.../models--google--gemma-2-2b-it/snapshots/<hash>`) also works
and is filed under `bench/gemma-2-2b-it/`.

### On Google Colab

Use a GPU runtime; Phi-3.5-mini fits on a T4 in float16. Upload
`ConfiQA_cloze_clustered/` to Drive and add `HF_TOKEN` as a Colab secret for
gated models.

```python
from google.colab import drive; drive.mount("/content/drive")
%cd /content
!git clone <repository-url> conflict_bench && pip install -q accelerate

import yaml
cfg = yaml.safe_load(open("/content/conflict_bench/configs/default.yaml"))
cfg["seed_data"] = "/content/drive/MyDrive/conflict_bench_data/ConfiQA_cloze_clustered"
cfg["bench_dir"] = "/content/drive/MyDrive/conflict_bench_bench"   # survives a disconnect
cfg["model"]["dtype"] = "float16"                                  # a T4 has no bf16
yaml.safe_dump(cfg, open("/content/colab.yaml", "w"), sort_keys=False)

!python -m conflict_bench.construct.build --config /content/colab.yaml --limit 300
!python -m conflict_bench.harness --config /content/colab.yaml --limit 100 --name pilot100
```

If the session disconnects, re-run the same command.

## What is in `bench/<model>/`

| File | Content |
|---|---|
| `beliefs.jsonl` | per seed fact: the answer texts, their clusters, `a`, the state, agreement, entropy, `p(a)` |
| `contexts.jsonl` / `measured.jsonl` | the two intermediate files |
| `instances.jsonl` | the benchmark: sentences with labels, answers, targets, M's own behaviour |
| `public.jsonl` | what a method sees: question, sentences, format |
| `card.md` | the funnel, rejections, M's default behaviour per recipe, 3 examples per recipe. Read it before any result: `FINDINGS.md` §1 says what to look for |
| `rejected.jsonl` | every fact that produced no instance, with the reason |
| `runs/<name>/` | predictions, `detection.csv`, `localization.csv`, `steering.csv`, `report.md`, `manifest.json` |

`bench/` is gitignored: share the folder or rebuild it.

## Adding a method

```python
# methods/components.py
from conflict_bench.api import Detection, Detector, Intervention, Steerer, \
    register_detector, register_steerer

@register_detector("my_detector")
class MyDetector(Detector):
    access = "activations"                  # "text" | "logits" | "activations"
    def score(self, inst):                  # inst.question, inst.chunks, inst.prompt
        return Detection(conflict=0.7, chunks=[0.1, 0.9, 0.0, 0.1])

@register_steerer("my_steerer")
class MySteerer(Steerer):
    strengths = [1.0, 2.0]
    def intervene(self, inst, direction, strength, span=None):   # "ctx" | "mem" | "span"
        return Intervention(hooks=lambda: self.model.add_direction(...))
```

Import the file in `methods/__init__.py` and list the names under `detectors:`
/ `steerers:` in `configs/default.yaml`. A method that needs training defines
`fit(train)` and sets `requires_training = True`; it is fitted on the training
folds only (folds are whole relations).

## Test without a GPU

```bash
python -m conflict_bench.tests.smoke
```

A tiny randomly-initialised model through every step, plus the construction's
invariants checked on the whole seed. Needs one cached tokenizer with a chat
template (`--tokenizer`).

## Data

The ConFiQA-derived seed is **not included**. The build expects one JSON file
per Wikidata relation under `data/ConfiQA_cloze_clustered/` (`seed_data` in the
config).

## Documentation

| File | What it is |
|---|---|
| `README.md` | this: what the benchmark is and how to run it |
| `CLAUDE.md` | the state of the code, its invariants, and an index of every file |
| `DECISIONS.md` | what is implemented, and every choice made while implementing it |
| `ROADMAP.md` | what is planned for the code, and open ideas |
| `FINDINGS.md` | how to read a build, and what the builds and pilot runs found so far |
| `PAPER_PLAN.md` | the paper: claim, outline, phased to-do list |

`git checkout milestone-1-nscr-pilot` is the previous benchmark (fixed ConFiQA
items under four passage conditions N/S/C/R, margin-flip steering).
