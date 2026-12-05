# Advanced research: what really predicts the class

Branch `advanced-research` (local only), 5 December 2026. Goal: find the best method for node classification on
dmg777k and BGS+, starting from the team's M4 experiments (`experiments/README.md`), and learn which ideas work.
Code: `research/`. Numbers: `research/results/`. Figures: `research/figures/`.

## Summary

1. **The best methods beat the team's best M4 configuration by about 0.16 macro F1 on dmg777k and 0.15–0.20 on BGS+.** They are not walk embeddings. They read the words inside literals.

   | | dmg777k valid | dmg777k test | BGS+ CV (5×10) | BGS+ spatial blocks | BGS+ test (29) |
   |---|---|---|---|---|---|
   | Team M4 best (`geo_best_hubs10`) | 0.705 | 0.691 | 0.795 | 0.684 | 0.758 |
   | Words TF-IDF + logistic regression | 0.866 | 0.841 | 0.924 | 0.848 | 0.919 |
   | **Self-training, words + 0.3 neighbourhood** (dmg777k pick) | **0.901** | 0.852 | 0.917 | – | 0.919 |
   | **Stack: words + geo-context** (BGS+ pick) | 0.831 | **0.864** | **0.940** | **0.886** | **0.961** |

2. **The class signal sits in literal text, and RDF2Vec and GeoRDF2Vec cannot read it.** A walk sees a description literal as one opaque token that occurs once in the graph. TF-IDF of the words in a monument's own literals reaches 0.866 on dmg777k; the best walk embedding reaches 0.705. On dmg777k almost all of it is in `dc:description` (0.851 alone, 0.417 without it).
3. **The official dmg777k split is not random.** A classifier tells train from valid/test apart with AUC 0.92–0.98, from words, neighbours or location alone. Test monuments mostly have long, multi-part register descriptions that are rare in train (36% of test nodes vs 8% of train). This is why the "official validation is harder" effect appears in M4, and why structure features (hubs, photographers, walk embeddings) transfer badly.
4. **Geography helps only on BGS+, and only when it enters through the neighbours' content.** Grid cells memorise regions: 0.80 on random folds, 0.38 on unseen regions. *Geo-context* (the averaged words of the 10 nearest rock units, no labels used) keeps 0.69 on unseen regions, and stacked with the unit's own words it is the most robust model (0.886 on unseen regions). On dmg777k, location carries almost no class signal.
5. **GeoRDF2Vec's geographic walk biasing changed nothing anywhere we measured.** This holds in M4's walk embeddings and here in exact expected-walk text features: uniform and geo-weighted transitions differ by ≤0.007.
6. **Splitting literals into word nodes is the best fix for walk embeddings.** GeoRDF2Vec best + word nodes gives 0.784 valid / 0.769 test on dmg777k, against 0.705 / 0.691 for M4's best, and 0.806 vs 0.795 CV on BGS+ (one seed each). Walks still stay well below reading the words directly. They reach a word node on only ~1.5% of steps.
7. **Did not work:** expected-walk (propagated) text features, sentence encoders (MiniLM, e5-small) instead of TF-IDF, class-balanced weights, char n-grams, bigrams, head words, per-description classification, and fusion by plain concatenation on dmg777k. Details in [Negative results](#negative-results).

![Overview](figures/overview.png)

## Setup

Same data, labels and protocols as M4 (`research/common.py` reimplements `experiments/run.py`'s evaluation for any feature matrix):
- **dmg777k:** fit on train, choose C (and any other hyperparameter) on valid, report valid. Test: fit on train + valid, score once.
- **BGS+:** 5-fold CV repeated 10 times over train + valid (117 units), C chosen by inner 3-fold CV. Screening used 3 repeats.
- **Spatial blocks:** the M4 protocol of `experiments/evaluate.py` (k-means blocks, no test node shares a block with a training node).
- **Metric:** macro F1, with accuracy and MCC in `research/results/final.csv`.
- **Classifier:** logistic regression throughout; the features are what changes.

The walk embedding was reproduced first with our runner (`research/embed.py`, the M4 walker):

| | Ours | M4 |
|---|---|---|
| dmg777k `rdf2vec_through_literals`, valid | 0.686 | 0.677 ± 0.012 |
| BGS+ `rdf2vec_through_literals`, CV | 0.756 | 0.761 ± 0.044 |

**Feature blocks** (`research/features.py`, `blocks.py`, `geo_context.py`):

| Block | What it is |
|---|---|
| words | TF-IDF of the words in all string literals within 1 hop (dmg777k) or 2 hops (BGS+) of the node, stop-word-like terms down-weighted by IDF |
| neighbourhood bag | binary bag of `predicate=object` and `predicate1.predicate2=object` paths up to 2 hops: what short walks see, without sampling |
| grid | one-hot grid cells (2–100 km) of the node's location after relation-aware flooding |
| geo-context | mean TF-IDF words of the k = 10 nearest entities of the same kind (rock units / monuments), labelled or not; no labels used |
| walk embedding | RDF2Vec, walks through literals (M4 E1 b), seed 0 |

**Stacking** (`stacking.py`): one LR per block, then an LR on their out-of-fold log-probabilities.

**Self-training** (`selftrain.py`): the text model labels unlabelled nodes it is ≥ 90% sure of, three rounds; a final model is fit on true + pseudo labels. Only the features of the unlabelled valid/test nodes are used, never their labels: the same transductive setting as the embeddings.

## 1. Where the signal is

![Text ablation](figures/text_ablation.png)

- **dmg777k:**
  - The classes are, from their most predictive words: 0 castles and estates (*kasteel, landhuis, buitenplaats*), 1 town houses (*pand, pakhuis, lijstgevel*), 2 mills (*molen, korenmolen, bovenkruier*), 3 farms (*boerderij, hoeve, stolphoeve*), 4 churches (*kerk, pastorie, toren*).
  - The description names the object type in its first words.
- **BGS+:**
  - Glacial units are described with *till, diamicton, Wolston, Lowestoft*; fluvial ones with *terrace, gravel, river, Thames, alluvial*.
  - Some descriptions say *fluvial* outright. This is ordinary KG content (the target relation itself is removed), but keep it in mind when presenting the numbers.
  - Two hops help (0.878 → 0.920): the words of lithology components and source records add to the unit's own.
- **Walks can't use this.** Of the M4 embeddings, the closest thing to text is a whole description literal, a token that occurs once. The neighbourhood bag (0.740 / 0.877) shows how much exact structure alone gives; the walk embedding gets less (0.701 / 0.740).

## 2. The official dmg777k split is shifted

![dmg777k split shift](figures/dmg_split_shift.png)

| Train vs … (adversarial LR, 5-fold AUC) | words | neighbourhood | grid cells |
|---|---|---|---|
| valid | 0.919 | 0.976 | 0.927 |
| test | 0.939 | 0.955 | 0.825 |

- **What differs:**
  - Monument IDs come from different ranges (median 27k in train, 8.6k in valid, 469k in test).
  - Test monuments sit in other places.
  - Most of all, test texts are long: 36% of test monuments have 2–3 descriptions, against 8% in train. These are long register entries ("Inleiding … Omschrijving …", median ~2,500 characters).
- **Why it matters:** model choices tuned by CV inside train (e.g. stacking meta-weights) favour structure features. Those features drop sharply on the shifted valid/test. For example, the walk embedding scores 0.795 out-of-fold within train but 0.70 on valid. Text transfers best.
- **No leakage across the split:**
  - Of the monuments in a complex, 3% (valid) and 9% (test) share the complex with a train monument.
  - Identical descriptions shared with train are rarer still (0.5% of valid, 1.4% of test).

## 3. Self-training against the shift

![Self-training diagnostics](figures/dmg_selftraining.png)

- **Validation (dmg777k):**
  - Self-training raises the text model from 0.866 to 0.892.
  - Once pseudo-labelled valid/test nodes are in training, structure starts to help: words + 0.3 × neighbourhood bag reaches 0.901, while without self-training adding it hurts (0.850).
- **Test:** the gain is smaller, 0.841 → 0.852. The diagram shows where it comes from:
  - Short texts improve (0.926 → 0.947 accuracy).
  - The 761 test monuments with more than 3,000 characters of text stay at ~0.82, and castles/estates stays the weak class (F1 0.61). Long estate descriptions mention houses, farms and outbuildings, so the class is ambiguous from text.
- **BGS+:** self-training does not help (no split shift, 117 nodes).
- **Read with care:** the validation gain is partly selection optimism. Self-training (C, threshold, weight 0.3) was tuned on valid; on test the text-based methods lie within ±0.012 of each other (0.841–0.864, about the standard error for 2,001 nodes).

## 4. Geography (BGS+)

![Random vs spatial-block CV](figures/spatial_cv.png)

| BGS+ | random folds | spatial blocks | drop |
|---|---|---|---|
| Grid cells | 0.801 | 0.376 | 0.425 |
| kNN on coordinates (M4) | 0.789 | 0.536 | 0.25 |
| Geo-context text | 0.844 | 0.689 | 0.155 |
| Words (2 hops) | 0.926 | 0.848 | 0.078 |
| Stack: words + grid | 0.939 | 0.876 | 0.062 |
| **Stack: words + geo-context** | 0.937 | **0.886** | **0.052** |
| M4 `geo_best_hubs10` | 0.795 | 0.684 | 0.111 |

- **Coordinates as features only memorise the map.** Grid cells and kNN collapse on unseen regions: grid cells end below the majority class (0.38).
- **Geo-context transfers.** It describes the geology around a unit with words that mean the same everywhere ("till", "terrace"), so it keeps most of its value on unseen regions. It also adds to the unit's own words: +0.04 on unseen regions, the largest geographic gain we found.
- **The gain is stable across settings, not a tuned result.** Stacked with words, geo-context with k = 5, 10, 25 or 50 neighbours, with exponential distance decay (20 km) or a 30 km radius, scores 0.871–0.891 on unseen regions. Every variant beats words alone (0.848). See `results/spatial_cv.csv`.
- **This is the useful form of the project's idea "location informs the embedding":** pass on *what is nearby*, not *where it is*.
- **dmg777k:** geography adds nothing (geo-context 0.34, grid 0.28). Monument type is not spatially clustered beyond towns vs. countryside. Among monuments the stack with geo-context scores best on test (0.864), but within noise of the others.

## 5. Back to walks

**Word nodes** (`research/embed.py`, `text_tokens`): every string literal gets edges to its words (`literal -hasToken-> tok:<word>`). This is the Portisch et al. (2022) literal operator. Words in more than 2% of literals or in only one are dropped: ~25k word nodes and ~550k edges per dataset. Same walks (through literals, 100 × depth 8) and word2vec as M4; one seed.

| Walk embedding (seed 0) | BGS+ CV | BGS+ test | dmg777k valid | dmg777k test |
|---|---|---|---|---|
| RDF2Vec through literals | 0.740 | 0.709 | 0.701 | 0.684 |
| + word nodes | 0.771 | 0.792 | 0.739 | 0.752 |
| GeoRDF2Vec best (relation-aware, hubs10, no lang) + word nodes | 0.806 | 0.792 | **0.784** | **0.769** |
| *for reference: M4 `geo_best_hubs10`, 5 seeds* | *0.795 ± 0.049* | *0.758* | *0.705* | *0.691* |
| RDF2Vec + word nodes + "near" edges to the 5 nearest peers (geo-context in walks) | **0.825** | 0.919 | – | – |

Spatial-block CV of the BGS+ walk embeddings (random folds → unseen regions):

| Embedding | Random folds | Unseen regions |
|---|---|---|
| + word nodes | 0.785 | 0.705 |
| GeoRDF2Vec best + word nodes | 0.804 | 0.705 |
| + word nodes + near edges | 0.819 | 0.676 |
| *M4 `geo_best_hubs10`* | *0.795* | *0.684* |

- **Word nodes help walk embeddings on both datasets.** On dmg777k: RDF2Vec 0.701 → 0.739 valid, 0.684 → 0.752 test; GeoRDF2Vec best + word nodes 0.784 / 0.769, the best walk embedding (M4 best: 0.705 / 0.691). With 2,001 test nodes, +0.08 is well outside noise. On BGS+ both walk types gain about 0.03 CV (RDF2Vec 0.740 → 0.771; GeoRDF2Vec best 0.795 in M4 → 0.806), which is within one seed's noise (std 0.02–0.06).
- **"Near" edges give the best walk embedding on BGS+** (0.825 CV, +0.03 over M4's best), but they don't transfer:
  - On unseen regions they score 0.676, below the same walks without them (0.705).
  - Inside a walk embedding, the neighbours become a region fingerprint, much like grid cells. As a separate TF-IDF block (section 4), the same neighbours stay content and transfer.
  - So geo-context should be added *next to* the embedding, not *into* the walks.
- **Why the gain is small:** a monument has ~20 edges and one leads to its description, so only ~1.5% of walk steps land on a word node.
- **Stronger variants for later:** attach words to the entity directly, or up-weight literal edges.

**Expected-walk features** (`research/propagate.py`):
- With the walk's transition matrix P, row L of Pᵏ·X is *exactly* the bag of words a walk from L reads at step k. This removes sampling and word2vec, and it lets us test GeoRDF2Vec's weights cleanly. P is uniform or GeoRDF2Vec's min-max spatial weights on relation-aware flooding.
- **Result:** worse than the plain bag of words (BGS+ 0.82–0.86, dmg777k 0.80), and uniform ≈ geo (difference ≤ 0.007).
- **Two reasons:**
  - Most literals have degree 1, so step 2 mostly bounces back.
  - Walk probabilities divide a node's text by its degree, while the bag counts every literal once.

## Negative results

Validation macro F1 (dmg777k valid / BGS+ 5×3 CV); reference: words alone 0.866 / 0.920.

| Idea | dmg777k | BGS+ |
|---|---|---|
| Sentence encoder, paraphrase-multilingual-MiniLM-L12 | 0.780 | 0.759 |
| Sentence encoder, multilingual-e5-small | 0.846 | 0.872 |
| e5-small added to words (self-training / stack) | 0.897–0.903 / – | – / 0.928 |
| Char 3–5-grams | 0.858 | 0.907 |
| Word bigrams | 0.838 | 0.925 |
| Class-balanced LR / linear SVM / complement NB | 0.827 / 0.853 / 0.750 | – |
| Expected-walk words, uniform / GeoRDF2Vec weights | 0.804 / 0.803 | 0.820 / – |
| Concatenating words with neighbourhood / grid / walk embedding | 0.850 / 0.848 / 0.847 | – / 0.917 / 0.931 |
| First 6 words of the description, alone / added | 0.804 / 0.861 | – |
| Classify each description separately, mean / max probability | 0.825 / 0.826 | – |
| Long register descriptions cut to their *Inleiding* section (all / first 60 / 120 words) | 0.861 / 0.861 / 0.849 | – |

All of these are in `research/results/log.jsonl`.

## Caveats

- **Selection on validation.** On dmg777k all hyperparameters were chosen on valid, as in M4, so validation scores of the tuned methods are optimistic. Compare test scores.
- **BGS+ test has 29 nodes:** one node is 3.4 accuracy points. The CV and spatial blocks are the reliable BGS+ numbers.
- **One seed for walk embeddings.** Word2vec takes ~45 min per run on this laptop, so the new walk runs have one seed. The feature models are deterministic up to CV splits.
- **Text features are only as good as the literals.** These datasets have rich descriptions. On a KG without free text, the neighbourhood bag (0.74 / 0.88) is the strongest walk-free baseline we found, still above the walk embeddings.

## Suggestions for the project and the next session

1. **Reframe the contribution.** "GeoRDF2Vec's geographic biasing does not help; making literals readable does, and geography helps when passed on as neighbouring content." That is well supported on both datasets.
   - It keeps the geographic angle: geo-context is a direct, label-free use of location, and it is the only geographic feature that survives the spatial-block test.
   - It explains the M4 null results.
2. **Next 3 hours:**
   - **Seeds:** 2 more seeds for the word-node embeddings, so their gain is more than one run.
   - **Words on the entity:** walks with words attached directly to the entity (stronger text in walks).
   - **More seeds for the near-edge walks:** done once (section 5). It raises CV but loses on unseen regions; check whether that holds over seeds.
   - **Long dmg777k texts:** they are the remaining error (castles/estates vs. their outbuildings). Cutting them to the introduction did not help, so the fix probably needs labels at component level, or a model that reads which building the description is about.
3. **Compute.** Feature methods run in minutes here; walk embeddings are the bottleneck (~45 min each, ~3× slower than the M1 runs in M4). A desktop with 16+ fast cores would cut this to ~15 min, and a 5-seed walk study (2 datasets × 4 configurations × 5 seeds = 40 runs) would take ~10 h there instead of ~30 h here.

## Reproduce

```
uv run python -m research.embed dmg777k rdf2vec_tl rdf2vec_tl_text --seeds 0     # walk embeddings (~45 min each)
uv run python -m research.embed bgs rdf2vec_tl rdf2vec_tl_text --seeds 0
uv run python -m research.exp_screening          # all screening rows in results/log.jsonl
uv run python -m research.exp_ablation           # which literals carry the signal
uv run python -m research.final                  # results/final.csv: validation + test, chosen methods
uv run python -m research.diagnostics            # dmg777k test by text length and class
uv run python -m research.figures                # figures/
```

- Sentence encoders need a separate environment with `sentence-transformers` and CPU torch. Run `research/encode_text.py <model> <short>` with that Python after exporting the texts (see the code). The project environment does not depend on them.
- Spatial-block CV: `research/spatial_cv.py` (`run(dataset, name, X=... | blocks=...)`), results in `results/spatial_cv.csv`. dmg777k used 2 repeats, BGS+ 5.
