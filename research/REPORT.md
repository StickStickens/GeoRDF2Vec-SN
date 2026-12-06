# Advanced research: what works for classifying dmg777k and BGS+

Branch `advanced-research` (local only). Starting point: the team's M4 experiments (`experiments/README.md`).
Code in `research/`, numbers in `research/results/`, figures in `research/figures/`.

## In short

- **The class information sits in the words inside literals** (descriptions, names). RDF2Vec and GeoRDF2Vec can't read them: a walk treats a whole description as one token that occurs once.
- **Reading those words directly beats every walk embedding by 0.15–0.20 macro F1** on both datasets.
- **Of our own ideas, three helped:**
  - walks through literals in both directions (largest effect in M4);
  - relation-aware flooding (correct locations);
  - using location as the *content of the surroundings* rather than as coordinates.
- **Biasing walks by distance, the core of GeoRDF2Vec, never helped.**

## Results

Macro F1. dmg777k test: 2,001 monuments. BGS+: cross-validation over 117 units, the same CV with whole map regions held out ("unseen regions"), and the official test of 29 units (one unit ≈ 0.03).

| Method | dmg777k test | BGS+ CV | BGS+ unseen regions | BGS+ test |
|---|---|---|---|---|
| M4: GeoRDF2Vec as published | 0.564 | 0.592 | 0.556 | 0.561 |
| M4: best (`geo_best_hubs10`) | 0.691 | 0.795 | 0.684 | 0.758 |
| GeoRDF2Vec best + word nodes (walks, 1 seed) | 0.769 | 0.806 | 0.705 | 0.792 |
| Words of the literals (TF-IDF) | 0.841 | 0.924 | 0.848 | 0.919 |
| Words, with self-training | 0.852 | 0.917 | – | 0.919 |
| **Words + surroundings (stacking)** | **0.864** | **0.940** | **0.886** | **0.961** |

![Overview](figures/overview.png)

## The best methods

**1. Words + surroundings: best on average.** No walks and no word2vec.
1. **Words of the entity.** Join all text literals of the monument or rock unit (description, names, address; on BGS+ also texts 2 hops away) and compute TF-IDF. Each word gets a weight: high if it is frequent in this entity's text and rare elsewhere ("molen", "kerk", "till", "terrace").
2. **Location.** Entities with a geometry use it; the rest inherit one through relation-aware flooding.
3. **Surroundings.** Average the word vectors of the 10 nearest entities of the same kind (labelled or not), e.g. "the units around this one talk about till". No labels are used here, so nothing leaks, and it works where no labelled neighbours exist.
4. **Two classifiers and a combiner.** Logistic regression on the words and another on the surroundings each give class probabilities. A third, small logistic regression learns how much to trust each (stacking, trained on out-of-fold predictions) and gives the final class.

**2. Words with self-training: best on dmg777k validation** (0.901 valid, 0.852 test).
- The text model labels the unlabelled valid/test monuments it is ≥ 90% sure of (their true labels are never read), then retrains on them.
- This helps with the dmg777k split shift, but on test the gain is small (+0.011). On BGS+ it does nothing.

**3. GeoRDF2Vec + word nodes: best if we keep walk embeddings.**
- Every text literal gets edges to its words, so a walk can go monument → description → "molen" → another description → another monument.
- With our best M4 setup this lifts dmg777k test from 0.691 to 0.769.

## Which of our ideas worked

Change in macro F1 (dmg777k valid / BGS+ CV) against the configuration without the idea; M4 unless marked.

| Idea | dmg777k | BGS+ | Verdict |
|---|---|---|---|
| Walks through literals in both directions (E1) | +0.05 | +0.21 | **Works.** Forward walks stop after ~1 step. |
| Relation-aware flooding (E2) | +0.016 | −0.001 | **Works for locations, not directly for classification.** BGS+ location error 238 → 32 km. It is what makes the surroundings feature possible. |
| Location as surroundings (new here, from our "location-aware" goal) | −0.035 valid, +0.023 test (noise) | +0.016 CV, **+0.04 unseen regions** | **Works where location matters** (BGS+). On dmg777k the monument type doesn't depend on place. |
| Remove the 10 largest hubs (E3) | +0.014 | −0.018 | Neutral alone; part of the best walk setup. |
| Strip language tags (E5) | +0.002 | +0.004 | No effect. |
| Biasing walks by distance (GeoRDF2Vec itself) | −0.005 | +0.012 | **No effect.** Also ≤ 0.007 in an exact (sampling-free) version tested here. |
| More/fewer walks for located nodes (E6) | ±0.01 | −0.02 to −0.03 | No effect. |
| Adaptive walk length (E7, distance-based stops) | −0.15 to −0.20 | −0.08 to −0.10 | **Hurts.** It cuts long jumps that connect same-class monuments. |
| Down-weighting high-degree nodes (E4) | −0.13 to −0.19 | −0.11 to −0.13 | **Hurts.** Hubs (photographers, collections) carry class information. |
| Spatial-block evaluation (Igor's plan) | – | – | **Essential.** It shows that coordinates only memorise the map (see below). |

**Why location works only as surroundings:**
- **Coordinates memorise the map.** Coordinates used directly (grid cells) give 0.80 on BGS+ with random folds but 0.38 on unseen regions, worse than always guessing the majority class.
- **Surroundings are words.** "Till" or "terrace" around a unit mean the same in every region, so they transfer: 0.69 alone, 0.886 together with the unit's own words.
- **Robust to settings.** Any number of neighbours between 5 and 50, with or without distance weighting, gives 0.87–0.89 on unseen regions.

![Random vs spatial-block CV](figures/spatial_cv.png)

## Beyond our ideas

**Worked:**

| Idea | dmg777k | BGS+ | Comment |
|---|---|---|---|
| Words of the literals (TF-IDF + logistic regression) | 0.866 valid / 0.841 test | 0.924 | The main gain. |
| Stacking words with surroundings | 0.864 test | 0.940 | Best on average. |
| Word nodes in the walks (Portisch et al. 2022, from our M1 literature list) | test 0.684 → 0.752 (RDF2Vec), → 0.769 (GeoRDF2Vec best) | 0.740 → 0.771 (RDF2Vec), 0.806 (GeoRDF2Vec best) | Best fix inside RDF2Vec, still far below reading the words. |
| Explicit 2-hop neighbourhood (bag of `predicate=object` paths) | 0.740 valid / 0.697 test | 0.882 | Beats walk embeddings without any walks or word2vec. |
| Self-training | +0.035 valid / +0.011 test | ±0 | Helps only against the dmg777k shift. |

**Did not work:**

| Idea | dmg777k | BGS+ | Why |
|---|---|---|---|
| Pretrained sentence encoders (MiniLM, e5-small) instead of TF-IDF | 0.78 / 0.85 | 0.77 / 0.88 | Exact domain words matter more than general meaning. |
| Exact "expected walk" word features (what a walk reads at step k) | 0.80 | 0.82–0.86 | Walks bounce back from literals and dilute the text. |
| "Near" edges to the 5 nearest units inside the walks | – | 0.825 CV, but **0.676 unseen regions** | In walks, neighbours become a region fingerprint, like coordinates. |
| Coordinates or grid cells as features | 0.28 | 0.80 → 0.38 unseen | Memorise the map. |
| Gluing all feature types into one vector | 0.85 | 0.92 | The text dominates; stacking does better. |
| Char n-grams, bigrams, class weights, first words, per-description models | 0.80–0.86 | 0.91–0.93 | No gain over plain words. |

![Which literals carry the signal](figures/text_ablation.png)

**What carries the signal:**
- On dmg777k almost all of it is in the monument description: 0.85 from the description alone, 0.42 from everything else.
- On BGS+ the lithology description and the texts of related records add up (0.92 with 2 hops).

## The dmg777k split shift

![dmg777k split shift](figures/dmg_split_shift.png)

- **The official dmg777k train, validation and test sets are not random samples of the same monuments.** Test monuments often have long, multi-part register descriptions that are rare in train (36% of test vs 8% of train), and they come from different ID ranges and partly different places.
- **Effect:** validation and test are harder than cross-validation inside train. This is the "official validation seems harder" effect from M4.
- **Effect on structure:** features learned from the graph (photographers, collections, walk embeddings) transfer worse than words.
- **Remaining error:** long descriptions of estates also describe houses, farms and outbuildings, so "castle/estate" is the hardest class (F1 0.61 on test).

## Caveats

- **Tuned on validation.** dmg777k hyperparameters were chosen on validation (as in M4), so compare test scores. On test the word-based methods are within ±0.015 of each other.
- **Small BGS+ test.** It has 29 units; trust the CV columns more.
- **One seed for new walk runs.** Word2vec takes ~45 min per run on this laptop.

## Next steps

1. **Seeds:** 4 more seeds for the word-node walk runs (~6 h here, ~2 h on a fast desktop).
2. **Framing for M5:** "distance-biased walks don't help; readable literals do, and location helps as the content of the surroundings".
3. **Hybrid for the report:** if the report should stay within RDF2Vec, use GeoRDF2Vec + word nodes, stacked with the words and surroundings blocks (0.864 test / 0.936 CV with the plain walk embedding).

## Reproduce

```
uv run python -m research.embed dmg777k rdf2vec_tl rdf2vec_tl_text geo_best_text --seeds 0   # walks (~45 min each)
uv run python -m research.embed bgs rdf2vec_tl rdf2vec_tl_text geo_best_text rdf2vec_tl_text_near --seeds 0
uv run python -m research.exp_screening     # screening of all ideas -> results/log.jsonl
uv run python -m research.exp_ablation      # which literals carry the signal
uv run python -m research.final             # results/final.csv: validation + test
uv run python -m research.figures           # figures/
```

Sentence encoders need a separate environment with `sentence-transformers` (`research/encode_text.py`).
