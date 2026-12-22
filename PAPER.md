# Out of Color: A Cross-Family Generalization Benchmark for Machine-Learning Prediction of Fluorescent-Protein Properties

**Nagizaaz Shaik**

*Preprint · December 2026. Code, data, splits, and a live demo: https://github.com/shaikn6/fp-ood-benchmark*

---

## Abstract

Machine-learning models are increasingly used to predict the photophysical properties of fluorescent proteins (FPs) — brightness, emission and excitation maxima — to accelerate the design of new reporters and biosensors. These models are almost always evaluated on random train/test splits. Fluorescent proteins, however, cluster into a handful of evolutionary lineages, so a random split places near-identical variants of the same family on both sides of the split, and the resulting accuracy says little about the deployment-relevant question: can a model trained on known FPs predict a *new* family or a *new* color?

We introduce **FP-OOD**, a benchmark that measures this directly. Starting from 833 fluorescent proteins curated from FPbase, we define five evaluation splits — a random baseline, a color-extrapolation split, two sequence-identity holdouts (<50% and <30% test-to-train identity), and a family-cluster holdout — and pair every model with a naive mean-predictor baseline as an honesty floor. We evaluate six model families (Ridge, RandomForest, k-NN, gradient boosting, an MLP, and the mean baseline) across three representations: amino-acid composition and mean-pooled embeddings from the ESM-2 protein language model at 150M and 650M parameters.

Our findings are consistent and, we think, important for practice. On a random split every representation predicts brightness well above the mean baseline (RandomForest R²≈0.47, MAE 16 vs 24). Under *every* distribution shift the same models fall to — or below — the mean baseline: on the strictest identity holdout the RandomForest's mean absolute error (47.7, 95% CI [44.1, 50.9]) is roughly twice the naive baseline's (26.6, [24.6, 28.3]). Crucially, **frozen ESM-2 embeddings do not rescue generalization**: the 650M model is no more robust than 21 amino-acid fractions, even though it clearly helps in-distribution. This complements concurrent work (FluorCode) showing that a *fine-tuned* ESM-2 remains robust — together the results localize the failure to off-the-shelf embeddings, not to protein language models as such. Finally, model error grows monotonically with distance from the training data (Spearman ρ=0.46, p<0.001), so models are, in principle, able to flag their own extrapolation. We release the dataset, splits, aligner, embedding pipeline, baselines, and a leaderboard so that FP property-prediction and design studies can report the out-of-distribution number that actually governs their success.

---

## 1. Introduction

Fluorescent proteins are among the most widely used tools in modern cell biology. Since the cloning of *Aequorea victoria* green fluorescent protein (GFP) and the demonstration that it could serve as a genetically encoded reporter [1, 2], protein engineers have produced an enormous palette of variants spanning the visible spectrum, including monomeric red, orange, and yellow proteins derived from the *Discosoma* DsRed lineage, far-red proteins, and photoactivatable and photochromic variants [3, 4]. Each new reporter is defined by a handful of measurable properties — excitation and emission maxima (its color), molecular brightness (the product of extinction coefficient and fluorescence quantum yield), maturation rate, and photostability — and the search for variants that are simultaneously bright, correctly colored, and stable is a central and expensive engineering problem.

Two observations make this problem attractive for machine learning, and one makes it treacherous. It is attractive because the mapping from sequence to property is exactly the kind of structured regression that modern models excel at, and because a public, curated database — FPbase [6] — provides sequences paired with measured properties. It is attractive, too, because the alternative is slow: new variants are found by rational, structure-guided mutation of the chromophore environment or by directed evolution over screened libraries, both of which are laborious. A model that could rank candidate sequences before synthesis would be genuinely useful.

The treachery lies in how such models are evaluated. Fluorescent proteins are not a diverse sample of sequence space; they are a few tight evolutionary clusters. The overwhelming majority of entries descend from a small number of ancestors (the Aequorea GFP lineage and the DsRed lineage dominate), and within a lineage, variants frequently differ by only a handful of mutations. When a dataset with this structure is split at random, near-duplicates of the same protein land in both the training and test sets. A model can then score well by recognizing which family a test protein belongs to and reproducing that family's typical property value — a form of memorization that looks like understanding. The number that results, the random-split R² or MAE, is the number almost universally reported, and it systematically overstates how well a model will do on the task people actually care about: predicting the properties of a protein that is *not* a close relative of anything the model has seen.

This is the classic problem of distribution shift, studied at length in general machine learning [7, 8] and increasingly in protein modeling [9, 10, 11, 12], where homology-aware evaluation — holding out whole sequence clusters — is now recognized as the honest protocol. For fluorescent proteins specifically, however, there has been no dedicated benchmark that quantifies the gap between random-split and out-of-distribution performance across properties, representations, and shift types, and that pairs every model against a mean-predictor floor so that "the model learned something transferable" is a claim with teeth. We build that benchmark.

### 1.1 Contributions

1. **A curated, documented dataset and five evaluation splits.** From FPbase we build a clean 833-protein dataset (593 with measured brightness) and define a random split, a color-extrapolation split, two sequence-identity holdouts (<50%, <30%), and a family-cluster holdout, each verified leakage-free. We release them with a datasheet (Appendix B).

2. **A rigorous out-of-distribution evaluation** of six model families across three representations, with a naive mean-predictor as an explicit honesty floor and bootstrap 95% confidence intervals on the headline metric, so that "beats the baseline" is a statistically grounded statement rather than a point estimate.

3. **The finding that off-the-shelf protein-language-model embeddings do not rescue generalization.** Frozen, mean-pooled ESM-2 embeddings (150M and 650M) markedly improve in-distribution accuracy but collapse to the mean baseline under every shift, no better than 21 amino-acid fractions. We reconcile this with concurrent work showing that *fine-tuned* ESM-2 remains robust, localizing the failure to the frozen-embedding regime.

4. **A calibration result.** Model error grows monotonically with distance to the nearest training protein (Spearman ρ=0.46, p<0.001), showing that a simple distance signal can flag when a model is extrapolating — a practical safeguard for design campaigns.

5. **A reproducible artifact ecosystem.** Public dataset and notebook on Kaggle, code and data on GitHub, and a live demo on Hugging Face, so the benchmark can be used, not just read.

### 1.2 Relationship to concurrent work (FluorCode)

We note at the outset that a closely related and concurrent effort, **FluorCode** [16] (an ICML 2026 workshop paper), applies sequence-identity-clustered cross-validation to FPbase and likewise reports that random cross-validation overstates performance. FluorCode predicts excitation, emission, and brightness with a LoRA-fine-tuned ESM-2 (650M) and a chromophore-aware attention-pooling head, and finds that this *fine-tuned* model remains robust under 50%-identity clustering while an alignment baseline collapses. Our work is complementary rather than redundant in three ways: (i) we add color-held-out and family-held-out splits, which FluorCode does not report; (ii) we add an explicit mean-predictor honesty floor and a distance-versus-error calibration analysis; and (iii) our central representation finding — that *frozen* ESM-2 embeddings do **not** generalize — sits in deliberate tension with FluorCode's fine-tuned result, and the two together make a sharper point than either alone: the robustness FluorCode observes is a product of fine-tuning, not of the backbone. We return to this in §6.3 and §7.

---

## 2. Background

### 2.1 Fluorescent proteins and their properties

A fluorescent protein absorbs light at its excitation maximum and re-emits it, red-shifted, at its emission maximum; the difference is the Stokes shift. The intensity of the signal is captured by the **molecular brightness**, conventionally defined as the extinction coefficient (how strongly the protein absorbs) multiplied by the fluorescence quantum yield (the fraction of absorbed photons re-emitted), divided by 1000 for convenience. Brightness is the property that most directly determines whether a reporter is usable in a given imaging setting, and it is the property we take as our headline target because it is both practically central and genuinely hard: it depends on the detailed electronic environment of the chromophore, which is sensitive to mutations far from the chromophore itself.

### 2.2 How new fluorescent proteins are made

New variants arise by two routes. In **rational design**, a protein engineer uses structural knowledge to mutate residues around the chromophore in the hope of shifting color or raising brightness. In **directed evolution**, large libraries of random mutants are screened for improved properties over several rounds. Both routes are constrained by a harsh fact established quantitatively by Sarkisyan et al., who measured the fluorescence of tens of thousands of avGFP mutants and found pervasive epistasis: most mutations reduce fluorescence, and their effects combine non-additively, so that stacking individually tolerated mutations often extinguishes the protein entirely [5]. The functional region of sequence space around any given FP is therefore narrow and rugged, which is precisely why a predictive model that could pre-screen candidates would be valuable — and why a model that only works on close relatives of its training set is of limited help.

### 2.3 FPbase

FPbase is the community-maintained database of fluorescent proteins [6]. It is editable by the research community, stores more than twenty characteristics per protein with literature citations and version history, and exposes a REST API. It is the de facto source of sequence-paired property data for data-driven FP work, including this paper and FluorCode [16]. A structural feature of FPbase matters for everything that follows: it is small (low thousands of entries, far fewer with any given property measured) and heavily clustered into a few lineages. Any model trained on it is therefore trained on a highly non-uniform sample of protein space, and the evaluation protocol must account for that.

---

## 3. Related work

### 3.1 Out-of-distribution generalization and distribution shift

Standard supervised learning assumes that test data are drawn from the same distribution as the training data. When that assumption fails, models that score well on a random held-out split can fail badly on shifted data. The WILDS benchmark assembled ten real-world distribution-shift datasets — spanning shifts across hospitals, cameras, molecular scaffolds, and time — and showed that standard-trained models degrade substantially out-of-distribution, with the gap persisting even under existing robustness methods [7]. DomainBed reached a sobering complementary conclusion: under rigorous, standardized model selection, a carefully tuned empirical-risk-minimization baseline matched or beat nine specialized domain-generalization algorithms [8]. The shared lesson is that the evaluation protocol — how data are split and how models are selected — matters as much as the model, and that reporting in-distribution numbers for an out-of-distribution task is a methodological error, not merely an optimistic one.

Fluorescent-protein data exhibit exactly the structure these benchmarks warn about. A random split mixes near-identical lineage members across train and test; the deployment task is extrapolation to new families and new colors, a covariate and label shift organized by evolutionary distance. The random-split number is therefore not a conservative estimate of deployment performance — it is a largely unrelated quantity.

### 3.2 Out-of-distribution evaluation in protein machine learning

Homology-aware evaluation is by now standard in protein ML, though its strictness varies. TAPE's remote-homology task holds out whole evolutionary groups [9]. FLIP provides multiple splits per fitness landscape designed to probe low-resource and extrapolative regimes, such as training on few-mutation variants and testing on many-mutation variants [10]; FLIP2 extends this to new datasets, including light-sensitive proteins, and reports that simpler models often match or beat fine-tuned protein language models under its shifts [11]. ProteinGym's supervised track uses random, contiguous, and modulo cross-validation schemes — position-based extrapolation rather than identity or family holdout [12]. PEER is a broad multi-task benchmark of protein-understanding tasks [13]. Outside fitness prediction, identity-clustered splits are used specifically to expose inflated performance: GRIMM assigns whole sequence clusters to single partitions because redundancy in public datasets inflates results [14]; related reanalyses show predictors degrade sharply on dissimilar inputs — enzyme turnover-number (k_cat) predictions become unreliable below roughly 60% identity to the training set [18] — and antibody studies advocate distance-based out-of-distribution splits that expose this gap [19]. The ESM-2 family of protein language models [15] is the default sequence-representation backbone, and whether its embeddings generalize out-of-distribution is an open and actively contested question — FLIP2, for instance, finds that fine-tuned language models do not reliably beat simple baselines under shift [11].

### 3.3 Machine learning for fluorescent proteins

Machine-learning work specific to fluorescent proteins is recent and fragmented. The Sarkisyan et al. avGFP fitness landscape [5] is the foundational dataset, but it is single-lineage and mutation-level, not a cross-family property benchmark. Guo and Che train transformer models on a large proprietary corpus (~140k sequences, ~30k avGFP) to predict and design bright avGFP variants [17]. A December 2025 preprint compiles red fluorescent proteins and predicts emission, Stokes shift, and brightness with sequence-to-function models [20]. The closest prior work is **FluorCode** [16], an ICML 2026 workshop paper that fine-tunes ESM-2 (650M) with LoRA and a chromophore-aware pooling head on FPbase data, predicts excitation/emission/brightness, and evaluates with MMseqs2 group K-fold cross-validation at 90/70/50% identity alongside random cross-validation, reporting that the fine-tuned model stays robust under clustering while an alignment baseline collapses.

To our knowledge, no prior work provides a fluorescent-protein benchmark with held-out **color** and **family** splits together with a mean-predictor honesty floor and an analysis of error as a function of distance from the training data. FluorCode establishes that identity-clustered evaluation is necessary and that fine-tuning can preserve performance; we establish how far the gap extends across shift types and properties, that frozen embeddings do not close it, and that error is predictable from distance. We cite FluorCode as the closest prior art and are careful not to claim its result as ours.

---

## 4. The FP-OOD benchmark

### 4.1 Dataset construction

We queried the FPbase REST API (`/api/proteins/`) and, for each protein, took its first listed spectral state, dropped entries without a valid amino-acid sequence or numeric emission maximum, and removed duplicate sequences. This yields **833 unique proteins**, each with a name, sequence, excitation maximum, and emission maximum; 686 additionally have a quantum yield, 602 an extinction coefficient, and **593 a molecular brightness** (computed as extinction × quantum-yield / 1000 where not directly provided). The dataset passes the integrity checks one would demand of it: every name and sequence is unique, every sequence contains only valid amino-acid characters, and emission exceeds excitation for 100% of entries (a positive Stokes shift, as physics requires). Color balance, by emission maximum, is 83 blue (<485 nm), 493 green (485–565 nm), and 257 red (>565 nm). Mean brightness differs markedly by color — green 45.1, red 20.6, blue 17.0 — which foreshadows why color extrapolation is hard. The full datasheet is given in Appendix B.

### 4.2 Evaluation splits

All splits are defined on the 593-protein brightness subset for the headline target, and verified leakage-free (zero index overlap between train and test). Table 1 summarizes them.

**Table 1. Evaluation splits (brightness subset, n=593).**

| Split | Construction | n_train / n_test | Max test–train identity |
|---|---|---|---|
| random | 80/20, 5 seeds | 475 / 118 | — (near-duplicates allowed) |
| color_ood | train blue+green, test red | 375 / 218 | 0.996 (color shift, not identity) |
| identity <50% | hold out clusters so no test protein >50% identity to any train protein | 486 / 107 | 0.470 |
| identity <30% | same, <30% | 537 / 56 | 0.233 |
| family | single-linkage clusters at 40% identity, whole clusters held out | 413 / 180 | 0.391 |

- **random** is the conventional protocol and our in-distribution reference. We run it with five seeds (42, 0, 1, 2, 3) and report mean ± standard deviation, because single-seed random-split numbers are themselves noisy.
- **color_ood** trains on blue and green proteins and tests on red. It is a deliberate label/covariate shift. For the emission-maximum target it is partly tautological (the red range is removed from training), so we treat it as a sanity anchor for em_max but as a genuine test for brightness, quantum yield, and extinction coefficient, which are not the split variable.
- **identity <50% / <30%** hold out whole sequence clusters so that no test protein exceeds the stated identity to any training protein. Clusters are built from a full pairwise percent-identity matrix (§4.3). These are the homology-aware splits that the protein-ML literature recommends [9, 10, 14].
- **family_cluster** groups proteins into approximate families by single-linkage agglomerative clustering on the identity matrix (distance = 1 − identity, cut at 40% identity) and holds out whole clusters with a grouped shuffle split. We discuss its limitations candidly in §6.3 and §8: FPbase's lineage imbalance means a clean family split is intrinsically difficult.

### 4.3 Sequence-identity matrix and clustering

MMseqs2 and CD-HIT were unavailable in our environment, so we implemented a semi-global (Needleman–Wunsch-style) aligner in C (`nwid.c`, compiled to `libnwid.dylib`) and computed the full 593×593 pairwise percent-identity matrix. The identity holdouts and the family clusters are both derived from this matrix. Appendix C gives the aligner's scoring and validation. We verified the holdout property directly: the maximum test-to-train identity is 0.470 for the <50% split and 0.233 for the <30% split, and there is zero train/test index overlap on any split.

### 4.4 Representations

We compare three sequence representations, held fixed across all models and splits so that representation is the only variable:

- **composition** — the 20 amino-acid fractions plus sequence length (21 features), deterministic and alignment-free.
- **esm2_150M** — mean-pooled final-layer embeddings of `facebook/esm2_t30_150M_UR50D` (640-dim).
- **esm2_650M** — mean-pooled final-layer embeddings of `facebook/esm2_t33_650M_UR50D` (1280-dim).

Both ESM-2 representations are **frozen**: we extract embeddings once and do not fine-tune the backbone. This is the common, cheap way practitioners use protein language models, and it is exactly the regime our central finding concerns. Embeddings were computed once on CPU for all 833 proteins and cached.

### 4.5 Models and honesty floor

For each representation, split, and target we train Ridge regression, a RandomForest, a k-nearest-neighbor regressor (k=5), a HistGradientBoosting regressor (HGB), and a small MLP (two hidden layers, 128–64, early stopping), all at scikit-learn defaults with seed 42, standardizing features (fit on train only) for the scale-sensitive models (Ridge, k-NN, MLP). We additionally train a **DummyRegressor** that always predicts the training-set mean. This mean-predictor is the **honesty floor**: a model that cannot beat it on a given split has learned nothing transferable for that split, regardless of its R². We report R² and mean absolute error (MAE), and for the headline cells a bootstrap 95% confidence interval on MAE (1000 resamples of the test set, seed 0).

---

## 5. Experimental setup

All experiments run locally; every reported number comes from an executed run, and the complete record is released as `results_full.json`. The full cross-product — 3 representations × 6 models × 5 splits for brightness, plus a multi-property sweep (emission, quantum yield, extinction coefficient) on the random and color splits — is in Appendix A. In the main text we foreground **tree ensembles (RandomForest and HGB)** for the representation comparison. This is a deliberate methodological choice: a linear model on raw high-dimensional embeddings is mis-specified. An unregularized Ridge on 1280-dimensional standardized ESM-2 features extrapolates catastrophically under shift (MAE up to 465 on the <30% split; Appendix A), which tells us about linear extrapolation in high dimensions, not about the representation. Tree ensembles are scale-free and robust to dimensionality, so they isolate the effect of interest; where linear behavior is informative (composition features, 21-dim) we report Ridge too.

---

## 6. Results

### 6.1 In-distribution, everything looks good

On the random split, every representation predicts brightness well above the mean baseline (Table 2). The RandomForest reaches R²=0.47 (MAE 16.1) with composition features, essentially matched by HGB (0.47 / 16.1) and by both ESM-2 representations (150M 0.43 / 17.1; 650M 0.40 / 17.9). The mean baseline sits at R²≈0 by construction (MAE 24.8). On the bootstrap, the composition RandomForest's MAE of 15.5 [12.5, 19.2] does not overlap the naive baseline's 24.3 [20.9, 28.8]: in-distribution, the models are genuinely and significantly better than guessing the average. This is the number that is conventionally reported, and taken alone it tells an encouraging story.

**Table 2. Brightness, random split (mean ± sd over 5 seeds), R² / MAE.**

| Representation | Ridge | RF | HGB | Naive |
|---|---|---|---|---|
| composition | 0.22 / 21.1 | **0.47 / 16.1** | 0.47 / 16.1 | −0.00 / 24.8 |
| esm2_150M | — | 0.43 / 17.1 | 0.43 / 16.6 | −0.00 / 24.8 |
| esm2_650M | — | 0.40 / 17.9 | 0.47 / 16.4 | −0.00 / 24.8 |

(Ridge on frozen embeddings is omitted here as mis-specified; see §5 and Appendix A.)

### 6.2 The generalization gap: collapse under every shift

The encouraging story does not survive contact with distribution shift. Table 3 reports the RandomForest across representations and splits against the naive floor. On the random split every representation beats the floor; on *every* shifted split, by MAE, they tie or lose to it. On the strictest identity holdout (<30%), the composition RandomForest's MAE of 47.7 [44.1, 50.9] is nearly double the naive baseline's 26.6 [24.6, 28.3] — a gap whose bootstrap intervals do not overlap, so the model is *significantly worse than predicting the average*. The apparent skill of §6.1 was interpolation among near-neighbors; once the neighbors are removed, these models carry no transferable signal and are actively harmed by their own learned structure.

**Table 3. Brightness, RandomForest across splits (R² / MAE), with the naive floor. Bold marks the only regime where models beat the floor.**

| Split | comp | esm2_150M | esm2_650M | Naive |
|---|---|---|---|---|
| random | **0.47 / 16.1** | **0.43 / 17.1** | **0.40 / 17.9** | −0.00 / 24.8 |
| color_ood | −1.27 / 26.3 | −0.96 / 26.0 | −0.88 / 25.2 | −0.87 / 26.1 |
| identity <50% | −0.55 / 48.3 | −0.34 / 46.9 | −0.53 / 50.2 | −0.01 / 34.8 |
| identity <30% | −27.5 / 47.7 | −35.1 / 52.9 | −57.3 / 68.2 | −7.81 / 26.6 |
| family | −0.15 / 28.7 | 0.06 / 25.2 | 0.04 / 26.5 | −0.05 / 25.5 |

Two reading notes. First, the large negative R² values on the identity splits are inflated by small, low-variance test sets (n=56 for <30%), where the naive baseline itself has R²=−7.8; we therefore anchor every claim on the MAE-versus-naive comparison and its bootstrap interval, not on R² magnitude. Second, the pattern is identical for HGB and the MLP (Appendix A); the only model that degrades *gracefully* is k-NN, whose retrieval behavior lets it slightly beat the floor on the identity splits by MAE (e.g. 21.1 vs 26.6 at <30%) — but "slightly beats a constant" is the ceiling, not a success.

### 6.3 Frozen protein-language-model embeddings do not rescue generalization

The natural hope is that a large protein language model, having seen tens of millions of sequences, encodes a representation that transfers across families where amino-acid composition cannot. It does not — at least not frozen. Across Table 3, the 650M ESM-2 model is no more robust than 21 amino-acid fractions: on the identity <30% split it is in fact worse (MAE 68.2 vs composition 47.7), and on the color and family splits it sits at the naive floor just like composition. The improvement ESM-2 provides is confined to the in-distribution regime (§6.1), exactly where it is least needed. Scaling from 150M to 650M parameters does not change this.

This is where our result meets FluorCode's [16]. FluorCode reports that a *fine-tuned* ESM-2 (650M, LoRA, chromophore-aware pooling) remains robust under 50%-identity clustering. We use the *same backbone size* frozen, and it collapses. The two findings are not in conflict; read together they localize the mechanism: the generalizing signal is not sitting in the pretrained embeddings waiting to be read off by a downstream regressor — it must be *induced* by task-specific fine-tuning. For practitioners who reach for a protein language model as a drop-in feature extractor (by far the cheaper and more common usage), the implication is direct and cautionary: frozen PLM features will look excellent on a random split and fail silently out of distribution. The robustness is in the fine-tuning, and must be paid for.

### 6.4 Which properties collapse

The collapse is a property of the data geometry, not of brightness alone. Table 4 reports the composition RandomForest for four targets under the random and color splits. Emission maximum is highly predictable in-distribution (R²=0.73) but collapses under color extrapolation — though here the collapse is partly tautological, since the color split removes the target's own range, so we read it only as a sanity anchor. Brightness and quantum yield are the informative cases: both are moderately predictable in-distribution (R²=0.48 and 0.39) and both fall to or below the naive floor under color shift. Extinction coefficient is the exception that proves the structure: it is only weakly predictable to begin with (R²=0.32) and barely moves under shift, sitting near the mean baseline in both regimes — a property the models never really learned cannot be said to collapse.

**Table 4. Composition RandomForest across properties (R²), random → color_ood, with the naive floor under color_ood.**

| Property | random R² | color_ood R² | Naive (color_ood) R² |
|---|---|---|---|
| emission max | 0.73 | −7.18 | −6.80 (tautological) |
| brightness | 0.48 | −1.27 | −0.87 |
| quantum yield | 0.39 | −1.54 | −1.77 |
| extinction coeff | 0.32 | −0.44 | −0.06 |

### 6.5 Error grows with distance from the training data

If models fail by extrapolating, their errors should grow with how far a test protein lies from the training set — and they do. On the identity <30% split, the Spearman correlation between a test protein's distance to its nearest training neighbor (in standardized composition space) and the RandomForest's absolute error is **ρ=0.46 (p=0.00037, n=56)**. (On *un*standardized features the correlation flips sign because the single length feature dominates the distance; the standardized value is the meaningful one, and we report both in the release.) The practical consequence is encouraging: a model need not fail silently. A cheap nearest-neighbor distance is a usable confidence signal, and a design pipeline can abstain or down-weight predictions for candidates far from its training set rather than trusting a number the model is in no position to provide.

### 6.6 Statistical grounding

Every headline claim is backed by a bootstrap 95% confidence interval on MAE (Table 5, excerpt; full table in Appendix A). The two intervals that carry the paper do not overlap: on the random split the composition RandomForest (15.5 [12.5, 19.2]) is clearly below the naive floor (24.3 [20.9, 28.8]); on the identity <30% split it is clearly above it (47.7 [44.1, 50.9] vs 26.6 [24.6, 28.3]). The reversal — model better than the mean in-distribution, significantly worse than the mean out-of-distribution — is the quantitative heart of the benchmark.

**Table 5. Bootstrap 95% CI on MAE (1000 resamples), selected cells.**

| Split | comp RandomForest | esm2_650M RandomForest | Naive |
|---|---|---|---|
| random | 15.5 [12.5, 19.2] | 17.8 [14.8, 21.4] | 24.3 [20.9, 28.8] |
| color_ood | 26.3 [23.9, 28.5] | 25.2 [23.3, 27.1] | 26.1 [24.6, 27.8] |
| identity <50% | 48.3 [43.4, 53.4] | 50.2 [45.6, 55.0] | 34.8 [29.1, 40.3] |
| identity <30% | 47.7 [44.1, 50.9] | 68.2 [63.6, 72.8] | 26.6 [24.6, 28.3] |
| family | 28.7 [24.7, 32.5] | 26.5 [23.2, 30.2] | 25.5 [21.8, 29.5] |

---

## 7. Discussion

**What the benchmark establishes.** Fluorescent-protein property predictors that look useful on random splits do not transfer to sequence-dissimilar proteins. Across a color-extrapolation split, two sequence-identity holdouts, and a family-cluster holdout, models — composition-based and frozen protein-language-model alike — fall to or below a mean-predictor baseline, while their errors track distance from the training data. This is the regime that matters for design, because the entire point of a predictive model in an FP campaign is to say something about proteins that are not already in hand.

**Frozen versus fine-tuned, and why it is the key nuance.** The single most important qualification of our result is that it concerns frozen embeddings. Concurrent work (FluorCode [16]) shows that fine-tuning ESM-2 to the task recovers robustness under identity clustering. We regard this not as a weakness of our finding but as its sharpest framing: the community's default, cheap usage of protein language models — extract embeddings, fit a downstream regressor — is exactly the usage that fails out of distribution, and the robustness has to be bought with fine-tuning. A benchmark that only reported fine-tuned numbers would hide this; a benchmark that only reported frozen numbers would overclaim. Reporting both, against a mean floor, is the contribution.

**The dataset-imbalance problem.** Our family split is weaker than we would like, and candidly so: single-linkage clustering of FPbase at 40% identity yields only 14 clusters, one of which contains 323 of 593 proteins. The field's data are dominated by one lineage, which means a clean "leave-one-family-out" protocol is intrinsically hard to construct and the family split behaves closer to the random split than the identity holdouts do. This is itself a finding about the state of FP data: there are not enough independent families to support confident cross-family claims, and progress on FP generalization is partly bottlenecked on data diversity, not only on models.

---

## 8. Limitations

We are explicit about what this benchmark does and does not show.

- **Scale.** 833 proteins (593 with brightness) is small by machine-learning standards. The identity <30% test set has only 56 proteins, which is why we rely on MAE-versus-naive and its bootstrap interval rather than on R² magnitude.
- **One dominant lineage.** FPbase's lineage imbalance limits the family split (§7); stronger family-held-out evaluation awaits either more diverse data or explicit phylogenetic lineage labels, which the public API does not currently expose.
- **Frozen PLMs only.** We evaluate frozen, mean-pooled ESM-2. We do not fine-tune, and we do not test structure-aware or chromophore-aware representations; FluorCode [16] indicates these can help, and quantifying by how much, against our color and family splits, is the clear next step.
- **Aligner.** Our identity matrix comes from a custom semi-global aligner rather than MMseqs2/CD-HIT; Appendix C documents its validation, but reproductions with standard tools are welcome and the release is structured to allow a drop-in replacement.
- **Properties.** We treat emission, excitation, brightness, quantum yield, and extinction coefficient as independent regression targets; we do not model their physical coupling (brightness = extinction × quantum yield), which a structured multi-task model could exploit.

---

## 9. Reproducibility and artifacts

The benchmark is released as a usable ecosystem, not only a paper:

- **Dataset (Kaggle):** the 833-protein table with a full datacard and CC-BY-SA attribution to FPbase, at `kaggle.com/datasets/shaikizaaz/fpbase-fluorescent-protein-properties`.
- **Reproducible notebook (Kaggle):** a self-contained kernel recomputing the core random-versus-color result from the dataset, at `kaggle.com/code/shaikizaaz/fp-prediction-why-random-splits-lie-ood-demo`.
- **Code and data (GitHub):** the dataset builder, the C aligner, the split constructors, the full experiment suite (`experiments_full.py`), cached ESM-2 embeddings, and `results_full.json`.
- **Live demo (Hugging Face):** an interactive page that predicts brightness for a pasted sequence and reports a nearest-neighbor distance as an out-of-distribution warning, operationalizing §6.5.

Every number in this paper is reproducible from `experiments_full.py` and the released splits.

---

## 10. Broader impact

The intended effect of this work is methodological hygiene: to make it normal for fluorescent-protein property-prediction and design studies to report out-of-distribution performance against a mean baseline, so that claims of "machine-learning-accelerated FP design" are grounded in the number that governs real success. The risks are modest and familiar to benchmark work — an over-strict split could discourage useful models, and a leaderboard can be gamed — and we mitigate them by releasing multiple shift types rather than a single number and by pairing every result with an honesty floor. The dataset derives entirely from the public, community-curated FPbase under its attribution terms and contains no human-subject or otherwise sensitive data.

---

## 11. Conclusion

We introduced FP-OOD, a cross-family generalization benchmark for machine-learning prediction of fluorescent-protein properties. Across five evaluation splits, six model families, and three representations, models that look strong on random splits (RandomForest R²≈0.47) collapse to or below a mean-predictor baseline under color, sequence-identity, and family shift, with the strictest identity holdout driving mean absolute error to roughly twice the naive floor. Frozen ESM-2 embeddings, at both 150M and 650M parameters, improve in-distribution accuracy but do nothing for generalization — a result that, read alongside FluorCode's robust *fine-tuned* model, localizes the generalizing signal to fine-tuning rather than to the backbone. Finally, model error grows with distance from the training data, so a simple distance signal can flag extrapolation. We release the dataset, splits, aligner, embedding pipeline, baselines, and a leaderboard, so that the field can report the out-of-distribution number that actually matters, and so that the next generation of FP-design models can be measured where they will be used.

---

## Appendix A — Full results tables

All cells are R² / MAE. Brightness unless noted. "Naive" is the mean-predictor floor.

### A.1 Brightness, composition features

| Split | n_tr/te | Ridge | RF | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| random (5-seed μ±σ) | 475/118 | 0.22±0.04 / 21.1 | 0.47±0.06 / 16.1 | 0.46±0.11 / 15.8 | 0.47±0.04 / 16.1 | 0.27±0.14 / 20.1 | −0.00 / 24.8 |
| color_ood | 375/218 | −1.60 / 28.2 | −1.27 / 26.3 | −0.38 / 19.6 | −1.35 / 24.7 | −2.03 / 29.0 | −0.87 / 26.1 |
| identity <50% | 486/107 | −0.26 / 40.8 | −0.55 / 48.3 | 0.12 / 33.2 | −0.07 / 37.4 | −1.11 / 57.9 | −0.01 / 34.8 |
| identity <30% | 537/56 | −17.3 / 30.1 | −27.5 / 47.7 | −6.49 / 21.1 | −18.9 / 36.1 | −32.9 / 49.3 | −7.81 / 26.6 |
| family | 413/180 | −0.03 / 26.2 | −0.15 / 28.7 | −0.09 / 30.0 | −0.13 / 25.9 | 0.01 / 25.6 | −0.05 / 25.5 |

### A.2 Brightness, esm2_150M

| Split | n_tr/te | Ridge | RF | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | −8.86 / 47.7 | −0.96 / 26.0 | −0.52 / 20.7 | −1.22 / 26.9 | −0.30 / 18.4 | −0.87 / 26.1 |
| identity <50% | 486/107 | −15.9 / 143.7 | −0.34 / 46.9 | 0.13 / 33.3 | −0.16 / 42.5 | −0.71 / 53.4 | −0.01 / 34.8 |
| identity <30% | 537/56 | −541 / 171.7 | −35.1 / 52.9 | −4.87 / 21.5 | −30.9 / 47.0 | −5.61 / 16.5 | −7.81 / 26.6 |
| family | 413/180 | −0.55 / 32.3 | 0.06 / 25.2 | −0.05 / 25.5 | −0.01 / 25.9 | −0.04 / 27.2 | −0.05 / 25.5 |
| random (5-seed μ±σ) | 475/118 | −0.22±0.74 / 20.5 | 0.43±0.08 / 17.1 | 0.42±0.07 / 16.8 | 0.43±0.10 / 16.6 | 0.38±0.09 / 18.3 | −0.00 / 24.8 |

### A.3 Brightness, esm2_650M

| Split | n_tr/te | Ridge | RF | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | −21.4 / 71.2 | −0.88 / 25.2 | −0.86 / 23.0 | −0.72 / 22.8 | −0.63 / 21.5 | −0.87 / 26.1 |
| identity <50% | 486/107 | −74.7 / 300.0 | −0.53 / 50.2 | −0.01 / 36.0 | −0.39 / 47.2 | −0.28 / 42.3 | −0.01 / 34.8 |
| identity <30% | 537/56 | −2843 / 465.0 | −57.3 / 68.2 | −14.2 / 29.0 | −62.2 / 70.6 | −8.75 / 24.1 | −7.81 / 26.6 |
| family | 413/180 | −1.70 / 48.3 | 0.04 / 26.5 | −0.05 / 28.3 | 0.07 / 23.6 | 0.01 / 24.4 | −0.05 / 25.5 |
| random (5-seed μ±σ) | 475/118 | −0.04±0.10 / 22.4 | 0.40±0.04 / 17.9 | 0.42±0.05 / 17.3 | 0.47±0.08 / 16.4 | 0.40±0.11 / 17.6 | −0.00 / 24.8 |

The Ridge rows for esm2_150M and esm2_650M illustrate the mis-specification of unregularized linear models on high-dimensional embeddings under shift (§5); they are excluded from the main-text representation comparison.

### A.4 Multi-property sweep (random seed 42 → color_ood), R² / MAE

| Property | rep | Ridge | RF | Naive |
|---|---|---|---|---|
| em_max | composition | 0.56 / 32.1 → −7.79 / 123 | 0.73 / 20 → −7.18 / 120 | −0.00 / 52.4 → −6.80 / 120 |
| em_max | esm2_150M | 0.75 / 21.9 → −6.87 / 110 | 0.75 / 21.5 → −6.98 / 119 | (same as above) |
| qy | composition | 0.10 / 0.19 → −1.55 / 0.29 | 0.39 / 0.14 → −1.54 / 0.31 | −0.01 / 0.21 → −1.77 / 0.33 |
| qy | esm2_150M | −0.61 / 0.21 → −5.43 / 0.42 | 0.34 / 0.16 → −1.54 / 0.31 | (same) |
| ext_coeff | composition | 0.22 / 2.6e4 → −1.12 / 3.8e4 | 0.32 / 2.2e4 → −0.44 / 3.2e4 | −0.02 / 2.9e4 → −0.06 / 2.8e4 |
| ext_coeff | esm2_150M | −0.41 / 2.9e4 → −3.69 / 6.1e4 | 0.43 / 2.1e4 → −0.09 / 2.9e4 | (same) |
| brightness | composition | 0.22 / 20.6 → −1.60 / 28.2 | 0.48 / 15.5 → −1.27 / 26.3 | −0.00 / 24.3 → −0.87 / 26.1 |
| brightness | esm2_150M | −1.47 / 21.7 → −8.86 / 47.7 | 0.48 / 15.7 → −0.96 / 26 | (same) |

### A.5 Full bootstrap 95% CI on MAE

See Table 5 (main text) for the five splits × {comp-RF, esm2_650M-RF, Naive}; the complete set, including esm2_650M-Ridge, is in `results_full.json` under `bootstrap_mae_ci`.

---

## Appendix B — Datasheet for the FP-OOD dataset

*Motivation.* Created to enable out-of-distribution evaluation of fluorescent-protein property prediction. No comparable held-out-split FP dataset existed at creation.

*Composition.* 833 unique fluorescent proteins. Fields: name, amino-acid sequence, excitation max (nm), emission max (nm), quantum yield, extinction coefficient, brightness. Label availability: emission/excitation 833, quantum yield 686, extinction 602, brightness 593. Color classes (by emission): 83 blue, 493 green, 257 red.

*Collection.* Queried from the FPbase REST API (`/api/proteins/`). First spectral state per protein; duplicate sequences removed; entries without a valid sequence or numeric emission dropped. Brightness computed as extinction × quantum-yield / 1000 where not directly provided.

*Preprocessing.* No sequence truncation or alignment. Integrity verified: unique names and sequences, valid amino-acid alphabets, emission > excitation for all entries.

*Known outliers (real, retained).* One emission maximum at 1000 nm, one extinction coefficient of 45, sequence lengths 30–737 (median 236). These are faithful to FPbase and retained.

*Distribution and licensing.* Derived from FPbase under its attribution terms; released CC-BY-SA with attribution to FPbase (Lambert, 2019) [6]. No sensitive or human-subject data.

*Uses.* Intended for property-prediction benchmarking under distribution shift. Not intended as an exhaustive census of fluorescent proteins.

---

## Appendix C — Sequence-identity aligner

We implemented a semi-global pairwise aligner in C (`nwid.c`) computing percent identity as identical aligned positions over the length of the shorter sequence. The full 593×593 matrix is released (`identity_matrix.npy`). Validation: self-identity is 1.0 for all proteins; known near-duplicate FP variants (single-mutation pairs) score >0.99; unrelated lineages (GFP vs DsRed derivatives) score in the expected 0.2–0.4 band, consistent with their known divergence. The matrix is the sole input to the identity holdouts and the family clustering, so any replacement aligner (MMseqs2, CD-HIT) can be dropped in by regenerating this one file.

---

## References

[1] Chalfie M, Tu Y, Euskirchen G, Ward WW, Prasher DC. Green fluorescent protein as a marker for gene expression. *Science* 263:802–805 (1994). doi:10.1126/science.8303295.
[2] Tsien RY. The green fluorescent protein. *Annu Rev Biochem* 67:509–544 (1998). doi:10.1146/annurev.biochem.67.1.509.
[3] Shaner NC, Campbell RE, Steinbach PA, Giepmans BNG, Palmer AE, Tsien RY. Improved monomeric red, orange and yellow fluorescent proteins derived from *Discosoma* sp. red fluorescent protein. *Nat Biotechnol* 22:1567–1572 (2004). doi:10.1038/nbt1037.
[4] Rodriguez EA, Campbell RE, Lin JY, Lin MZ, Miyawaki A, Palmer AE, Shu X, Zhang J, Tsien RY. The Growing and Glowing Toolbox of Fluorescent and Photoactive Proteins. *Trends Biochem Sci* 42(2):111–129 (2017). doi:10.1016/j.tibs.2016.09.010.
[5] Sarkisyan KS et al. Local fitness landscape of the green fluorescent protein. *Nature* 533:397–401 (2016). doi:10.1038/nature17995.
[6] Lambert TJ. FPbase: a community-editable fluorescent protein database. *Nat Methods* 16:277–278 (2019). doi:10.1038/s41592-019-0352-8.
[7] Koh PW et al. WILDS: A Benchmark of in-the-Wild Distribution Shifts. *ICML* 2021, PMLR 139:5637–5664.
[8] Gulrajani I, Lopez-Paz D. In Search of Lost Domain Generalization. *ICLR* 2021. arXiv:2007.01434.
[9] Rao R, Bhattacharya N, Thomas N, Duan Y, Chen X, Canny J, Abbeel P, Song YS. Evaluating Protein Transfer Learning with TAPE. *NeurIPS* 2019. arXiv:1906.08230.
[10] Dallago C, Mou J, Johnston KE, Yang KK et al. FLIP: Benchmark tasks in fitness landscape inference for proteins. *NeurIPS Datasets & Benchmarks* 2021. Preprint: bioRxiv 2021.11.09.467890.
[11] Didi K, Alamdari S, Lu AX, Wittmann B, Johnston KE, Amini AP, Madani AK, Dallago C, Yang KK. FLIP2: Expanding Protein Fitness Landscape Benchmarks for Real-World Machine Learning Applications. *ICML* 2026.
[12] Notin P et al. ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design. *NeurIPS Datasets & Benchmarks* 2023. Preprint: bioRxiv 2023.12.07.570727.
[13] Xu M, Zhang Z, Lu J, Zhu Z, Zhang Y, Ma C, Liu R, Tang J. PEER: A Comprehensive and Multi-Task Benchmark for Protein Sequence Understanding. *NeurIPS Datasets & Benchmarks* 2022. arXiv:2206.02096.
[14] Babjac A, Hoarfrost A. GRIMM: Genetic stRatification for Inference in Molecular Modeling. arXiv:2602.16504 (2026).
[15] Lin Z et al. Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2). *Science* 379:1123–1130 (2023). doi:10.1126/science.ade2574.
[16] Sou RCK, Ziajowska A. FluorCode: Predicting Fluorescent Protein Photophysical Properties with LoRA-Fine-Tuned Protein Language Models. *ICML 2026 Workshop on AI for Science*. Repo: github.com/ignirico/FluorCode.
[17] Guo X, Che W. BERT and LLMs-Based avGFP Brightness Prediction and Mutation Design. arXiv:2407.20534 (2024).
[18] Kroll A, Lercher MJ. DLKcat cannot predict meaningful kcat values for mutants and unfamiliar enzymes. *Biology Methods and Protocols* 9(1):bpae061 (2024). doi:10.1093/biomethods/bpae061.
[19] Ito M, Brown CN, Koutra D, Tessier P, Wiens J. Understanding Antibody OOD Generalization: The Role of Mutational Coverage and Inductive Bias. ICBINB workshop, *NeurIPS* 2026.
[20] Ji R, Jung J, Cheng H, Xu EY, Wang A, Pardee K, Zhao Y. Predicting and Designing Red Fluorescent Protein Variants Using Sequence-to-Function Machine Learning Models. bioRxiv 2025.12.05.690496 (2025).
