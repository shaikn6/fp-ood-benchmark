# Out of Color: A Cross-Family Generalization Benchmark for Machine-Learning Prediction of Fluorescent-Protein Properties

**Nagizaaz Shaik**

*Belhaven University, Jackson, Mississippi, USA*

*Preprint · December 2026. Code, data, splits, and a live demo: https://github.com/shaikn6/fp-ood-benchmark*

---

## Abstract

Machine-learning models are increasingly used to predict the photophysical properties of fluorescent proteins (FPs) — brightness, emission and excitation maxima — to accelerate the design of new reporters and biosensors. These models are almost always evaluated on random train/test splits. Fluorescent proteins, however, cluster into a handful of evolutionary lineages, so a random split places near-identical variants of the same family on both sides of the split, and the resulting accuracy says little about the deployment-relevant question: can a model trained on known FPs predict a *new* family or a *new* color?

We introduce **FP-OOD**, a benchmark that measures this directly. Starting from 833 fluorescent proteins curated from FPbase, we define five evaluation splits — a random baseline, a color-extrapolation split, two sequence-identity holdouts (<50% and <30% test-to-train identity), and a family-cluster holdout — and pair every model with a naive mean-predictor baseline as an honesty floor. We evaluate six model families (Ridge, RandomForest, k-NN, gradient boosting, an MLP, and the mean baseline) across four representations: amino-acid composition, mean-pooled embeddings from the ESM-2 protein language model at 150M and 650M parameters, and mean-pooled ProtT5-XL embeddings as a second, architecturally distinct model family.

On a random split every representation predicts brightness well above the mean baseline (RandomForest R²≈0.47, MAE 16 vs 24). Under *every* distribution shift this skill largely disappears: **out-of-distribution R² collapses from ≈0.47 to at best 0.13, and to negative values on the color and strict-identity (<30%) splits** — no model retains useful skill at predicting the brightness of sequence-dissimilar proteins. In mean-absolute-error terms the picture is model-dependent and instructive: tree ensembles such as RandomForest fall far below the naive floor (on the <30% identity holdout, MAE 47.7, 95% CI [44.1, 50.9], against the naive 26.6 [24.6, 28.3]), whereas a k-nearest-neighbor or small MLP head on the *same* frozen features can *beat* the floor (MLP MAE 16.5) — not by predicting variation but by regressing toward a shift-appropriate constant, with R² still negative. **Frozen ESM-2 embeddings confer no out-of-distribution robustness over 21 amino-acid fractions** (both marginal-or-negative under every shift, with no consistent edge to ESM-2) — nor does a **second model family**: frozen ProtT5-XL, a different architecture pretrained on a different corpus with a different objective, matches ESM-2 in distribution (R² +0.31 against +0.36) and then collapses by the same margins on every shift, so the result is a property of the task rather than of ESM-2 (§6.3) — and **fine-tuning ESM-2 end-to-end via LoRA at 650M and 3B parameters does not close the identity-shift gap either** — both scales clear the naive floor only on the color split, and no shift yields out-of-distribution ranking skill that is consistent across metrics — a weak global rank correlation under color (Spearman ≈+0.2) does not translate into retrieving the brightest proteins, and the identity and family holdouts show no stable signal. Because 650M matches, and 3B exceeds, the scale at which concurrent work reports robustness, model scale alone does not explain the gap; and **adding that work's chromophore-position bias to the fine-tune does not rescue generalization either** — like the generic head it clears the floor only on color, with no detectable effect on any shift (§6.10). Neither does that work's low-rank schedule: transplanting its **rank-16, last-six-layer LoRA placement** clears the floor only on color as well, and its one apparently improved cell is the model converging onto the training-mean baseline (MAE 26.59 against a 26.57 floor) while ranking anti-correlated (ρ = −0.22), not learning to transfer (§6.12). The collapse is not a capacity artifact in either direction: at **150M** the model still learns in distribution (R² = 0.40, ρ = +0.61) and still fails on every shift, so the gap spans a **twentyfold range of capacity** from 150M to 3B (§6.13). The concurrent robust result is a Pearson correlation under identity-clustered cross-validation; that convention is discriminative — a frozen model and the concurrent work's own baseline both collapse under it (frozen r 0.69→0.27), while only its fine-tuned model stays high — so the gap is not explained by scale, by the bias term in our pipeline, or by the convention alone, and its source in the concurrent work's full pipeline and acknowledged leak is untested (§6.11). The one partial exception is retrieval: on the color split the handful of predicted-brightest proteins is genuinely enriched (hypergeometric p≈0.0004 at the top 10) even though point prediction fails, and an independent permutation test on nearest-neighbor retrieval confirms it (p=0.013) while finding no such signal under identity or family shift. Two further results sharpen the accounting. Against a **median-predictor floor** — harder than the mean wherever the test distribution is displaced (MAE 18.5 against 26.6 on identity <30%) — the collapse is starker than a mean floor reports, making every "below the floor" statement here conservative. And while nothing we tested recovers out-of-distribution skill, **distance-aware shrinkage bounds the damage**, moving Ridge's identity <30% R² from −37.2 onto the floor at −7.8: it cannot make a model useful under shift, but it makes deploying one no worse than declining to predict (§6.14). Finally, model error grows with distance from the training data (Spearman ρ=0.46, p<0.001), a usable extrapolation flag. We release the dataset, splits, aligner, embedding and fine-tuning pipelines, baselines, and a leaderboard so that FP property-prediction and design studies can report the out-of-distribution number that actually governs their success.

---

## 1. Introduction

Fluorescent proteins are among the most widely used tools in modern cell biology. Since the cloning of *Aequorea victoria* green fluorescent protein (GFP) and the demonstration that it could serve as a genetically encoded reporter [1, 2], protein engineers have produced an enormous palette of variants spanning the visible spectrum, including monomeric red, orange, and yellow proteins derived from the *Discosoma* DsRed lineage, far-red proteins, and photoactivatable and photochromic variants [3, 4]. Each new reporter is defined by a handful of measurable properties — excitation and emission maxima (its color), molecular brightness (the product of extinction coefficient and fluorescence quantum yield), maturation rate, and photostability — and the search for variants that are simultaneously bright, correctly colored, and stable is a central and expensive engineering problem.

Two observations make this problem attractive for machine learning, and one makes it treacherous. It is attractive because the mapping from sequence to property is exactly the kind of structured regression that modern models excel at, and because a public, curated database — FPbase [6] — provides sequences paired with measured properties. It is attractive, too, because the alternative is slow: new variants are found by rational, structure-guided mutation of the chromophore environment or by directed evolution over screened libraries, both of which are laborious. A model that could rank candidate sequences before synthesis would be genuinely useful.

The treachery lies in how such models are evaluated. Fluorescent proteins are not a diverse sample of sequence space; they are a few tight evolutionary clusters. The overwhelming majority of entries descend from a small number of ancestors (the Aequorea GFP lineage and the DsRed lineage dominate), and within a lineage, variants frequently differ by only a handful of mutations. When a dataset with this structure is split at random, near-duplicates of the same protein land in both the training and test sets. A model can then score well by recognizing which family a test protein belongs to and reproducing that family's typical property value — a form of memorization that looks like understanding. The number that results, the random-split R² or MAE, is the number almost universally reported, and it systematically overstates how well a model will do on the task people actually care about: predicting the properties of a protein that is *not* a close relative of anything the model has seen.

This is the classic problem of distribution shift, studied at length in general machine learning [7, 8] and increasingly in protein modeling [9, 10, 11, 12], where homology-aware evaluation — holding out whole sequence clusters — is now recognized as the honest protocol. For fluorescent proteins specifically, however, there has been no dedicated benchmark that quantifies the gap between random-split and out-of-distribution performance across properties, representations, and shift types, and that pairs every model against a mean-predictor floor so that "the model learned something transferable" is a claim with teeth. We build that benchmark.

### 1.1 Contributions

1. **A curated, documented dataset and five evaluation splits.** From FPbase we build a clean 833-protein dataset (593 with measured brightness) and define a random split, a color-extrapolation split, two sequence-identity holdouts (<50%, <30%), and a family-cluster holdout, each verified leakage-free. We release them with a datasheet (Appendix B).

2. **A rigorous out-of-distribution evaluation** of six model families across three representations, with a naive mean-predictor as an explicit honesty floor and bootstrap 95% confidence intervals on the headline metric, so that "beats the baseline" is a statistically grounded statement rather than a point estimate.

3. **The finding that neither frozen nor fine-tuned protein language models — across two model families and up to 3B parameters — confer out-of-distribution robustness.** Frozen, mean-pooled ESM-2 embeddings (150M and 650M) markedly improve in-distribution accuracy but collapse to marginal-or-negative OOD R² under every shift, no better than 21 amino-acid fractions, and frozen ProtT5-XL — a different architecture, corpus and pretraining objective — reproduces that collapse at matched in-distribution skill (§6.3), so the finding is not an artifact of one model lineage; and LoRA fine-tuning ESM-2 at 650M and 3B parameters (3 seeds each) does not close the identity- or family-shift gap. Because 650M matches, and 3B exceeds, the scale at which concurrent work (FluorCode) reports robustness from a LoRA fine-tune with a chromophore-aware head, our result rules out model scale as the missing ingredient; and adding that chromophore-aware head to our fine-tune (§6.10) does not rescue generalization either. Moreover FluorCode's robust figures are Pearson correlations under identity-clustered cross-validation (from both gradient boosting on its LoRA embeddings and its chromophore-head model); that convention is discriminative — a frozen model and FluorCode's own baseline both collapse under it — so the remaining candidates are its full fine-tuning pipeline and a soft leak it bounds only for wavelength error (§6.3, §6.7, §6.10, §6.11). We further transplant FluorCode's own rank-16, last-six-layer LoRA placement and find it no closer to crossing the identity or family boundary (§6.12), and we extend the scale sweep downward to 150M, where in-distribution skill is intact and every shift still collapses — so the gap holds across a twentyfold range of capacity and is not an artifact of too many or too few parameters (§6.13).

4. **A calibration result, and a usable mitigation.** Model error grows monotonically with distance to the nearest training protein (Spearman ρ=0.46, p<0.001), showing that a simple distance signal can flag when a model is extrapolating. We then put that signal to work: shrinking predictions toward the training mean in proportion to that distance recovers no out-of-distribution skill but bounds the loss at the naive floor, moving Ridge's identity <30% R² from −37.2 to −7.8 (§6.14). It is the one intervention we found that reliably helps, and what it buys is the guarantee that a deployed model is no worse than declining to predict — a practical safeguard for design campaigns.

5. **A harder honesty floor, and the limits of retrieval.** We show the conventional mean-predictor floor understates the collapse on displaced splits, and adopt a median floor alongside it (MAE 18.5 against 26.6 on identity <30%), under which every negative result here is conservative. Against both floors, nearest-neighbor retrieval over frozen embeddings beats the baseline under color extrapolation and only there (permutation p=0.013; no signal under identity or family shift), with retrieved neighbors sharing ~1% sequence identity — so the surviving signal is representational rather than residual similarity (§6.14).

6. **A reproducible artifact ecosystem.** Public dataset and notebook on Kaggle, code and data on GitHub, and a live demo on Hugging Face, so the benchmark can be used, not just read.

### 1.2 Relationship to concurrent work (FluorCode)

We note at the outset that a closely related and concurrent effort, **FluorCode** [16] (an ICML 2026 workshop paper), applies sequence-identity-clustered cross-validation to FPbase and likewise reports that random cross-validation overstates performance. FluorCode predicts excitation, emission, and brightness with a LoRA-fine-tuned ESM-2 (650M) and a chromophore-aware attention-pooling head, and finds that this *fine-tuned* model remains robust under 50%-identity clustering while an alignment baseline collapses. Our work is complementary rather than redundant in three ways: (i) we add color-held-out and family-held-out splits, which FluorCode does not report; (ii) we add an explicit mean-predictor honesty floor and a distance-versus-error calibration analysis; and (iii) our central representation finding — that *frozen* ESM-2 embeddings do **not** generalize — extends to fine-tuning at FluorCode's own scale: a LoRA fine-tune at 650M — the backbone FluorCode uses — and at 3B does not recover robustness on our identity or family splits (§6.7). FluorCode's end-to-end model pairs the 650M LoRA with a chromophore-aware pooling head; we add its chromophore-position bias to our fine-tune and find it does not rescue any split (§6.10). Two facts narrow the gap further: FluorCode's robust brightness figures (r≈0.90 from gradient boosting on its LoRA embeddings, r≈0.96 from its chromophore-head model) are Pearson *correlations* under ≥50%-identity clustering — a different metric and a differently constructed split from our R²/MAE readout on a <50% holdout — and that convention is discriminative, collapsing a frozen model and FluorCode's own baseline alike (§6.11); its acknowledged soft leak is bounded only for wavelength error. What remains, then, is neither model scale nor the specialized bias but FluorCode's full pipeline and evaluation — recipe, targets, dataset, clustering, and acknowledged leak — which our experiments narrow but do not isolate (§6.7, §6.10, §6.11).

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

Both ESM-2 representations are **frozen** here: we extract embeddings once and do not fine-tune the backbone (end-to-end LoRA fine-tuning is evaluated separately in §6.7). This is the common, cheap way practitioners use protein language models, and it is exactly the regime our central finding concerns. Embeddings were computed once on CPU for all 833 proteins and cached.

### 4.5 Models and honesty floor

For each representation, split, and target we train Ridge regression, a RandomForest, a k-nearest-neighbor regressor (k=5), a HistGradientBoosting regressor (HGB), and a small MLP (two hidden layers, 128–64, early stopping), all at scikit-learn defaults with seed 42, standardizing features (fit on train only) for the scale-sensitive models (Ridge, k-NN, MLP). We additionally train a **DummyRegressor** that always predicts the training-set mean. This mean-predictor is the **honesty floor**: a model that cannot beat it on a given split has learned nothing transferable for that split, regardless of its R². Because brightness is strongly right-skewed and several splits shift its central value as well as its spread, we also report a **median-predictor floor**, which is the harder of the two in absolute error wherever the test distribution is displaced — most sharply on identity <30%, where the training median yields MAE 18.52 against the mean's 26.57 (§6.14). A method that beats only the mean floor on a shifted split has beaten the weaker baseline, so we require the harder of the two before calling any out-of-distribution result useful. We report R² and mean absolute error (MAE), and for the headline cells a bootstrap 95% confidence interval on MAE (1000 resamples of the test set, seed 0).

---

## 5. Experimental setup

All experiments run locally; every reported number comes from an executed run, and the complete record is released as `results_full.json`. The full cross-product — 3 representations × 6 models × 5 splits for brightness, plus a multi-property sweep (emission, quantum yield, extinction coefficient) on the random and color splits — is in Appendix A. In the main text we foreground **tree ensembles (RandomForest and HGB)** for the representation comparison. This is a deliberate methodological choice: a linear model on raw high-dimensional embeddings is mis-specified. An unregularized Ridge on 1280-dimensional standardized ESM-2 features extrapolates catastrophically under shift (MAE up to 465 on the <30% split; Appendix A), which tells us about linear extrapolation in high dimensions, not about the representation. Tree ensembles are scale-free and robust to dimensionality, so they isolate the effect of interest; where linear behavior is informative (composition features, 21-dim) we report Ridge too. The full six-model × three-representation table is in Appendix A, and because the out-of-distribution *MAE* ranking turns out to be head-dependent (§6.2) — a k-NN or MLP head beats the naive floor where a tree ensemble collapses — we take *R²*, which collapses to marginal-or-negative values under every shift (best 0.13, negative on the color and <30% splits), as the primary out-of-distribution metric and read MAE against it.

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

Two reading notes, both important for how this result is interpreted. First, out of distribution the R² collapses from ≈0.47 to marginal-or-negative for every model (full per-model table in Appendix A): it is negative for all models on the color and <30% identity splits, and never exceeds 0.13 on any shift (reached by a k-NN head on the <50% split) — against the random-split 0.47. The encouraging in-distribution number simply does not survive, and this — not any single MAE value — is the robust claim; the absolute-error comparisons below are read against it.

Second, the collapse *in MAE* is model-class-dependent, and honesty requires saying so plainly. Tree ensembles (RandomForest, HGB) and Ridge collapse hardest, which is why we foreground them. But k-NN and a small MLP on the *frozen ESM-2* features actually beat the naive MAE on the shift splits — on the <30% holdout the 150M MLP reaches MAE 16.5 and k-NN 21.5, against the naive 26.6 (Appendix A.2). This is calibration, not generalization, and seeing why requires comparing against the *per-split* naive-R² floor rather than against zero. Because the held-out proteins sit far from the training mean, that floor is itself deeply negative on the shifted splits (−0.87 on color, −7.81 on the <30% identity holdout; §6.7), so a negative R² does not by itself prove a model has failed to beat the baseline — on the <30% holdout these frozen heads (R² −4.9 for k-NN, −5.6 for the MLP) in fact edge *above* the −7.81 floor. What settles the question is ranking: a model with transferable skill should order held-out proteins by brightness, and by that test (§6.8) only the color split retains a usable signal while the identity and family splits do not. The MAE advantage of a k-NN or MLP head comes from shrinking its outputs toward the shifted test regime — lower absolute error without saying *which* protein is brighter — so we treat MAE-versus-the-train-mean as a calibration statistic and read skill off the rank metrics. A reader who cares about MAE alone should note that the model and representation that minimize it out of distribution (a k-NN or MLP head) are *not* the ones that maximize in-distribution accuracy (tree ensembles), which is itself a warning against reading one random-split number as a model's OOD merit.

### 6.3 Frozen protein-language-model embeddings do not rescue generalization

The natural hope is that a large protein language model, having seen tens of millions of sequences, encodes a representation that transfers across families where amino-acid composition cannot. It does not — at least not frozen. Across Table 3, the 650M ESM-2 model is no more robust than 21 amino-acid fractions: on the identity <30% split it is in fact worse (MAE 68.2 vs composition 47.7), and on the color and family splits it sits at the naive floor just like composition. The improvement ESM-2 provides is confined to the in-distribution regime (§6.1), exactly where it is least needed. Scaling from 150M to 650M parameters does not change this.

**A second model family behaves the same way.** ESM-2 is one lineage of protein language model, so a finding resting on it alone could reflect that lineage rather than the task. We therefore repeated the frozen comparison with **ProtT5-XL** (`prot_t5_xl_half_uniref50-enc`), an encoder–decoder model trained on UniRef50 with a span-denoising objective — a different architecture, corpus and pretraining task from ESM-2's masked-residue objective on UniRef50/90. Mean-pooled ProtT5 embeddings behave almost identically (Table 3b). The random-split control first, as a gate on the representation itself: ProtT5 reaches R² = +0.308 against ESM-2 650M's +0.359 under the same heads, so it encodes the task to a comparable degree and its shifted rows are readable. Under shift it collapses in the same pattern — below the naive floor on color (best R² −0.964 against a −0.871 floor), at the floor on family and identity <50%, and far below it on identity <30% (−11.21 against −7.81). Neither model family retains usable skill, and their failures are not merely similar in sign but close in magnitude. The out-of-distribution result is therefore a property of the task and the data, not of ESM-2.

**Table 3b. Frozen ProtT5-XL against frozen ESM-2 650M, best of Ridge, RandomForest and a 5-NN head on each split, R². The random split gates the comparison; every shifted split collapses for both.**

| Split | Naive R² floor | ProtT5-XL (best) | ESM-2 650M (best) |
|---|---|---|---|
| random (control) | −0.00 | **+0.308** | **+0.359** |
| color_ood | −0.871 | −0.964 | −0.847 |
| family_cluster | −0.051 | +0.043 | +0.083 |
| identity <50% | −0.008 | +0.046 | −0.035 |
| identity <30% | −7.814 | −11.21 | −15.57 |

This is where our result meets FluorCode's [16]. FluorCode reports that a *fine-tuned* ESM-2 (650M, LoRA, chromophore-aware pooling) remains robust under 50%-identity clustering. The obvious question is whether fine-tuning is the missing ingredient, so we tested it directly, at FluorCode's own scale and beyond (§6.7). A LoRA fine-tune at 650M — FluorCode's exact backbone — and at 3B did **not** recover robustness: both clear the naive floor only on the color split, and no shift yields ranking skill that is consistent across metrics (§6.7). Because adding parameters from 650M to 3B changes nothing, the gap between our null result and FluorCode's positive one cannot be explained by model scale; the remaining candidate is the adaptation method — a chromophore-aware pooling head and training protocol versus our annotation-free attention head — which we flag as the open variable rather than resolve. For practitioners who reach for a protein language model as a drop-in *frozen* feature extractor, by far the cheaper and more common usage, the cautionary implication stands firmly: frozen PLM features look excellent on a random split and carry no transferable *point-prediction* skill out of distribution, and no usable ranking signal either except weakly under color extrapolation, where retrieval of the top handful does survive (§6.8, §6.14). This holds for both model families we tested (Table 3b).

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

### 6.7 Fine-tuning at 650M and 3B does not cross the identity or family boundary

Frozen features do not transfer under identity or family shift (§6.3; their only residual out-of-distribution signal is weak color retrieval, §6.8); the natural next question is whether *fine-tuning* the backbone recovers transfer, as FluorCode reports for a 650M LoRA model. We tested this at FluorCode's scale and beyond. We LoRA-fine-tuned ESM-2 at **650M** (`esm2_t33_650M_UR50D`) and **3B** (`esm2_t36_3B_UR50D`) parameters — LoRA rank 32 on the query/key/value/dense projections, a learned attention-pooling head (a soft query over residue embeddings, our annotation-free stand-in for FluorCode's chromophore-aware pooling) feeding a two-layer regression head, standardized target, L1 loss, three seeds per split, batch size 16 at 650M and 4 at 3B, sequences truncated at 400 residues (~2% of the set). Each run trained a fixed 30-epoch budget and kept the checkpoint with the best validation MAE on an in-distribution 10% slice of training. The recipe was tuned against the random-split control at seed 42 and then frozen before any shifted split was scored; we required that control to reach an R² of at least 0.35, which both models clear (0.47 at 650M, 0.49 at 3B, with a population seed sd of 0.03 over the three seeds). We judge the outcome by three metrics — point prediction against the naive floor (Table 6), global rank (Spearman), and top-10 retrieval (the §6.8 metric, Table 6b) — because they do not always agree, and the disagreement is itself the finding.

In distribution the fine-tune genuinely learns (random R²=0.47/0.49, MAE 15.2/14.8, per-seed-mean Spearman ≈0.63). Out of distribution it beats the naive *MAE* floor on only one split — color (17.2 at both scales vs 26.1) — and ties or loses on all three identity/family splits, exactly where a matched frozen 650M k-NN head also fails (Table 6). In R² the fine-tune clears the per-split naive-R² floor only on color (−0.13 and −0.17 against −0.87) and sits below it elsewhere, catastrophically on identity <30% (−14.8 and −11.0 against −7.81). That failure is confident wrong extrapolation, not hedging: the model predicts a mean brightness of ≈44 (650M) and ≈38 (3B) for a test family whose true mean is ≈10 — at or above its ≈35 training mean, calling the dimmest proteins in the set brighter than the average protein it trained on. We read the identity <30% magnitude cautiously, because the 3B seed spread is wide (per-seed R² −4.2, −9.4, −19.5, one seed just above the floor); the sign, however, is consistent — fine-tuning never reliably clears that floor.

No shift shows ranking skill that is consistent across metrics, which is the cleanest statement the data support (Table 6b). On **color**, the global rank is weakly but significantly positive (ensemble Spearman +0.24 [+0.12, +0.36] at 650M, +0.17 [+0.03, +0.31] at 3B) — a faint monotonic brightness gradient — yet the model does *not* retrieve the brightest: top-10 precision is 1/10 and 0/10, neither significant. On **identity <50%** the two rank metrics openly disagree: the global Spearman is significantly *negative* (−0.28, −0.36) while top-10 retrieval is significantly *positive* (4/10, hypergeometric p≈0.006 at both scales) — the model recovers a bright subgroup while ordering the bulk backwards. On **identity <30%** and **family**, neither metric is both significant and seed-stable (family's top-10 hits are 7/0/0 and 4/0/3 across the three seeds). We therefore claim no usable out-of-distribution ranking from fine-tuning: where a signal appears it is weak, metric-dependent, and often seed-fragile.

The scale comparison is the point of the experiment. 650M matches FluorCode's backbone exactly and 3B is roughly five times larger, yet the two behave almost identically across all three metrics and neither recovers identity- or family-level skill. In our setup, therefore, **model scale is not the missing ingredient** — more than the earlier small-scale experiment could establish. Two caveats bound the claim and motivate §7: our attention-pooling head is a generic learned query, whereas FluorCode biases pooling toward the chromophore residues — which it locates by alignment to avGFP (the conserved S65-Y66-G67 triad), not from external annotations — and we did not replicate their exact LoRA schedule or preprocessing. Whether that chromophore-aware head, rather than scale, closes the gap is tested directly in §6.10 — it does not. Extending the 650M run to five seeds leaves these conclusions unchanged — the color global rank stays positive (ρ +0.22) and the identity <50% top-10 retrieval stays significant (4/10) — while the color point-R² is seed-noisy (−0.27 ± 0.27 over five seeds), a reminder that rank, not a single R², is the reliable readout.

**Table 6. Fine-tuned ESM-2 at 650M and 3B (3-seed mean) against a matched frozen 650M k-NN head and the naive floor, R² / MAE. The random row is the in-distribution control.**

| Split | FT 650M | FT 3B | Frozen 650M k-NN | Naive |
|---|---|---|---|---|
| random (control) | 0.47 / 15.2 | 0.49 / 14.8 | 0.42 / 17.3 | −0.00 / 24.3 |
| color_ood | −0.13 / 17.2 | −0.17 / 17.2 | −0.86 / 23.0 | −0.87 / 26.1 |
| identity <50% | −0.15 / 41.0 | −0.17 / 37.7 | −0.01 / 36.0 | −0.01 / 34.8 |
| identity <30% | −14.8 / 35.1 | −11.0 / 29.4 | −14.2 / 29.0 | −7.81 / 26.6 |
| family | −0.29 / 28.6 | −0.19 / 28.4 | −0.05 / 28.3 | −0.05 / 25.5 |

**Table 6b. Fine-tuned rank metrics (3-seed ensemble): global Spearman ρ [95% bootstrap CI] and top-10 retrieval hits (hypergeometric p). The two columns disagree on identity <50%.**

| Split | 650M ρ [CI] | 650M top-10 | 3B ρ [CI] | 3B top-10 |
|---|---|---|---|---|
| color_ood | +0.24 [+0.12, +0.36] | 1/10 (p=0.38) | +0.17 [+0.03, +0.31] | 0/10 (p=1.0) |
| identity <50% | −0.28 [−0.48, −0.06] | 4/10 (p=0.006) | −0.36 [−0.56, −0.15] | 4/10 (p=0.006) |
| identity <30% | −0.21 [−0.47, +0.07] | 2/10 (p=0.58) | −0.08 [−0.35, +0.21] | 2/10 (p=0.58) |
| family | −0.01 [−0.16, +0.15] | 3/10 (p=0.01, seed-unstable) | +0.05 [−0.11, +0.20] | 2/10 (p=0.10) |

### 6.8 Ranking partially survives where point prediction fails

A design campaign often needs only to *rank* candidates and synthesize the best few, not to predict each property exactly. We therefore ask a retrieval question: of the proteins a model predicts to be brightest in a held-out pool, how many are truly among the brightest? On the **color split**, a frozen-embedding model enriches for bright variants even though its R² is negative. The top-10 predicted-brightest proteins (150M k-NN head) are brighter than the pool mean by +36.6 brightness units, with precision@10 = 0.40 against a random 0.046 — roughly nine-fold — and the enrichment is significant at the top of the list (hypergeometric p≈0.004 at K=5, p≈0.0004 at K=10, over 10 seeds). It is not a strong effect: it washes out by K=20 and the within-pool rank correlation is weak (Spearman 0.04–0.25 across heads and seeds). On the **<30% identity split** there is no enrichment at all — precision@K sits at or below random. The honest reading is narrow but genuinely useful: under color extrapolation, embeddings retain enough signal to prioritize the top handful of candidates — the operation a design pipeline actually performs — even when they cannot predict brightness values; under the harder identity shift, not even ranking survives.

**Table 7. Top-10 retrieval, frozen 150M embeddings (RF over 10 seeds, k-NN deterministic).**

| Split | Head | precision@10 | top-10 mean − pool mean | Spearman | random P@10 |
|---|---|---|---|---|---|
| color_ood | k-NN | 0.40 | +36.6 | 0.25 | 0.046 |
| color_ood | RF | 0.36 ± 0.07 | +21.7 ± 6.9 | 0.04 ± 0.02 | 0.046 |
| identity <30% | k-NN | 0.20 | ≈0 | −0.04 | 0.179 |

### 6.9 Leave-one-family-out cross-validation

The single family split of §6.2 is weak because FPbase is dominated by one lineage. As a more careful probe we clustered the 593 brightness proteins by pairwise identity (average linkage on 1−identity, cut at 0.98) into four families of at least 15 proteins — covering 98% of the set — and ran leave-one-family-out cross-validation, holding each family out in turn (Table 8; per-fold numbers in Appendix A). An ESM-2 (150M) RandomForest edges the naive floor on the *macro* average over families (26.2 vs 27.8 MAE) but *loses* once that average is weighted by the number of test proteins (26.1 vs 24.1); the macro win is carried entirely by one 29-protein, near-constant family. We therefore claim no reliable cross-family edge: on the proteins that actually dominate the data, predicting the mean is as good or better. This directly reinforces the data-diversity bottleneck discussed in §7.

**Table 8. Leave-one-family-out CV, brightness MAE (four families).**

| Average | Naive | composition-RF | esm2_150M-RF |
|---|---|---|---|
| macro (unweighted) | 27.8 | 33.2 | 26.2 |
| protein-weighted | 24.1 | 33.8 | 26.1 |

### 6.10 A chromophore-aware pooling head does not rescue it either

Section 6.7 isolated the *adaptation method*, not scale, as the remaining difference from FluorCode, whose 650M LoRA is paired with a chromophore-aware pooling head. We therefore added its chromophore-position bias to our fine-tune. Following FluorCode, we locate each protein's chromophore-forming triad without external annotations — the X-[YWFH]-G motif whose central aromatic lies nearest avGFP's conserved S65-Y66-G67 — which places a triad in 545 of 593 proteins (92%; every located triad matches the motif, and avGFP self-maps to positions 64-65-66). We then add FluorCode's bias mechanism — a learned scalar (initialized to 3.0) on the attention-pooling logits at those three residues — to the same 650M LoRA pipeline, three seeds, under the same in-distribution control (random R²=0.48). We add only this bias, with FluorCode's inference-time motif localization, not its full recipe (their rank-16 last-six-layer LoRA, multi-task Huber targets, gradient-boosting fusion, and training-time alignment-based localization), so this isolates the bias term's effect in our pipeline rather than replicating theirs, and we verified the bias lands on the right residues: in every one of the 545 located proteins the three marked tokens decode back to the X-[YWFH]-G triad. One caveat is built into the data: the motif is locatable on 99% of the family-split test proteins and 87% of the color-split, but on only 60% and 25% of the identity <50% and <30% test sets, so on the strictest splits the bias is inactive for most proteins and no effect is expected there.

The head produces no detectable effect on any split: like the generic head it clears the naive floor only on color (R² −0.17 against −0.87; MAE 17.6 against 26.1) and sits at or below it on every identity and family shift (Table 9). Read per seed on the three shared seeds, the chromophore-minus-generic change in R² is −0.04 on color, +0.08 on identity <50%, and +0.16 on the family split. The color and identity deltas straddle zero across the three seeds, and the family mean, though positive, carries a paired *t* ≈ 1.6 (2 d.f., not significant) with a confidence interval spanning zero. The single-snapshot rank differences in Table 9 — the color global rank (Spearman +0.24 to +0.10), the identity <50% top-10 (4/10 to 2/10), and the family split's lower error (MAE 28.6 to 25.9, reaching but not beating the naive 25.5) with higher rank (ρ +0.15) — track that same non-significant three-seed signal: the per-seed rank deltas themselves change sign across the three seeds (the identity <50% Spearman delta is +0.40, −0.26, +0.32), so none is a reproducible effect. A wrong-position control — the same bias magnitude at a deterministically non-chromophore residue — tests whether even the family movement is chromophore-specific. We ran it, at three seeds, but only on identity <30% before compute ran out: it gives R² = −18.38 (per-seed −17.29, −16.51, −21.34) against the chromophore head's −15.23 and the generic head's −14.81 on that split, all three far below the −7.81 floor. Misplacing the bias therefore does not help and may hurt slightly, which is consistent with the bias being inert rather than useful, but the comparison is weak evidence on its own terms: identity <30% is precisely the split where the chromophore is locatable on only a quarter of test proteins, so the correctly placed bias is itself mostly inactive there. The control that matters — the same contrast on the family split, where §6.10's only positive nudge appears — remains unrun, so the attribution of that nudge stays open. None of this bears on the conclusion, which rests on the *absence* of any floor-clearing gain. Taken with §6.7, the finding is that **neither model scale (to 3B) nor a FluorCode-style chromophore-aware head recovers out-of-distribution brightness prediction in our setup.**

**Table 9. Generic versus chromophore-aware pooling head (ESM-2 650M LoRA, 3 seeds): R² / MAE against the naive floor, ensemble Spearman ρ, and top-10 retrieval. Asterisk marks hypergeometric p < 0.05.**

| Split | Head | R² (floor) | MAE (naive) | ρ | top-10 |
|---|---|---|---|---|---|
| color_ood | generic | −0.13 (−0.87) | 17.2 (26.1) | +0.24 | 1/10 |
| color_ood | chromophore | −0.17 (−0.87) | 17.6 (26.1) | +0.10 | 1/10 |
| identity <50% | generic | −0.15 (−0.01) | 41.0 (34.8) | −0.28 | 4/10* |
| identity <50% | chromophore | −0.07 (−0.01) | 40.1 (34.8) | −0.13 | 2/10 |
| family | generic | −0.29 (−0.05) | 28.6 (25.5) | −0.01 | 3/10* |
| family | chromophore | −0.13 (−0.05) | 25.9 (25.5) | +0.15 | 3/10* |

The identity <30% split is omitted from Table 9 because the chromophore is locatable on only 25% of its test proteins, leaving the bias inactive; both heads sit far below the floor there (R² ≈ −15).

### 6.11 The reported robustness is not an artifact of the evaluation convention

FluorCode reports its robustness as a Pearson correlation under MMseqs2 ≥50%-identity group cross-validation — brightness *r* ≈ 0.90 from gradient boosting on its LoRA-ESM2 embeddings and *r* ≈ 0.96 from its end-to-end LoRA-plus-chromophore-head model, against *r* ≈ 0.91 and 0.96 on a random split. This is a different readout from ours in two ways — a linear correlation rather than variance-explained R², on an identity-clustered split constructed differently from our single <50% holdout — so we ask whether the convention itself manufactures a high correlation from embeddings that carry no skill under our readout. It does not (Table 10): the convention is discriminative, collapsing models that do not genuinely transfer. FluorCode's own alignment baseline (gradient boosting on an MSA one-hot encoding) collapses from random *r* = 0.78 to clustered *r* = 0.13. A frozen 650M under an approximation of that convention — representative ≥50%-identity clustering (non-transitive, so some >50%-identical pairs straddle folds; 29 clusters here, against the 37 MMseqs2 reports at 50% identity), 20-fold group cross-validation, out-of-fold predictions pooled into one Pearson *r* — falls from *r* = 0.69 on a random split to *r* = 0.27 under clustering (pooling lifts it above the 0.08 within-fold mean, but nowhere near FluorCode's 0.90). And our own LoRA fine-tune of the same 650M backbone, which reaches a per-seed *r* = 0.72 in distribution, collapses to *r* = −0.04 on our identity <50% holdout. Every model we can inspect — baseline, frozen, and our fine-tune — loses its correlation under identity-clustered evaluation; only FluorCode's fine-tuned LoRA retains it. We therefore rule out three candidates for the gap — model scale, the chromophore bias in our pipeline, and the evaluation convention alone — none of which reproduces FluorCode's robustness or explains its loss in our hands. What remains is untested: the rest of their recipe (multi-task Huber targets, gradient-boosting or MLP fusion) — their rank-16 last-six-layer LoRA placement we do test, and it does not close the gap either (§6.12) — the differently constructed clustering, their dataset and preprocessing — their alignment baseline already reaches *r* = 0.78 in distribution, above our fine-tune's 0.72, so the data or targets differ before any shift — and an acknowledged soft leak (reuse of random-fold-0 LoRA embeddings at evaluation) whose effect FluorCode bounds to 1–2 nm for wavelength error and leaves unquantified for the brightness correlation. We also did not run our own fine-tune under their clustered cross-validation, only our <50% holdout.

**Table 10. Brightness Pearson r, in distribution versus identity-clustered out-of-distribution.** FluorCode's rows are its reported numbers under MMseqs2 ≥50%-identity clustering. Our frozen row is a single 20-fold run under representative ≥50%-identity clustering (pooled out-of-fold predictions); our fine-tuned row is the mean over five seeds on the <50%-identity holdout. The out-of-distribution column is identity-clustered throughout but not an identical protocol across rows.

| Model (brightness Pearson r) | in-distribution (random) | identity-clustered OOD |
|---|---|---|
| FluorCode FPredX baseline | 0.78 | 0.13 |
| FluorCode LoRA + gradient boosting | 0.91 | 0.90 |
| FluorCode LoRA + chromophore-head MLP | 0.96 | 0.96 |
| our frozen ESM-2 650M | 0.69 | 0.27 |
| our fine-tuned ESM-2 650M LoRA | 0.72 | −0.04 |

### 6.12 FluorCode's low-rank schedule does not close the gap either

Section 6.11 left FluorCode's exact low-rank schedule among the untested candidates. We tested its rank and placement directly. FluorCode adapts **rank 16, α = 32, on the last six of ESM-2 650M's 33 layers** (layers 27–32, four attention adapters each: query, key, value, and attention output), where our §6.7 fine-tune used rank 32 across all layers. We transplanted their rank and placement into our pipeline and left everything else at our frozen settings — 30 epochs, dropout 0.05, three seeds, the same splits and floors. This is therefore **their rank and placement at our budget**, not their schedule: they train for 100 epochs with a five-epoch warm-up and no adapter dropout, and we did not adopt those.

The narrower, shallower adapter does not recover transfer (Table 11). In distribution it matches our rank-32 run (R² = 0.455 against 0.467, Spearman +0.646), confirming the configuration trains properly. Out of distribution it clears its naive-R² floor only on color, as every configuration we have tested does, and sits at or below the floor on all three identity and family splits.

One cell invites over-reading and should not be read that way. On identity <30% the rank-16 configuration scores R² = −8.98 against our rank-32 run's −14.81, which looks like a substantial recovery. It is not a gain in predictive skill: its MAE is **26.59 against a naive floor of 26.57**, meaning the model has converged onto the training-mean baseline rather than improved upon it, and its Spearman falls to **−0.220**, so the ordering it produces is anti-correlated with truth. The R² improved because the model stopped extrapolating confidently in the wrong direction, not because it started ranking correctly — the §6.7 failure mode (predicting ≈44 for a family whose true mean is ≈10) is simply less extreme. Two further considerations bound the comparison: these runs were executed in a different compute environment from the committed tables, which a matched re-run of one published cell places at ≈0.08 in R² on the color split (§9), and identity <30% has a per-seed spread running from −10.7 to −18.7, so a shift of this size sits inside the split's own noise. We therefore report the rank-16 placement as **no closer to crossing the identity or family boundary** than rank 32, which removes the low-rank schedule from the list of candidate explanations in §6.11 and leaves the remaining differences — multi-task targets, dataset and preprocessing, clustering construction, fusion head, and the acknowledged leak — as the open ones.

**Table 11. FluorCode's LoRA rank and placement (rank 16, α = 32, layers 27–32) against our rank-32 all-layer configuration on ESM-2 650M, three seeds, R² / MAE. Both clear the floor only on color. Run in a different compute environment from Table 6; see §9.**

| Split | rank 16, last 6 layers | rank 32, all layers | Naive floor (R² / MAE) |
|---|---|---|---|
| random (control) | +0.455 / 14.9 | +0.467 / 15.2 | −0.00 / 23.3 |
| color_ood | −0.301 / 18.6 | −0.132 / 17.2 | −0.87 / 26.1 |
| identity <50% | −0.117 / 40.0 | −0.151 / 41.0 | −0.01 / 34.8 |
| identity <30% | −8.98 / 26.6 | −14.81 / 35.1 | −7.81 / 26.6 |
| family | −0.069 / 26.2 | −0.285 / 28.6 | −0.05 / 25.5 |

### 6.13 The collapse is not a capacity artifact: 150M behaves like 650M and 3B

Section 6.7 ruled out scale upward, comparing 650M against 3B. The symmetric question is whether the collapse is instead an artifact of *over*-capacity — a large model memorizing families it has seen. We therefore ran the full fine-tuning recipe at **ESM-2 150M** (`esm2_t30_150M_UR50D`), all five splits, three seeds, otherwise identical settings.

It behaves like the larger models (Table 12). In distribution it learns the task cleanly — R² = +0.397 with Spearman +0.606, and an MAE of 15.6 against a naive 23.3 — so the recipe is sound at this scale. Under shift it collapses in the same pattern: below its naive-R² floor on both identity splits, at the floor on family, and above the floor only on color. Two details sharpen the reading. First, on identity <50% the model's MAE (42.9) is *worse* than simply predicting the training mean (34.8) while its Spearman is **−0.277**, so it is both less accurate than the floor and actively mis-ordering; a mild-looking R² of −0.247 conceals this. Second, identity <30% reproduces the catastrophic cell at −14.19 against a −7.81 floor, within the seed spread of the 650M result.

Taken with §6.7, the failure therefore spans **150M to 3B, a twentyfold range of capacity**, with in-distribution competence intact at every point. The generalization gap on this task is not a question of having too few or too many parameters.

**Table 12. ESM-2 150M fine-tuned on all five splits, three seeds, against the per-split naive floor. In-distribution skill is intact; every shift collapses. Run in the same environment as Table 11; see §9.**

| Split | R² | Naive R² floor | MAE | Naive MAE | Spearman ρ |
|---|---|---|---|---|---|
| random (control) | **+0.397** | −0.00 | 15.6 | 23.3 | +0.606 |
| color_ood | −0.380 | −0.87 | 19.2 | 26.1 | +0.151 |
| family | −0.078 | −0.05 | 25.6 | 25.5 | +0.135 |
| identity <50% | −0.247 | −0.01 | 42.9 | 34.8 | −0.277 |
| identity <30% | −14.19 | −7.81 | 34.1 | 26.6 | −0.054 |

### 6.14 What, if anything, beats the floor: retrieval, and a bound on the damage

Sections 6.7 through 6.13 establish that no adaptation regime we tested — frozen features, LoRA at four scales, a chromophore-aware head, or FluorCode's rank and placement — crosses the identity or family boundary. This section asks the complementary question a practitioner actually faces: given that regression fails, is there any predictor over the same frozen representation that beats the floor, and can the failure at least be made harmless? We compare, on frozen 650M embeddings and the identical splits, Ridge, a RandomForest, cosine nearest-neighbor retrieval at k = 1, 5, 10 and 25, and distance-aware shrinkage, against **both** floors of §4.5. For the retrieval result we add a label-permutation null: the neighbor selection is held fixed and only the training labels attached to it are shuffled (2000 draws), which isolates "the retrieved neighbor carries brightness information" from "this test set is easy to hit".

Three findings, in descending order of confidence (Table 13).

**The mean floor understates the collapse.** On the displaced splits the median predictor is far harder than the mean: MAE 18.52 against 26.57 on identity <30%, and 21.29 against 26.15 on color. Every "worse than the naive floor" statement elsewhere in this paper is therefore conservative. Measured against the median, the 650M fine-tune's identity <30% error (MAE 34.09, §6.7) is not marginally below a baseline but **1.8 times** the error of predicting a single constant.

**Retrieval beats both floors under color shift, and only there.** Nearest-neighbor retrieval reaches MAE 20.64 on color against floors of 26.15 and 21.29, with permutation *p* = 0.013 — a genuine signal, and an independent confirmation of the top-10 retrieval effect in §6.8 using a different estimator and null. On the identity splits its raw advantage is larger (10.15 against a 18.52 median floor on identity <30%) but **not significant** at these test sizes (*p* = 0.226 at n = 56; *p* = 0.114 at n = 107), and on family it carries no signal at all (*p* = 0.597). We therefore claim retrieval skill under color extrapolation and claim none under identity or family shift, despite the suggestive point estimates. We note one diagnostic against a leakage explanation: on identity <30% the retrieved neighbors share a **mean 1.1% and maximum 6.7% sequence identity** with their queries, so whatever signal exists is carried by embedding-space proximity rather than residual sequence similarity.

**The failure can be bounded even where it cannot be fixed.** Shrinking each prediction toward the training mean in proportion to the query's distance from the training set — calibrated only on the training set's own leave-one-out nearest-neighbor similarity, using no test statistic — recovers no signal whatsoever, but converts catastrophic extrapolation into graceful degradation: Ridge's identity <30% R² moves from **−37.16 to −7.81** and its identity <50% R² from **−2.47 to −0.008**, in both cases landing exactly on the floor rather than far beneath it. This is the practical recommendation the benchmark supports. It does not make a model useful out of distribution; it guarantees that deploying one is no worse than declining to predict, which is the failure mode §6.7 documents and the one that would mislead a design campaign.

**Table 13. Frozen 650M embeddings: mean absolute error against both floors, with a label-permutation p-value for nearest-neighbor retrieval. Bold marks the one cell that beats the harder floor at p < 0.05.**

| Split | naive mean | naive median | Ridge | RandomForest | kNN-1 | kNN-1 *p* | Ridge + shrinkage (R²) |
|---|---|---|---|---|---|---|---|
| color_ood | 26.15 | 21.29 | 24.65 | 25.88 | **20.64** | **0.013** | −0.807 (from −0.958) |
| identity <50% | 34.78 | 32.95 | 73.78 | 48.22 | 28.34 | 0.114 | −0.008 (from −2.467) |
| identity <30% | 26.57 | 18.52 | 50.23 | 75.17 | 10.15 | 0.226 | −7.814 (from −37.160) |
| family | 25.53 | 25.67 | 24.73 | 24.79 | 33.63 | 0.597 | −0.060 (from −0.051) |

---

## 7. Discussion

**What the benchmark establishes.** Fluorescent-protein property predictors that look useful on random splits do not transfer to sequence-dissimilar proteins. Across a color-extrapolation split, two sequence-identity holdouts, and a family-cluster holdout, **out-of-distribution R² collapses from ≈0.47 to marginal-or-negative for every model** (at best 0.13, and negative on the color and strict-identity splits) — no model usefully predicts which unseen protein is brighter — and the strongest in-distribution learners, the tree ensembles, fall well below a mean-predictor baseline in absolute error, while their errors track distance from the training data. Simpler heads (k-NN, a small MLP) can undercut the naive MAE by regressing toward the shifted test mean, but this is calibration, not transferable skill, and it does not restore any ability to rank novel proteins except, weakly, under color shift (§6.8). This is the regime that matters for design, because the entire point of a predictive model in an FP campaign is to say something about proteins that are not already in hand.

**Frozen versus fine-tuned, and the open question.** The most important qualification concerns fine-tuning. Concurrent work (FluorCode [16]) reports that a 650M LoRA fine-tune with a chromophore-aware pooling head recovers robustness under identity clustering. We tested fine-tuning directly and at scale (§6.7): a LoRA fine-tune at 650M — FluorCode's exact backbone — and at 3B, each with a validated in-distribution control (random-split R²≈0.47–0.49), still cleared the naive floor only on the color split and produced no out-of-distribution ranking skill that was consistent across metrics (global rank and top-10 retrieval disagree on the identity <50% split; §6.7). The two scales behaved almost identically, which lets us say something the earlier small-scale experiment could not: out-of-distribution robustness on this task is **not** bought simply by adding parameters. That sharpens, rather than settles, the question. We then added the chromophore-aware head itself (§6.10): a learned bias on the chromophore triad, located without external annotations, in the same 650M LoRA. It too clears the floor only on color, as the generic head does, with no detectable effect on any split once seed variation is accounted for, so the specialized bias, the most natural remaining explanation, does not account for the gap. What then does? FluorCode's robust figures (brightness *r* ≈ 0.90 from gradient boosting on its LoRA embeddings, *r* ≈ 0.96 from its chromophore-head model) are Pearson *correlations* under ≥50%-identity clustering, and we show (§6.11) that this convention is discriminative rather than inflationary: FluorCode's own baseline collapses under it (*r* 0.78 → 0.13), a frozen 650M collapses (0.69 → 0.27), and our own LoRA fine-tune of the same backbone collapses on our identity holdout (0.72 → −0.04) — only FluorCode's fine-tuned LoRA stays high. What remains unexplained is their full pipeline — the exact low-rank schedule, multi-task targets, dataset, clustering construction, and gradient-boosting or MLP fusion we did not replicate — together with a soft leak that FluorCode acknowledges and bounds (to 1–2 nm) for wavelength error, leaving its effect on the brightness correlation unquantified. Our experiments rule out the three candidates most within reach — scale, the chromophore bias term, and the evaluation convention alone — but do not isolate which of the rest is responsible. What the benchmark contributes is the apparatus to adjudicate this — frozen and fine-tuned numbers at matched scale, multiple shifts, a mean floor, and a rank metric — rather than a settled answer. A benchmark that reported only one adaptation regime, or only one shift, would hide exactly this tension. Two further probes close off the nearest remaining explanations: FluorCode's own rank-16, last-six-layer placement, transplanted into our pipeline, is no closer to crossing the boundary (§6.12), and the sweep extended down to 150M collapses exactly as 650M and 3B do, so neither too little nor too much capacity accounts for the gap (§6.13).

**What to do in the meantime.** A benchmark that only reports failure leaves a practitioner with nothing to act on, so we state what the measurements do support. First, evaluate against a median floor, not only a mean one: on displaced splits the median is the harder baseline, and a method that clears only the mean has cleared the weaker test (§6.14). Second, expect ranking, not values, to be the surviving signal, and only under color extrapolation — two independent estimators with different nulls agree there (§6.8, §6.14) and both find nothing under identity or family shift, so a campaign screening a new family should not expect even a usable ordering. Third, and most actionable: couple every deployed predictor to the distance signal of §6.5 and shrink toward the training mean as distance grows. This recovers no skill, and we make no claim that it does; what it does is remove the failure mode that actually causes harm — confident, badly wrong extrapolation — bounding the error at the naive floor instead (R² −37.2 → −7.8 on identity <30%). The honest summary for a design team is that a model trained on known fluorescent proteins should be treated as informative about proteins resembling its training set and as an abstention elsewhere, and that the distance to the nearest training protein is the variable that tells you which regime you are in.

**The dataset-imbalance problem.** Our family split is weaker than we would like, and candidly so: single-linkage clustering of FPbase at 40% identity yields only 14 clusters, one of which contains 323 of 593 proteins. The field's data are dominated by one lineage, which means a clean "leave-one-family-out" protocol is intrinsically hard to construct. Our dedicated leave-one-family-out cross-validation (§6.9) bears this out: averaged over held-out families the best model nominally edges the mean, but once weighted by the number of proteins it loses, because two families hold most of the data and are near-constant in brightness. This is itself a finding about the state of FP data: there are not enough independent, brightness-diverse families to support confident cross-family claims, and progress on FP generalization is partly bottlenecked on data diversity, not only on models. Two checks make the bottleneck concrete. First, a threshold-varied whole-cluster family holdout is degenerate at every cutoff from 0.30 to 0.60: one lineage cluster holds 48–90% of the proteins and always falls into a single group-fold (test folds of 282–537 of 593); our main split (§6.2) instead uses a single group partition (413 train / 180 test proteins) that keeps the dominant lineage in training, rather than a threshold sweep. Within those degenerate folds a frozen 650M RandomForest reaches no useful skill (pooled R² −0.23 to −0.39): it edges the equally depressed floor only at the loosest, most degenerate 0.30 cutoff and sits below the near-zero floor at 0.40–0.60. Second, a learning curve on the main family split, averaged over ten forest seeds, is flat and sits essentially at the naive floor — R² stays in 0.02–0.07 (against the −0.05 floor) and mean absolute error near 24.9 (against the naive 25.5) across training sizes from 103 to 413 proteins, far below the in-distribution 0.47 and with no clear trend. This frozen-650M family result is forest-seed-sensitive: the single seed behind Table 3 (MAE 26.5) is an unfavorable outlier just above the naive floor, whereas the ten-seed mean (24.9) sits just below it. Within the diversity this dataset offers, more labels of the same lineage-dominated kind do not lift the model toward in-distribution skill; the missing ingredient is *independent, brightness-diverse families*, not sheer quantity.

---

## 8. Limitations

We are explicit about what this benchmark does and does not show.

- **Scale.** 833 proteins (593 with brightness) is small by machine-learning standards. The identity <30% test set has only 56 proteins, which is why we rely on MAE-versus-naive and its bootstrap interval rather than on R² magnitude.
- **One dominant lineage.** FPbase's lineage imbalance limits the family split (§7); stronger family-held-out evaluation awaits either more diverse data or explicit phylogenetic lineage labels, which the public API does not currently expose.
- **Adaptation method not exhausted.** We test two heads — a generic learned attention-pooling query (§6.7) and a FluorCode-style chromophore-aware bias (§6.10) — and neither recovers out-of-distribution skill. What remains untested is structure-aware pooling (feeding predicted 3D structure or a structure-token backbone), a faithful replication of FluorCode's full schedule and preprocessing (we do test its rank and placement, §6.12), the wrong-position control on the *family* split specifically — we ran it only on identity <30%, where the correctly placed bias is itself largely inactive, so the small family-split nudge in §6.10 remains unattributed — and other backbones for fine-tuning (we fine-tune ESM-2 only, though we compare a second frozen family in §6.3); extending these was constrained by compute budget.
- **Aligner.** Our identity matrix comes from a custom semi-global aligner rather than MMseqs2/CD-HIT; Appendix C documents its validation, but reproductions with standard tools are welcome and the release is structured to allow a drop-in replacement.
- **Properties.** We treat emission, excitation, brightness, quantum yield, and extinction coefficient as independent regression targets; we do not model their physical coupling (brightness = extinction × quantum yield), which a structured multi-task model could exploit.

---

## 9. Reproducibility and artifacts

The benchmark is released as a usable ecosystem, not only a paper:

- **Dataset (Kaggle):** the 833-protein table with a full datacard and CC-BY-SA attribution to FPbase, at `kaggle.com/datasets/shaikizaaz/fpbase-fluorescent-protein-properties`.
- **Reproducible notebook (Kaggle):** a self-contained kernel recomputing the core random-versus-color result from the dataset, at `kaggle.com/code/shaikizaaz/fp-prediction-why-random-splits-lie-ood-demo`.
- **Code and data (GitHub):** the dataset builder, the C aligner, the split constructors, the full experiment suite (`experiments_full.py`), the LoRA fine-tuning pipeline (`make_ft_bundle.py` to build the leakage-matched split bundle and `hf_ft.py` to fine-tune ESM-2 at 650M and 3B on GPU, saving per-protein predictions, Spearman, and the naive-R² floor), the chromophore-triad locator (`chromophore_index.py`) and the chromophore-aware head option in `hf_ft.py` (§6.10), the retrieval and leave-one-family-out evaluations (`eval_extra.py`), the control runs (`controls_123.py`), the family-threshold-sensitivity and learning-curve analyses (`improve_local.py`), the evaluation-convention replication (`fluorcode_protocol.py`, §6.11), the fine-tune ranking and per-seed statistics that back Tables 9–10 (`ft_analysis.py`), cached ESM-2 embeddings (150M/650M) and ProtT5-XL embeddings with the CPU extractor that produces them (`embed_prott5.py`) and the two-family comparison (`prott5_eval.py`, §6.3), and the complete result records (`results_full.json`, one fine-tune result JSON per GPU job, `eval_extra.json`, `controls.json`).
- **Live demo (Hugging Face):** an interactive page that predicts brightness for a pasted sequence and reports a nearest-neighbor distance as an out-of-distribution warning, operationalizing §6.5.

Every number in this paper is reproducible from the released scripts and splits; the fine-tuning results (§6.7, §6.10, §6.12, §6.13) come from `make_ft_bundle.py`, `chromophore_index.py`, and `hf_ft.py` (the `FT_LORA_SCHEDULE=fluorcode` option selects the rank-16 last-six-layer placement of §6.12), the retrieval, leave-one-family-out, sensitivity, and evaluation-convention results (§6.8–6.9, §6.11, §7) from `eval_extra.py`, `controls_123.py`, `improve_local.py`, and `fluorcode_protocol.py`; the floor comparison, retrieval permutation test, and shrinkage bound of §6.14 from `fix_ood.py`; and the ranking, per-seed delta, and Table 9–10 statistics (§6.7, §6.10, §6.11) from `ft_analysis.py`.

**A note on compute environments.** The results in §6.12 and §6.13 were produced on different GPU hardware from the earlier tables. Rather than assume comparability, we re-ran one already-published cell — the chromophore-head color split of §6.10, three seeds — as a matched anchor in the new environment. It returned a mean R² of −0.252 against the published −0.168, with a per-seed mean |ΔR²| of 0.108. That exceeds the 0.05 threshold we require before pairing runs seed-for-seed, so the new tables are reported as **independent batches** and are not pooled per seed with the earlier ones; the discrepancy is well inside the across-seed standard deviation (≈0.27) on that split, so the two environments agree in distribution while disagreeing per seed. Readers reproducing these numbers on other hardware should expect comparable drift and are advised to re-run an anchor cell rather than compare point estimates across environments. Deterministic cross-environment reproduction of a single seed is not something this pipeline provides, and we do not claim it.

---

## 10. Broader impact

The intended effect of this work is methodological hygiene: to make it normal for fluorescent-protein property-prediction and design studies to report out-of-distribution performance against a mean baseline, so that claims of "machine-learning-accelerated FP design" are grounded in the number that governs real success. The risks are modest and familiar to benchmark work — an over-strict split could discourage useful models, and a leaderboard can be gamed — and we mitigate them by releasing multiple shift types rather than a single number and by pairing every result with an honesty floor. The dataset derives entirely from the public, community-curated FPbase under its attribution terms and contains no human-subject or otherwise sensitive data.

---

## 11. Conclusion

We introduced FP-OOD, a cross-family generalization benchmark for machine-learning prediction of fluorescent-protein properties. Across five evaluation splits, six model families, and three representations, models that look strong on random splits (RandomForest R²≈0.47) see **out-of-distribution R² collapse to marginal-or-negative values under color, sequence-identity, and family shift** — at best 0.13, and negative on the color and strict-identity splits, so none usefully predicts which unseen protein is brighter — and the strongest in-distribution learners, the tree ensembles, are driven to roughly twice the naive mean absolute error on the strictest identity holdout. Frozen ESM-2 embeddings, at both 150M and 650M parameters, improve in-distribution accuracy but confer no out-of-distribution robustness over amino-acid composition; and LoRA fine-tuning ESM-2 at both 650M and 3B does not close the gap either — both clear the naive floor only under color shift — so the robustness FluorCode reports for a 650M fine-tune cannot be attributed to model scale; nor does adding its chromophore-position bias to our pooling recover generalization. Its robust figures are Pearson correlations under identity-clustered cross-validation; that convention is discriminative — a frozen model and FluorCode's own baseline both collapse under it (frozen r 0.69→0.27), and our own fine-tune collapses on our identity holdout (0.72→−0.04) — so the gap is not explained by scale, by the chromophore bias in our pipeline, or by the metric and clustering alone, and its source in FluorCode's full pipeline and acknowledged leak is untested. Ranking partially survives point-prediction failure, but only under color shift. Finally, model error grows with distance from the training data, so a simple distance signal can flag extrapolation. We release the dataset, splits, aligner, embedding and fine-tuning pipelines, baselines, and a leaderboard, so that the field can report the out-of-distribution number that actually matters, and so that the next generation of FP-design models can be measured where they will be used.

---

## Appendix A — Full results tables

All cells are R² / MAE. Brightness unless noted. "Naive" is the mean-predictor floor.

### A.1 Brightness, composition features

| Split | n_tr/te | Ridge | RF | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| random (5-seed mean±sd) | 475/118 | 0.22±0.04 / 21.1 | 0.47±0.06 / 16.1 | 0.46±0.11 / 15.8 | 0.47±0.04 / 16.1 | 0.27±0.14 / 20.1 | −0.00 / 24.8 |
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
| random (5-seed mean±sd) | 475/118 | −0.22±0.74 / 20.5 | 0.43±0.08 / 17.1 | 0.42±0.07 / 16.8 | 0.43±0.10 / 16.6 | 0.38±0.09 / 18.3 | −0.00 / 24.8 |

### A.3 Brightness, esm2_650M

| Split | n_tr/te | Ridge | RF | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | −21.4 / 71.2 | −0.88 / 25.2 | −0.86 / 23.0 | −0.72 / 22.8 | −0.63 / 21.5 | −0.87 / 26.1 |
| identity <50% | 486/107 | −74.7 / 300.0 | −0.53 / 50.2 | −0.01 / 36.0 | −0.39 / 47.2 | −0.28 / 42.3 | −0.01 / 34.8 |
| identity <30% | 537/56 | −2843 / 465.0 | −57.3 / 68.2 | −14.2 / 29.0 | −62.2 / 70.6 | −8.75 / 24.1 | −7.81 / 26.6 |
| family | 413/180 | −1.70 / 48.3 | 0.04 / 26.5 | −0.05 / 28.3 | 0.07 / 23.6 | 0.01 / 24.4 | −0.05 / 25.5 |
| random (5-seed mean±sd) | 475/118 | −0.04±0.10 / 22.4 | 0.40±0.04 / 17.9 | 0.42±0.05 / 17.3 | 0.47±0.08 / 16.4 | 0.40±0.11 / 17.6 | −0.00 / 24.8 |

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
