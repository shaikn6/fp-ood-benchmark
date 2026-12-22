# bioRxiv submission kit — FP-OOD paper

**Manuscript PDF to upload:** `/Users/izaaz95/research/fp-ood-benchmark/Out of Color - A Cross-Family Generalization Benchmark for ML Prediction of Fluorescent-Protein Properties.pdf`
(identical content to PAPER.pdf, just named with the title)

## Field: Title
Out of Color: A Cross-Family Generalization Benchmark for Machine-Learning Prediction of Fluorescent-Protein Properties

## Field: Author
Nagizaaz Shaik (corresponding author). Add your ORCID and affiliation when prompted.

## Field: Subject area / category
Primary: **Bioinformatics**
(Alternative if asked for a second: Synthetic Biology)

## Field: License
**CC-BY 4.0** (allows reuse with attribution; standard for preprints).

## Field: Competing interests
The author declares no competing interests.

## Field: Funding
None.

## Field: Abstract (paste as plain text)
Machine-learning models are increasingly used to predict the photophysical properties of fluorescent proteins (FPs) — brightness, emission and excitation maxima — to accelerate the design of new reporters and biosensors. These models are almost always evaluated on random train/test splits. Fluorescent proteins, however, cluster into a handful of evolutionary lineages, so a random split places near-identical variants of the same family on both sides of the split, and the resulting accuracy says little about the deployment-relevant question: can a model trained on known FPs predict a new family or a new color? We introduce FP-OOD, a benchmark that measures this directly. Starting from 833 fluorescent proteins curated from FPbase, we define five evaluation splits — a random baseline, a color-extrapolation split, two sequence-identity holdouts (<50% and <30% test-to-train identity), and a family-cluster holdout — and pair every model with a naive mean-predictor baseline as an honesty floor. We evaluate six model families across three representations: amino-acid composition and mean-pooled embeddings from the ESM-2 protein language model at 150M and 650M parameters. On a random split every representation predicts brightness well above the mean baseline (RandomForest R2 about 0.47, MAE 16 vs 24). Under every distribution shift the same models fall to or below the mean baseline: on the strictest identity holdout the RandomForest's mean absolute error (47.7, 95% CI [44.1, 50.9]) is roughly twice the naive baseline's (26.6, [24.6, 28.3]). Crucially, frozen ESM-2 embeddings do not rescue generalization: the 650M model is no more robust than 21 amino-acid fractions, even though it clearly helps in-distribution. This complements concurrent work (FluorCode) showing that a fine-tuned ESM-2 remains robust — together the results localize the failure to off-the-shelf embeddings, not to protein language models as such. Finally, model error grows monotonically with distance from the training data (Spearman rho = 0.46, p < 0.001), so models are, in principle, able to flag their own extrapolation. We release the dataset, splits, aligner, embedding pipeline, baselines, and a leaderboard so that FP property-prediction and design studies can report the out-of-distribution number that actually governs their success.

## Field: Data / code availability (paste into the relevant box)
All data and code are public. Code and data: https://github.com/shaikn6/fp-ood-benchmark . Dataset: https://www.kaggle.com/datasets/shaikizaaz/fpbase-fluorescent-protein-properties . Reproducible notebook: https://www.kaggle.com/code/shaikizaaz/fp-prediction-why-random-splits-lie-ood-demo . Interactive demo: https://huggingface.co/spaces/9mark9/fp-ood-brightness . The dataset is derived from FPbase (Lambert, Nature Methods 2019) under its attribution terms.

## Click path once logged in
1. Dashboard → "Submit a new manuscript".
2. Manuscript type: New Results (a full study).
3. Upload PAPER.pdf as the manuscript file.
4. Fill Title, Abstract, Author, Category, License, Competing interests, Funding (above).
5. Paste the Data/code availability text.
6. Review the auto-generated PDF proof, then Submit for screening.
7. Screening typically takes 1–2 business days; you get an email with the DOI and public link.

## Filename
The PDF is already named with the paper title, so you can upload it as-is.
