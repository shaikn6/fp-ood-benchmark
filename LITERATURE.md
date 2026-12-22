# Literature & related work (gathered + verified, 2026-12-22)

## CRITICAL reframing note — FluorCode is close prior art
FluorCode (Sou & Ziajowska, ICML 2026 AI4Science workshop; repo github.com/ignirico/FluorCode)
already applies MMseqs2 **sequence-identity-clustered** CV (90/70/50% identity) to FPbase and
reports that random CV overstates performance. It predicts excitation, emission and brightness
with a **LoRA-fine-tuned ESM2-650M** plus chromophore-aware attention pooling, vs an
alignment one-hot baseline (FPredX).

Tension to address head-on:
- FluorCode reports LoRA-ESM2-650M stays stable under 50% clustering (brightness R≈0.96) while
  the alignment baseline collapses (R≈0.13).
- WE find that **frozen, mean-pooled** ESM-2 (150M and 650M) + simple regressors collapses under
  identity/color/family shift.
- Reconciliation = the paper's sharpest point: the collapse is a property of **off-the-shelf frozen
  PLM embeddings**, not of PLMs per se. Task fine-tuning (LoRA + chromophore-aware pooling) is what
  rescues it. Same 650M backbone, opposite outcome depending on frozen-vs-fine-tuned.

Defensible novelty statement:
> "To our knowledge, no prior work provides an FP-property benchmark with held-out **color** and
> **family** splits together with a calibration analysis of error as a function of distance from the
> training data. The closest prior work, FluorCode, applies identity-clustered CV but does not
> include color- or family-held-out splits, and reports that a *fine-tuned* PLM remains robust —
> which we complement by showing that *frozen* PLM embeddings do not."

Cite FluorCode prominently and accurately. Do NOT claim "no one has shown random CV overstates FP
performance" — FluorCode did.

---

## 1. Background
Fluorescent proteins (FPs) are genetically encoded reporters used to label proteins, report cellular
state and build biosensors; the field began with *Aequorea victoria* GFP [1,2]. Engineering has
produced variants across the visible spectrum, including monomeric red/orange/yellow proteins derived
from *Discosoma* DsRed [3]. Rodriguez et al. review ~two decades of this work (monomeric red/far-red,
photoactivatable/photochromic, phytochrome-based scaffolds) [4]. Main design axes: excitation/emission
maxima (color), maturation, photostability, brightness. Molecular brightness is conventionally the
product of extinction coefficient and quantum yield (textbook; FPbase convention).

New variants come from rational structure-guided mutation and from directed evolution by library
screening. Because most mutations lower fluorescence, functional sequence space is narrow. Sarkisyan
et al. measured fluorescence of tens of thousands of avGFP mutants and found pervasive epistasis, so
combining mutations often destroys fluorescence [5].

FPbase is the community database: community-editable, search over 20+ characteristics, a REST API,
with citations and version history [6]. It supplies the sequences and measured properties most
data-driven FP studies use, including FluorCode [17]. FPbase is small and heavily clustered into a few
lineages (Aequorea GFP derivatives, DsRed derivatives, others) — structure that makes the evaluation
protocol especially important.

## 2. Out-of-distribution generalization and distribution shift
Supervised learning assumes test data share the training distribution; when they do not, a model that
scores well on a random split can fail under shift. WILDS gathered ten real-world shift datasets and
found standard-trained models do much worse OOD than in-distribution, with the gap persisting under
existing robustness methods [7]. DomainBed found that under rigorous, standardized model selection,
tuned ERM matched or beat nine domain-generalization algorithms [8]. Lesson: the splitting and
model-selection protocol matters as much as the model.

The same applies to FP data. Random splits put near-identical variants of the same lineage in both
train and test, so a model can score by memorizing family-specific features. The deployment question
is whether a model trained on known FPs predicts a new family or color class — covariate/label shift
tied to evolutionary distance — so random-split accuracy says little about real use.

## 3. OOD generalization in protein / biological sequence ML
Homology-aware evaluation is standard, though strictness varies. TAPE's remote-homology task holds out
evolutionary groups [9]. FLIP provides up to seven splits per fitness landscape for low-resource and
extrapolative settings (e.g. few→many mutations) [10]. FLIP2 adds seven datasets (incl. light-sensitive
proteins) and reports simpler models often match or beat fine-tuned pLMs under its shifts [11].
ProteinGym's supervised track uses random, contiguous and modulo 5-fold schemes (position-based
extrapolation, not identity/family holdout) [12]. PEER is a multi-task benchmark (14–17 tasks) [13]
(split types not verified per task). Identity-clustered splits are also used to expose inflated
performance: GRIMM assigns whole sequence clusters to one partition [14]; a DLKcat reanalysis reports
unreliable kcat predictions below 60% identity to training [15, UNVERIFIED]; a NeurIPS 2026 antibody
study proposes distance-based OOD splits and a mutational-coverage measure [16, UNVERIFIED].

ESM-2 (8M–15B params, masked-LM) is the default pLM backbone [17b]. On OOD generalization the evidence
is mixed: FLIP2 reports fine-tuned pLMs do not reliably beat simple baselines under shift [11]; a 2026
bioRxiv preprint reports degradation on unseen-position/backbone shifts [18, UNVERIFIED]; FluorCode
reports LoRA-fine-tuned ESM-2 stays stable under 50% clustering while a one-hot baseline collapses [19].
Our frozen-embedding collapse is thus in tension with FluorCode's fine-tuned result and we address it
explicitly (see reframing note).

## 4. FP-specific ML prior work
- GFP fitness landscape: Sarkisyan et al. — foundational single-lineage mutation-level dataset [5].
- avGFP brightness with BERT/LLMs: Guo & Che train transformers on ~140k sequences (~30k avGFP) and
  design 10 bright avGFP sequences [20].
- ESM-2 + NN ensembles for avGFP: Arcadia Science (2025), reported predicted-vs-measured discrepancies
  [21, UNVERIFIED non-peer-reviewed].
- Red FPs: Dec 2025 bioRxiv preprint compiled 154 RFPs, predicted emission/Stokes/brightness, tested a
  designed 616 nm variant [22, UNVERIFIED].
- FluorCode: LoRA-fine-tuned ESM2-650M + chromophore-aware pooling on FPbase; predicts ex/em/brightness;
  MMseqs2 group K-fold CV at 90/70/50% identity (183/82/37 clusters) + 20-fold random CV [19, 17].
- VAEs for FP spectra: none found for FPs specifically (VAEs exist for organic dyes / DNA-stabilized
  nanoclusters [23], not FPs).

Novelty: no prior work provides an FP benchmark with held-out color AND family splits plus a
distance-vs-error calibration analysis. FluorCode is closest (identity-clustered CV only).

## References (renumbered clean)
1. Chalfie M et al. GFP as a marker for gene expression. Science 263:802–805 (1994). doi:10.1126/science.8303295
2. Tsien RY. The green fluorescent protein. Annu Rev Biochem 67:509–544 (1998). doi:10.1146/annurev.biochem.67.1.509
3. Shaner NC et al. Improved monomeric red/orange/yellow FPs from Discosoma RFP. Nat Biotechnol 22:1567–1572 (2004). doi:10.1038/nbt1037
4. Rodriguez EA et al. The Growing and Glowing Toolbox of Fluorescent and Photoactive Proteins. Trends Biochem Sci 42(2):111–129 (2017). PMC5272834
5. Sarkisyan KS et al. Local fitness landscape of the green fluorescent protein. Nature 533:397–401 (2016). doi:10.1038/nature17995
6. Lambert TJ. FPbase: a community-editable fluorescent protein database. Nat Methods 16:277–278 (2019). doi:10.1038/s41592-019-0352-8
7. Koh PW et al. WILDS: A Benchmark of in-the-Wild Distribution Shifts. ICML 2021, PMLR 139:5637–5664.
8. Gulrajani I, Lopez-Paz D. In Search of Lost Domain Generalization. ICLR 2021. arXiv:2007.01434
9. Rao R et al. Evaluating Protein Transfer Learning with TAPE. NeurIPS 2019. arXiv:1906.08230
10. Dallago C et al. FLIP: Benchmark tasks in fitness landscape inference for proteins. NeurIPS D&B 2021. biorxiv 2021.11.09.467890
11. FLIP2: Expanding Protein Fitness Landscape Benchmarks. ICML 2026. [authors UNVERIFIED]
12. Notin P et al. ProteinGym. NeurIPS D&B 2023. PMC10723403
13. Xu M et al. PEER: multi-task benchmark for protein sequence understanding. NeurIPS D&B 2022. arXiv:2206.02096
14. Babjac A, Hoarfrost A. GRIMM. arXiv:2602.16504 (2026).
15. DLKcat reanalysis. bioRxiv 2023.02.06.526991. [UNVERIFIED]
16. Understanding Antibody OOD Generalization. NeurIPS 2026. [UNVERIFIED]
17. Sou RCK, Ziajowska A. FluorCode. ICML 2026 AI4Science Workshop. repo: github.com/ignirico/FluorCode
18. Lin Z et al. ESM-2 / evolutionary-scale structure prediction. Science 379:1123–1130 (2023). doi:10.1126/science.ade2574
19. Guo X, Che W. BERT and LLMs-Based avGFP Brightness Prediction and Mutation Design. arXiv:2407.20534 (2024).
20. Arcadia Science. GFP variant design with neural networks (2025). [UNVERIFIED non-peer-reviewed]
21. RFP sequence-to-function ML. bioRxiv Dec 2025 2025.12.05.690496. [UNVERIFIED]
22. FLIP2 degradation under shift (bioRxiv 2026.10.06.756934). [UNVERIFIED]
