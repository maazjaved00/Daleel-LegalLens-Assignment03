# Assignment 04 — Final Research Study (Public Evidence)

**Validation-Calibrated Selective Legal Entailment with DistilBERT** integrates the LegalLens reproduction and subsequent confidence-calibration/abstention experiments.

The full, identity-bearing manuscript (PDF/Word) and presentation are submitted privately to the instructor; they are **not** distributed in this public repository.

## Repository navigation
- `../Assignment_03/`: complete improved-model code, experimental details, 20 domain-seed runs, results and plots.
- `A2_baseline/Assignment02_Kaggle_Ready.ipynb`: public, identity-sanitized baseline reproduction notebook.
- `figures/`: research charts and architecture/workflow figures used in the manuscript.

## Key evidence
- Dataset: public LegalLensNLI, 312 examples, four domain-held-out evaluations, five seeds.
- Historical A2 Kaggle runs and local A3 runs were executed in different environments: **they are not paired** and must not be treated as a causal intervention comparison.
- Paired comparison on the new local baseline before/after calibration: 233 to 164 false accepted entailment decisions across 20 repeated test runs, with around 90.2% mean acceptance coverage. Three-class macro F1 remains unchanged.
- See `../Assignment_03/results_complete/` for numerical metrics and reproducible validation/test evidence.

## Sources
- Bernsohn et al., EACL 2024: https://doi.org/10.18653/v1/2024.eacl-long.130
- Public dataset: https://huggingface.co/datasets/darrow-ai/LegalLensNLI
- Guo et al., ICML 2017: https://proceedings.mlr.press/v70/guo17a.html
- DistilBERT: https://arxiv.org/abs/1910.01108

This repository contains research artifacts, not a production legal-advice system.

## Public research manuscript

See `Research_Paper_Public.pdf` for the anonymized public research manuscript. The private course submission contains author-identifying information and is not stored in this public repository.
