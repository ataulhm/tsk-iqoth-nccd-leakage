# Interpretable TSK fuzzy classification of the Benign class under leakage-aware evaluation of IQ-OTH/NCCD

Code, per-fold predictions and figures for the paper:

> Mandal AH, Chakraborty S. *Interpretable TSK fuzzy classification of the Benign class under leakage-aware evaluation of the IQ-OTH/NCCD lung CT dataset.* Submitted to *Neural Computing and Applications* (2026).

## What this study does

The public IQ-OTH/NCCD lung CT dataset has no patient identifiers, so most studies split its 1,097 slices at random. Slices of one scan then appear in both training and test sets. This repository:

1. **Audits the data**: 43 exact duplicate images (MD5) and a slice-shape cue that marks Malignant images.
2. **Estimates 110 pseudo-patients** by Ward clustering of frozen DenseNet121 features within each class.
3. **Compares a naive and a grouped protocol** (image-level vs pseudo-patient-level 5-fold CV, seeds 42–44) for nine models.
4. **Evaluates an interpretable first-order TSK fuzzy classifier** on PCA-reduced deep features, with and without class weights.

Main results (grouped protocol, 110 pseudo-patients):

| | Patient accuracy | Patient macro-F1 | Benign patients found |
|---|---|---|---|
| All nine models, naive protocol | 93.6–99.1% | | |
| All nine models, grouped protocol | 78.2–84.5% | | |
| Class-weighted TSK, 16 rules | 80.0% | 75.0% | 10 / 15 |
| SVM (RBF, tuned) | 84.5% | 72.2% | 4 / 15 |

Class weighting was chosen after the first runs, so the Benign comparisons are exploratory.

## Repository layout

```
src/                  experiment code (PyTorch, scikit-learn)
  nf_torch.py         first-order TSK model and training loop (from our earlier study; code unchanged, comments added)
  check_env.py        environment check
  data_audit.py       image manifest, MD5 duplicates, image sizes
  features.py         padded / resized / cropped 224 px images, frozen DenseNet121 features
  groups.py           110 pseudo-patients and the cross-validation folds
  run_frozen.py       Stage A: PCA-64 + TSK R4/8/16, LogReg, SVM, RF, MLP
  run_deep.py         Stages B-C: fine-tuned DenseNet121, DenseNet121 + TSK head
  ablations.py        Stage D: PCA dims, rules, grouping x0.5 / x2, resize / crop, duplicates, size probe
  explain.py          Stage D: Grad-CAM lung focus, rule prototypes, efficiency
  run_extra.py        Stage E: class-weighted models, gentler fine-tuning
  run_anfis.py        Stage F: grid-partition ANFIS on DenseNet121 and VGG-19 features
results/              all outputs used in the paper (CSV / JSON)
  audit/              manifest, duplicates, pseudo-patient groups, folds, environment
  stageA ... stageF/  out-of-fold class probabilities (oof_*.csv) and run info (info_*.csv)
  ablations/, explain/
  analysis/           analyse_results.py (tables, Fig. 2) and make_figures.py (Figs. 1, 3-5)
figures/              the five figures of the paper
data/                 put the dataset here (not included; see data/README.md)
run_all.ps1           runs every stage in order (Windows PowerShell)
```

## How to reproduce

1. **Get the data.** Download IQ-OTH/NCCD (see `data/README.md`) and place it at `data/IQ-OTH_NCCD/`.
2. **Install.** Python 3.12, then `pip install -r requirements.txt`. Install the PyTorch build that matches your GPU from https://pytorch.org first if you need CUDA.
3. **Run the experiments** (about 3 hours on an RTX 4050 laptop GPU):
   ```powershell
   .\run_all.ps1              # prep, A, B, C, D
   .\run_all.ps1 -Stage E     # class weights, gentler fine-tuning
   .\run_all.ps1 -Stage F     # ANFIS comparison
   ```
   Each stage resumes where it stopped. On Linux or macOS, run the scripts in `src/` in the order listed in `run_all.ps1`.
4. **Rebuild tables and figures** without re-running anything, from the saved results:
   ```bash
   cd results/analysis
   python analyse_results.py
   python make_figures.py
   ```

All runs use fixed seeds (42, 43, 44) and deterministic PyTorch settings. Pre-processing, PCA and tuning are fitted inside each training fold.

## Protocols

- **Naive**: all 1,097 images, StratifiedKFold, as in most published studies.
- **Grouped**: one copy of each exact duplicate (1,054 images), StratifiedGroupKFold on pseudo-patients. Probabilities are averaged over seeds, then over each patient's images.

Pseudo-patients are an estimate, not true patient identities. `results/audit/groups.csv` also holds groupings with half and double the number of groups, used as a sensitivity check.

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`). The dataset should be cited as:

> Alyasriy H, Al-Huseiny M (2023) The IQ-OTH/NCCD lung cancer dataset, version 4. Mendeley Data. https://doi.org/10.17632/bhmdr45bh2.4

## License

Code: MIT (see `LICENSE`). The CT images are not part of this repository and remain under the dataset's own terms.

## Contact

Ataul Hoque Mandal, Brainware University and Seacom Skills University, India: mail2ataul@gmail.com
