# Data

The CT images are **not** included in this repository.

1. Download the IQ-OTH/NCCD lung cancer dataset (version 4) from Mendeley Data:
   https://doi.org/10.17632/bhmdr45bh2.4 (a copy is also on Kaggle).
2. Put its three class folders here, so that you have:
   ```
   data/IQ-OTH_NCCD/Bengin cases/
   data/IQ-OTH_NCCD/Malignant cases/
   data/IQ-OTH_NCCD/Normal cases/
   ```
   (The "Bengin" spelling is the dataset's own; the code accepts "Benign cases" too.)
3. Or point the code elsewhere with the environment variable `P2_DATA`.

Expected: 1,097 JPEG files (Normal 416, Benign 120, Malignant 561). `src/data_audit.py` checks this and lists the 43 exact duplicates.
