"""Step 1: list every image with class, size and MD5; mark exact duplicates (first copy kept)."""
import hashlib
import platform
import sys

import numpy as np
import pandas as pd
from PIL import Image

from common import DATA, OUT, CLASSES, FOLDER_TO_CLASS, ensure, write_json

rows = []
# one row per image: path, class, label, size, colour mode and MD5 hash of the file bytes
for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    cls = FOLDER_TO_CLASS[folder.name]
    for f in sorted(folder.iterdir(), key=lambda p: p.name):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        b = f.read_bytes()
        with Image.open(f) as im:
            w, h = im.size; mode = im.mode
        rows.append(dict(path=f"{folder.name}/{f.name}", cls=cls, y=CLASSES.index(cls), w=w, h=h, mode=mode,
                         md5=hashlib.md5(b).hexdigest()))
man = pd.DataFrame(rows)
man["square"] = (man.w == man.h).astype(int)
# identical MD5 = identical file; the first copy is kept (keep = 1), the others are exact duplicates
first = man.groupby("md5").cumcount() == 0
man["keep"] = first.astype(int)
man["dup_of"] = man.groupby("md5")["path"].transform("first")
man.loc[man.keep == 1, "dup_of"] = ""
ensure(OUT / "audit")
man.to_csv(OUT / "audit" / "manifest.csv", index_label="idx")

# duplicate files with different class labels (0 in this dataset)
cross = man.groupby("md5")["cls"].nunique().gt(1).sum()
audit = {
    "n_images": len(man),
    "per_class": man.cls.value_counts().to_dict(),
    "exact_duplicate_extra_copies": int((man.keep == 0).sum()),
    "extra_copies_per_class": man[man.keep == 0].cls.value_counts().to_dict(),
    "duplicate_groups_across_classes": int(cross),
    "after_dedup_per_class": man[man.keep == 1].cls.value_counts().to_dict(),
    "sizes_per_class": {f"{c}|{w}x{h}": int(n) for (c, w, h), n in man.groupby(["cls", "w", "h"]).size().items()},
    "non_square_per_class": man[man.square == 0].cls.value_counts().to_dict(),
    "python": sys.version.split()[0], "platform": platform.platform(),
}
write_json(audit, OUT / "audit" / "audit.json")
print(audit)
