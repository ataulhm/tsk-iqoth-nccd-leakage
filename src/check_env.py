"""Step 0: record the software and GPU used (results/audit/environment.json)."""
import platform
import sys

import numpy, pandas, scipy, sklearn, torch, torchvision, PIL

from common import OUT, DATA, write_json

env = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
       "torchvision": torchvision.__version__, "cuda_available": torch.cuda.is_available(),
       "cuda": torch.version.cuda, "numpy": numpy.__version__, "pandas": pandas.__version__,
       "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pillow": PIL.__version__,
       "data_folder_found": DATA.exists()}
if torch.cuda.is_available():
    env["gpu"] = torch.cuda.get_device_name(0)
write_json(env, OUT / "audit" / "environment.json")
print(env)
if not DATA.exists():
    sys.exit(f"Data folder not found: {DATA}")
if not torch.cuda.is_available():
    print("WARNING: PyTorch does not see a GPU; Stages B-D would be very slow on the CPU.")
