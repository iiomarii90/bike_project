import sys, json, time, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display
from bikeml.config import *
from bikeml.data import *
from bikeml.features import *
from bikeml.evaluation import *
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})
def savefig(name, show=True):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    if show: plt.show()
    plt.close()
def save_json(obj, name):
    (RESULTS_DIR / name).write_text(json.dumps(obj, indent=2, default=float))
