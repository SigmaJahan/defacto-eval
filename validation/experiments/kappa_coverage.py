"""Coverage of the kappa intervals.

    PYTHONPATH=src python validation/experiments/kappa_coverage.py

The intervals are the Dirichlet default, BCa and percentile without clusters,
and cluster BCa with them. Reuses the simulation in validation/stress_judge.py (sec_coverage): planted
joint label distributions with a known population kappa at n of 30, 100 and
1,000, and clustered data with 5 to 100 clusters of 10 items. Writes
validation/results/study/kappa_coverage.json.
"""

from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import N_PROC, meta, write_json  # noqa: E402
from stress_judge import sec_coverage  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    with Pool(N_PROC) as pool:
        res = sec_coverage(pool)
    res["meta"] = meta(
        {"seconds": time.time() - t0, "source": "validation/stress_judge.py:sec_coverage"}
    )
    print(write_json("kappa_coverage.json", res), f"{time.time() - t0:.0f}s")
