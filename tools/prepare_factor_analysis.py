"""Fetch bridgesampling::ier and prepare the factor-analysis matrix (no R required)."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np


URL = "https://raw.githubusercontent.com/quentingronau/bridgesampling/master/data/ier.rda"
OUTPUT = Path(__file__).resolve().parents[1] / "data/factor_analysis/FA_data.npy"
# Fingerprints of the paper's six time series, in the order used by the triangular loading model.
COLUMNS = (
    "4e17447e33f301eeec86df3322e16a6608e757bff5139a2abf5d102c64202713",
    "98138a0afbc489e74f75b2f316002b3748a5439cb0fc83526a932c9b36ff7e68",
    "e2c0672e6d1c5f4021d59ffba8a29dfb93472bc10d08f70fc09cf106b091b46f",
    "affdfeed0fea96c7b614e2b264ef661e4ef54697fd48cb828b16709a2b12257c",
    "c794f15d9e521477e00b8957cf4158f353c5a926cb7b39847fa791390a5402f4",
    "12708b0f3092bd3834ee9ac0a900b8fbe2ef790595f1f8af144fb5fb86102a47",
)


def paper_order(values):
    """Verify the 143 observations per series to eight decimals and restore column order."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape != (143, 6) or not np.isfinite(matrix).all():
        raise ValueError("expected a finite 143 by 6 matrix")
    fingerprints = [sha256(np.rint(col * 1e8).astype("<i8").tobytes()).hexdigest() for col in matrix.T]
    if set(fingerprints) != set(COLUMNS):
        raise ValueError("exchange-rate values do not match the paper; refusing to write a different dataset")
    return matrix[:, [fingerprints.index(key) for key in COLUMNS]]


def main():
    """Download the R dataset or read an offline copy; never round the saved observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rda", type=Path, help="use a local copy of bridgesampling/data/ier.rda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.rda is None and args.output.is_file():
        existing = np.load(args.output, allow_pickle=False)
        if not np.array_equal(existing, paper_order(existing)):
            raise ValueError("cached matrix is not in paper column order")
        print(f"Verified {args.output}")
        return
    try:
        import rdata
    except ImportError:
        parser.exit(1, "Reading ier.rda requires: python -m pip install rdata\n")
    if args.rda:
        payload = args.rda.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
    matrix = paper_order(rdata.read_rda(BytesIO(payload))["ier"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    print(f"Prepared {args.output} from bridgesampling::ier")


if __name__ == "__main__":
    main()
