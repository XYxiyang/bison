"""Combine the shared response and the molecular effect into expression predictions."""

import argparse
from pathlib import Path

import numpy as np


def compose_predictions(dataset, shared, molecular, output, alpha=0.25):
    views = sorted(path.parent for path in shared.glob("*/rows.npy"))
    if not views:
        raise FileNotFoundError(f"No shared predictions found in {shared}")
    for shared_view in views:
        view = shared_view.name
        molecular_view = molecular / view
        rows = np.load(shared_view / "rows.npy")
        genes = np.load(shared_view / "query_local.npy")
        conditions = np.load(shared_view / "cond_of_row.npy")
        for filename, expected in (
            ("rows.npy", rows),
            ("query_local.npy", genes),
            ("cond_of_row.npy", conditions),
        ):
            if not np.array_equal(expected, np.load(molecular_view / filename)):
                raise ValueError(f"Prediction layouts differ for {view}: {filename}")
        reference = np.load(shared_view / "reference_eb.npy")
        shared_response = np.load(shared_view / "residual_vehicle.npy")[conditions]
        molecular_response = np.load(molecular_view / "residual_molecule.npy")[conditions]
        molecular_reference = np.load(molecular_view / "residual_vehicle.npy")[conditions]
        prediction = np.maximum(
            reference + shared_response + alpha * (molecular_response - molecular_reference),
            0.0,
        )
        output_view = output / dataset / view
        output_view.mkdir(parents=True, exist_ok=True)
        np.save(output_view / f"{dataset}_rows.npy", rows)
        np.save(output_view / f"{dataset}_query_local.npy", genes)
        np.save(output_view / f"{dataset}_predictions.npy", prediction.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--molecular", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.25)
    args = parser.parse_args()
    compose_predictions(args.dataset, args.shared, args.molecular, args.output, args.alpha)


if __name__ == "__main__":
    main()
