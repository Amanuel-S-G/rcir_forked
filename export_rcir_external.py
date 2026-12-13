#!/usr/bin/env python3
"""Export RCIR BTL, MCD, or Deep-Ensemble features for an external VPR dataset.

Expected dataset layout::

    DATASET_ROOT/
    ├── ground_truth.npy
    └── images/test/
        ├── database/
        └── queries/

The uncertainty computations follow the released RCIR implementation:

* BTL: the model's learned scalar variance.
* MCD: mean and sample variance from repeated stochastic forward passes.
* Ensemble: mean and population variance across five independent triplet models.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets.pitts import input_transform
from networks.network import Model


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EMBEDDING_DIM = 2048
ENSEMBLE_SIZE = 5
METHOD_SETTINGS = {"btl": ("btl", 1), "mcd": ("mcd", EMBEDDING_DIM), "ensemble": ("triplet", 1)}


class ImagePathDataset(Dataset):
    def __init__(self, paths: Sequence[Path], image_size: tuple[int, int]) -> None:
        self.paths = list(paths)
        self.transform = input_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute external-dataset features for an RCIR uncertainty method."
    )
    parser.add_argument(
        "--method",
        choices=tuple(METHOD_SETTINGS),
        required=True,
        help="RCIR uncertainty estimator to export.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset containing images/test/{database,queries} and ground_truth.npy.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="One BTL/MCD checkpoint or five independent triplet checkpoints for ensemble.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("precomputed_rcir"),
        help="Root output directory (default: ./precomputed_rcir).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument(
        "--mcd-passes",
        type=int,
        default=20,
        help="Number of stochastic MCD forward passes (default matches RCIR: 20).",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=1000,
        help="Number of ranked references to save; 0 means the entire database.",
    )
    parser.add_argument("--query-chunk-size", type=int, default=512)
    parser.add_argument(
        "--retrieval-device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing files in this dataset output directory.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Exit successfully when a complete output package already exists.",
    )
    return parser.parse_args()


def find_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    paths = sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.relative_to(directory).as_posix(),
    )
    if not paths:
        raise RuntimeError(f"No supported images found in: {directory}")
    return paths


def load_npy_pickle_compat(path: Path) -> np.ndarray:
    """Load trusted object arrays saved by either NumPy 1.x or NumPy 2.x.

    NumPy 2.x object-array pickles refer to ``numpy._core``. NumPy 1.x uses
    ``numpy.core`` instead, so expose narrow aliases only when that exact
    compatibility error occurs.
    """
    try:
        return np.load(path, allow_pickle=True)
    except ModuleNotFoundError as error:
        if error.name is None or not error.name.startswith("numpy._core"):
            raise

        import numpy.core as numpy_core

        sys.modules.setdefault("numpy._core", numpy_core)
        for module_name in ("multiarray", "numeric", "_multiarray_umath"):
            module = getattr(numpy_core, module_name, None)
            if module is not None:
                sys.modules.setdefault(f"numpy._core.{module_name}", module)
        return np.load(path, allow_pickle=True)


def load_and_validate_ground_truth(path: Path, num_queries: int, num_database: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file does not exist: {path}")

    ground_truth = load_npy_pickle_compat(path)
    if ground_truth.ndim != 2 or ground_truth.shape[1] != 2:
        raise ValueError(
            f"Expected ground_truth.npy with shape (N, 2), got {ground_truth.shape}."
        )
    if len(ground_truth) != num_queries:
        raise ValueError(
            f"Ground-truth rows ({len(ground_truth)}) do not match queries ({num_queries})."
        )

    query_ids = np.asarray(ground_truth[:, 0], dtype=np.int64)
    expected_ids = np.arange(num_queries, dtype=np.int64)
    if not np.array_equal(np.sort(query_ids), expected_ids):
        raise ValueError("Ground-truth query IDs must contain every index 0..N_queries-1 exactly once.")

    # Store rows in query-index order, irrespective of their order in the source file.
    ground_truth = ground_truth[np.argsort(query_ids)]
    for query_index, positives_raw in enumerate(ground_truth[:, 1]):
        positives = np.asarray(positives_raw, dtype=np.int64).reshape(-1)
        if positives.size == 0:
            raise ValueError(f"Query {query_index} has no ground-truth positives.")
        if positives.min() < 0 or positives.max() >= num_database:
            raise ValueError(
                f"Query {query_index} contains a database index outside [0, {num_database - 1}]."
            )
        ground_truth[query_index, 0] = query_index
        ground_truth[query_index, 1] = np.unique(positives)
    return ground_truth


def checkpoint_network_state(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    network_state = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith("model.")
    }
    if not network_state:
        network_state = state
    return network_state


def extract_model_outputs(
    model: Model,
    paths: Sequence[Path],
    device: torch.device,
    batch_size: int,
    workers: int,
    image_size: tuple[int, int],
    label: str,
    method: str,
    mcd_passes: int,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = ImagePathDataset(paths, image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    sigma_dim = 1 if method == "btl" else EMBEDDING_DIM
    descriptors = np.empty((len(dataset), EMBEDDING_DIM), dtype=np.float32)
    variances = np.empty((len(dataset), sigma_dim), dtype=np.float32)
    offset = 0
    with torch.inference_mode():
        for images in tqdm(loader, desc=label, unit="batch"):
            images = images.to(device, non_blocking=True)
            if method == "mcd":
                stochastic_mu = torch.stack([model(images)[0] for _ in range(mcd_passes)])
                mu = stochastic_mu.mean(dim=0)
                # torch.var's default correction=1 matches the released RCIR code.
                sigma = stochastic_mu.var(dim=0)
            else:
                mu, sigma = model(images)
            mu_batch = mu.detach().cpu().numpy().astype(np.float32, copy=False)
            sigma_batch = sigma.detach().cpu().numpy().astype(np.float32, copy=False)
            descriptors[offset : offset + len(mu_batch)] = mu_batch
            variances[offset : offset + len(mu_batch)] = sigma_batch
            offset += len(mu_batch)
    if offset != len(dataset):
        raise RuntimeError(f"Extracted {offset} descriptors for {len(dataset)} images.")
    return descriptors, variances


def update_moments(
    mean: np.ndarray | None,
    m2: np.ndarray | None,
    values: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if mean is None or m2 is None:
        return values.copy(), np.zeros_like(values)
    delta = values - mean
    mean += delta / count
    m2 += delta * (values - mean)
    return mean, m2


def make_faiss_index(db_mu: np.ndarray, device_choice: str):
    cpu_index = faiss.IndexFlatL2(db_mu.shape[1])
    use_gpu = device_choice == "gpu" or (
        device_choice == "auto"
        and torch.cuda.is_available()
        and hasattr(faiss, "StandardGpuResources")
    )
    resources = None
    if use_gpu:
        resources = faiss.StandardGpuResources()
        config = faiss.GpuIndexFlatConfig()
        config.device = 0
        index = faiss.GpuIndexFlatL2(resources, db_mu.shape[1], config)
    else:
        index = cpu_index
    index.add(np.ascontiguousarray(db_mu, dtype=np.float32))
    return index, resources, "gpu" if use_gpu else "cpu"


def retrieve_and_save(
    q_mu: np.ndarray,
    db_mu: np.ndarray,
    output_dir: Path,
    num_neighbors: int,
    chunk_size: int,
    device_choice: str,
) -> tuple[Path, Path, int, str]:
    k = len(db_mu) if num_neighbors == 0 else min(num_neighbors, len(db_mu))
    if k < 1:
        raise ValueError("num-neighbors must be non-negative and the database must be non-empty.")

    index, resources, actual_device = make_faiss_index(db_mu, device_choice)
    dists_path = output_dir / "dists.npy"
    preds_path = output_dir / "preds.npy"
    dists_out = np.lib.format.open_memmap(
        dists_path, mode="w+", dtype=np.float32, shape=(len(q_mu), k)
    )
    preds_out = np.lib.format.open_memmap(
        preds_path, mode="w+", dtype=np.int64, shape=(len(q_mu), k)
    )

    for start in tqdm(range(0, len(q_mu), chunk_size), desc="FAISS retrieval", unit="chunk"):
        stop = min(start + chunk_size, len(q_mu))
        distances, predictions = index.search(
            np.ascontiguousarray(q_mu[start:stop], dtype=np.float32), k
        )
        dists_out[start:stop] = distances
        preds_out[start:stop] = predictions
    dists_out.flush()
    preds_out.flush()
    del dists_out, preds_out, index, resources
    return dists_path, preds_path, k, actual_device


def recall_at_k(preds_path: Path, ground_truth: np.ndarray, values: Sequence[int]) -> dict[str, float]:
    predictions = np.load(preds_path, mmap_mode="r")
    results: dict[str, float] = {}
    for k in values:
        if k > predictions.shape[1]:
            continue
        hits = sum(
            np.intersect1d(predictions[i, :k], ground_truth[i, 1], assume_unique=False).size > 0
            for i in range(len(ground_truth))
        )
        results[f"recall@{k}"] = hits / len(ground_truth)
    return results


def ensure_output_is_safe(output_dir: Path, overwrite: bool, skip_existing: bool) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    managed_names = {
        "q_mu.npy", "db_mu.npy", "q_sigma.npy", "db_sigma.npy",
        "q_uncertainty.npy", "db_uncertainty.npy", "preds.npy", "dists.npy",
        "ground_truth.npy", "query_paths.npy", "database_paths.npy", "metadata.json",
    }
    existing = {path.name for path in output_dir.iterdir() if path.name in managed_names}
    if existing == managed_names and skip_existing:
        print(f"Complete output already exists; skipping: {output_dir}")
        return False
    if existing and not overwrite:
        raise FileExistsError(
            f"Output contains {len(existing)}/{len(managed_names)} managed files: {output_dir}. "
            "Use --overwrite to replace them, or --skip-existing for a complete package."
        )
    return True


def main() -> None:
    args = parse_args()
    expected_checkpoints = ENSEMBLE_SIZE if args.method == "ensemble" else 1
    if len(args.checkpoints) != expected_checkpoints:
        raise ValueError(
            f"Method {args.method!r} expects {expected_checkpoints} checkpoint(s), "
            f"got {len(args.checkpoints)}."
        )
    checkpoints = [path.expanduser().resolve() for path in args.checkpoints]
    if len(set(checkpoints)) != expected_checkpoints:
        raise ValueError("Every supplied checkpoint path must be different.")
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if args.batch_size < 1 or args.workers < 0 or args.query_chunk_size < 1:
        raise ValueError("batch-size and query-chunk-size must be positive; workers cannot be negative.")
    if args.num_neighbors < 0:
        raise ValueError("num-neighbors cannot be negative.")
    if args.mcd_passes < 2:
        raise ValueError("mcd-passes must be at least 2.")

    dataset_root = args.dataset_root.expanduser().resolve()
    database_dir = dataset_root / "images" / "test" / "database"
    queries_dir = dataset_root / "images" / "test" / "queries"
    database_paths = find_images(database_dir)
    query_paths = find_images(queries_dir)
    ground_truth = load_and_validate_ground_truth(
        dataset_root / "ground_truth.npy", len(query_paths), len(database_paths)
    )

    output_dir = args.output_root.expanduser().resolve() / dataset_root.name / args.method
    if not ensure_output_is_safe(output_dir, args.overwrite, args.skip_existing):
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for practical RCIR ensemble feature extraction.")
    torch.set_float32_matmul_precision("high")

    setting, sigma_dim = METHOD_SETTINGS[args.method]
    model = Model(
        setting=setting,
        mu_dim=EMBEDDING_DIM,
        sigma_dim=sigma_dim,
        dropout_rate=0.1,
    ).to(device)
    model.eval()

    print(f"Dataset: {dataset_root.name}")
    print(f"Method: {args.method}")
    print(f"Queries: {len(query_paths)}")
    print(f"Database: {len(database_paths)}")
    print(f"Output: {output_dir}")

    if args.method == "ensemble":
        q_mean = q_m2 = db_mean = db_m2 = None
        for member_index, checkpoint in enumerate(checkpoints, start=1):
            print(f"Loading ensemble member {member_index}/{ENSEMBLE_SIZE}: {checkpoint}")
            model.load_state_dict(checkpoint_network_state(checkpoint), strict=True)
            model.eval()
            db_member, _ = extract_model_outputs(
                model, database_paths, device, args.batch_size, args.workers,
                (args.height, args.width), f"member {member_index}: database",
                args.method, args.mcd_passes,
            )
            q_member, _ = extract_model_outputs(
                model, query_paths, device, args.batch_size, args.workers,
                (args.height, args.width), f"member {member_index}: queries",
                args.method, args.mcd_passes,
            )
            db_mean, db_m2 = update_moments(db_mean, db_m2, db_member, member_index)
            q_mean, q_m2 = update_moments(q_mean, q_m2, q_member, member_index)
            del db_member, q_member

        assert q_mean is not None and q_m2 is not None
        assert db_mean is not None and db_m2 is not None
        q_mu = q_mean.astype(np.float32, copy=False)
        db_mu = db_mean.astype(np.float32, copy=False)
        q_sigma = np.maximum(q_m2 / ENSEMBLE_SIZE, 0).astype(np.float32, copy=False)
        db_sigma = np.maximum(db_m2 / ENSEMBLE_SIZE, 0).astype(np.float32, copy=False)
        variance_definition = "population variance across five independent triplet models (ddof=0)"
    else:
        checkpoint = checkpoints[0]
        print(f"Loading {args.method.upper()} checkpoint: {checkpoint}")
        model.load_state_dict(checkpoint_network_state(checkpoint), strict=True)
        model.eval()
        db_mu, db_sigma = extract_model_outputs(
            model, database_paths, device, args.batch_size, args.workers,
            (args.height, args.width), f"{args.method}: database",
            args.method, args.mcd_passes,
        )
        q_mu, q_sigma = extract_model_outputs(
            model, query_paths, device, args.batch_size, args.workers,
            (args.height, args.width), f"{args.method}: queries",
            args.method, args.mcd_passes,
        )
        variance_definition = (
            "learned scalar BTL variance"
            if args.method == "btl"
            else f"sample variance across {args.mcd_passes} stochastic passes (ddof=1)"
        )

    q_uncertainty = (
        q_sigma if q_sigma.shape[1] == 1
        else q_sigma.mean(axis=1, keepdims=True, dtype=np.float32)
    )
    db_uncertainty = (
        db_sigma if db_sigma.shape[1] == 1
        else db_sigma.mean(axis=1, keepdims=True, dtype=np.float32)
    )

    np.save(output_dir / "q_mu.npy", q_mu)
    np.save(output_dir / "db_mu.npy", db_mu)
    np.save(output_dir / "q_sigma.npy", q_sigma)
    np.save(output_dir / "db_sigma.npy", db_sigma)
    np.save(output_dir / "q_uncertainty.npy", q_uncertainty)
    np.save(output_dir / "db_uncertainty.npy", db_uncertainty)
    np.save(output_dir / "ground_truth.npy", ground_truth, allow_pickle=True)
    np.save(
        output_dir / "query_paths.npy",
        np.asarray([path.relative_to(dataset_root).as_posix() for path in query_paths]),
    )
    np.save(
        output_dir / "database_paths.npy",
        np.asarray([path.relative_to(dataset_root).as_posix() for path in database_paths]),
    )

    dists_path, preds_path, saved_k, retrieval_device = retrieve_and_save(
        q_mu, db_mu, output_dir, args.num_neighbors, args.query_chunk_size,
        args.retrieval_device,
    )
    recalls = recall_at_k(preds_path, ground_truth, (1, 5, 10, 20, 50))

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_root.name,
        "dataset_root": str(dataset_root),
        "method": args.method,
        "ensemble_size": ENSEMBLE_SIZE if args.method == "ensemble" else None,
        "mcd_passes": args.mcd_passes if args.method == "mcd" else None,
        "checkpoints": [str(path) for path in checkpoints],
        "num_queries": len(query_paths),
        "num_database": len(database_paths),
        "embedding_dim": EMBEDDING_DIM,
        "q_mu_shape": list(q_mu.shape),
        "db_mu_shape": list(db_mu.shape),
        "q_sigma_shape": list(q_sigma.shape),
        "db_sigma_shape": list(db_sigma.shape),
        "variance_definition": variance_definition,
        "scalar_uncertainty_reduction": (
            "identity" if q_sigma.shape[1] == 1 else "mean across descriptor dimensions"
        ),
        "distance": "FAISS squared L2 on exported descriptors without additional normalization",
        "saved_neighbors": saved_k,
        "retrieval_device": retrieval_device,
        "image_size": [args.height, args.width],
        "image_order": "lexicographic relative-path order",
        "recall": recalls,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")

    print("Saved:")
    for name in (
        "q_mu.npy", "db_mu.npy", "q_sigma.npy", "db_sigma.npy",
        "q_uncertainty.npy", "db_uncertainty.npy", preds_path.name,
        dists_path.name, "ground_truth.npy", "query_paths.npy",
        "database_paths.npy", "metadata.json",
    ):
        print(f"  {output_dir / name}")
    print("Retrieval sanity check:", recalls)


if __name__ == "__main__":
    main()
