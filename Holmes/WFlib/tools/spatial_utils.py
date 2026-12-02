import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

from . import evaluator


def _scratch_memmap(directory, prefix, shape, dtype):
    descriptor, path = tempfile.mkstemp(
        prefix=prefix,
        suffix=".npy",
        dir=directory,
    )
    os.close(descriptor)
    array = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=dtype,
        shape=shape,
    )
    return array, path


def _close_memmap(array):
    if array is None:
        return
    array.flush()
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


def compute_spatial_distribution(
    model,
    loader,
    num_classes,
    device,
    scratch_dir=None,
):
    """Compute class centroids and radii without retaining all embeddings."""
    sample_count = len(loader.dataset)
    scratch_parent = (
        Path(scratch_dir)
        if scratch_dir is not None
        else Path.cwd()
    )
    scratch_parent.mkdir(parents=True, exist_ok=True)
    label_store = None
    distance_store = None
    label_path = None
    distance_path = None

    model.eval()
    try:
        label_store, label_path = _scratch_memmap(
            scratch_parent,
            "spatial-labels-",
            (sample_count,),
            np.int64,
        )
        sums = None
        counts = np.zeros(num_classes, dtype=np.int64)
        cursor = 0
        embedding_dtype = None
        with torch.no_grad():
            for features, labels in loader:
                embeddings = model(features.to(device)).detach().cpu().numpy()
                batch_labels = labels.detach().cpu().numpy().astype(
                    np.int64,
                    copy=False,
                )
                if sums is None:
                    if embeddings.ndim != 2:
                        raise ValueError(
                            "Model embeddings must be two-dimensional"
                        )
                    embedding_dtype = embeddings.dtype
                    sums = np.zeros(
                        (num_classes, embeddings.shape[1]),
                        dtype=embedding_dtype,
                    )
                if np.any(batch_labels < 0) or np.any(
                    batch_labels >= num_classes
                ):
                    raise ValueError("Spatial labels are out of range")
                np.add.at(sums, batch_labels, embeddings)
                counts += np.bincount(
                    batch_labels,
                    minlength=num_classes,
                )
                end = cursor + batch_labels.shape[0]
                label_store[cursor:end] = batch_labels
                cursor = end

        if cursor != sample_count:
            raise ValueError(
                f"Spatial loader yielded {cursor} samples; "
                f"expected {sample_count}"
            )
        if sums is None or np.any(counts == 0):
            raise ValueError("Every class needs at least one spatial sample")
        centroids = (
            sums / counts[:, np.newaxis]
        ).astype(embedding_dtype, copy=False)

        distance_store, distance_path = _scratch_memmap(
            scratch_parent,
            "spatial-distances-",
            (sample_count,),
            embedding_dtype,
        )
        cursor = 0
        with torch.no_grad():
            for features, labels in loader:
                embeddings = model(features.to(device)).detach().cpu().numpy()
                batch_labels = labels.detach().cpu().numpy().astype(
                    np.int64,
                    copy=False,
                )
                similarities = cosine_similarity(embeddings, centroids)
                batch_distances = (
                    1.0
                    - similarities[
                        np.arange(batch_labels.shape[0]),
                        batch_labels,
                    ]
                )
                end = cursor + batch_labels.shape[0]
                distance_store[cursor:end] = batch_distances
                cursor = end

        if cursor != sample_count:
            raise ValueError(
                f"Spatial loader yielded {cursor} samples on pass two; "
                f"expected {sample_count}"
            )
        radii = np.array(
            [
                evaluator.median_absolute_deviation(
                    distance_store[label_store == class_index]
                )
                for class_index in range(num_classes)
            ]
        )

        for first in range(num_classes):
            for second in range(first + 1, num_classes):
                distance = 1.0 - cosine_similarity(
                    centroids[first].reshape(1, -1),
                    centroids[second].reshape(1, -1),
                )[0, 0]
                first_radius = radii[first]
                second_radius = radii[second]
                if distance <= first_radius + second_radius:
                    difference = (
                        first_radius + second_radius - distance
                    )
                    total_radius = first_radius + second_radius
                    radii[first] -= (
                        difference * first_radius / total_radius
                    )
                    radii[second] -= (
                        difference * second_radius / total_radius
                    )
        return centroids, radii
    finally:
        _close_memmap(distance_store)
        _close_memmap(label_store)
        for path in (distance_path, label_path):
            if path is not None and os.path.exists(path):
                os.remove(path)
