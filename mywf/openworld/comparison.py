"""Strict aggregation of frozen open-world checkpoint results."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from mywf.data import PACKET_CHECKPOINTS
from mywf.utils import atomic_output_directory, write_json


OUTPUT_FIELDS = (
    "model",
    "step_index",
    "checkpoint_packets",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "known_classification_accuracy",
    "known_wrong_classification_rate",
    "known_false_reject_rate",
    "unknown_recall",
    "unknown_false_accept_rate",
    "r_precision",
)
METRIC_FIELDS = OUTPUT_FIELDS[3:]
FINGERPRINT_FIELDS = (
    "source_sha256",
    "split_fingerprint",
    "test_row_fingerprint",
)


def _load_result(directory: str | Path) -> tuple[list[dict[str, object]], dict]:
    root = Path(directory)
    csv_path = root / "fixed_packet_metrics.csv"
    contract_path = root / "run_contract.json"
    if not csv_path.is_file() or not contract_path.is_file():
        raise FileNotFoundError(
            f"result directory lacks metrics or contract: {root}"
        )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("status") != "complete":
        raise ValueError(f"result is not complete: {root}")
    model = contract.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError(f"result contract has no model name: {root}")
    for field in FINGERPRINT_FIELDS:
        if not isinstance(contract.get(field), str) or not contract[field]:
            raise ValueError(f"result lacks {field} fingerprint: {root}")
    if tuple(contract.get("checkpoints", ())) != tuple(PACKET_CHECKPOINTS):
        raise ValueError(f"contract does not contain exact nine checkpoints: {root}")

    with csv_path.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) != len(PACKET_CHECKPOINTS):
        raise ValueError(f"metrics must contain exact nine checkpoints: {root}")
    rows: list[dict[str, object]] = []
    for step, (source, checkpoint) in enumerate(
        zip(source_rows, PACKET_CHECKPOINTS)
    ):
        required = {
            "step_index",
            "checkpoint_packets",
            *METRIC_FIELDS,
        }
        if not required.issubset(source):
            raise ValueError(f"metrics are missing required columns: {root}")
        if int(source["step_index"]) != step or int(
            source["checkpoint_packets"]
        ) != int(checkpoint):
            raise ValueError(f"metrics do not contain exact nine checkpoints: {root}")
        metrics = {field: float(source[field]) for field in METRIC_FIELDS}
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in metrics.values()
        ):
            raise ValueError(f"metrics contain an invalid value: {root}")
        rows.append(
            {
                "model": model,
                "step_index": step,
                "checkpoint_packets": int(checkpoint),
                **metrics,
            }
        )
    return rows, contract


def compare_openworld_results(
    ours_dir: str | Path,
    baseline_dirs: list[str | Path],
    holmes_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Combine results only when their complete-flow contracts are identical."""
    if not baseline_dirs:
        raise ValueError("at least one baseline result is required")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    inputs = [ours_dir, *baseline_dirs, holmes_dir]
    loaded = [_load_result(path) for path in inputs]
    rows = [row for result_rows, _ in loaded for row in result_rows]
    contracts = [contract for _, contract in loaded]
    model_names = [contract["model"] for contract in contracts]
    if len(model_names) != len(set(model_names)):
        raise ValueError("comparison model names must be unique")

    reference = {
        field: contracts[0][field] for field in FINGERPRINT_FIELDS
    }
    for contract in contracts[1:]:
        for field, expected in reference.items():
            if contract[field] != expected:
                raise ValueError(
                    f"{field} fingerprint mismatch for {contract['model']}"
                )
    base_ratio = contracts[0].get("r_precision_base_ratio")
    if not isinstance(base_ratio, (int, float)):
        raise ValueError("result lacks r-precision base ratio")
    for contract in contracts[1:]:
        if contract.get("r_precision_base_ratio") != base_ratio:
            raise ValueError(
                "r-precision base ratio mismatch for "
                f"{contract['model']}"
            )

    with atomic_output_directory(destination) as staging:
        with (staging / "checkpoint_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        write_json(
            staging / "checkpoint_comparison.json",
            {
                "models": model_names,
                "checkpoints": list(PACKET_CHECKPOINTS),
                "rows": rows,
            },
        )
        write_json(
            staging / "comparison_contract.json",
            {
                "status": "complete",
                "models": model_names,
                "input_directories": [
                    str(Path(path).resolve()) for path in inputs
                ],
                "checkpoints": list(PACKET_CHECKPOINTS),
                "r_precision_base_ratio": float(base_ratio),
                **reference,
            },
        )
    return destination
