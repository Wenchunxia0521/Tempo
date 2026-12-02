from captum import attr
from tqdm import tqdm
import torch
import numpy as np


def _attribute_in_batches(
    attr_model,
    inputs,
    baselines,
    target,
    device,
    input_batch_size=1,
    baseline_batch_size=8,
):
    """Compute DeepLiftShap attributions without expanding all pairs at once."""
    if input_batch_size <= 0:
        raise ValueError("input_batch_size must be greater than zero")
    if baseline_batch_size < 2:
        raise ValueError("baseline_batch_size must be at least two")

    chunk_results = []
    for input_start in range(0, inputs.shape[0], input_batch_size):
        input_chunk = inputs[
            input_start:input_start + input_batch_size
        ].to(device)
        weighted_sum = None
        baseline_count = 0

        for baseline_start in range(0, baselines.shape[0], baseline_batch_size):
            baseline_chunk = baselines[
                baseline_start:baseline_start + baseline_batch_size
            ].to(device)
            current_count = baseline_chunk.shape[0]

            # DeepLiftShap requires a baseline distribution with at least two
            # examples. Duplicating a singleton leaves its mean attribution
            # unchanged; it is still weighted as one original baseline below.
            if current_count == 1:
                baseline_chunk = torch.cat(
                    (baseline_chunk, baseline_chunk),
                    dim=0,
                )

            current_attr = attr_model.attribute(
                input_chunk,
                baseline_chunk,
                target=target,
            ).detach().cpu()
            weighted_attr = current_attr * current_count
            weighted_sum = (
                weighted_attr
                if weighted_sum is None
                else weighted_sum + weighted_attr
            )
            baseline_count += current_count

        chunk_results.append(weighted_sum / baseline_count)

    return torch.cat(chunk_results, dim=0)


def feature_attr(
    model,
    attr_method,
    X,
    y,
    num_classes,
    device="cpu",
    input_batch_size=1,
    baseline_batch_size=8,
):
    """
    Calculate feature attributions for a given model using a specified attribution method.
    
    Args:
    - model: The neural network model to interpret.
    - attr_method: The attribution method to use (e.g., 'DeepLiftShap').
    - X: The input data (features) as a numpy array or torch tensor.
    - y: The labels for the input data.
    - num_classes: The number of distinct classes in the data.
    
    Returns:
    - attr_values: An array of attribution values for each class.
    """
    
    # Set the model to evaluation mode
    model.to(device)
    model.eval()
    
    # Initialize the attribution model based on the chosen method
    if attr_method in ["DeepLiftShap"]:
        attr_model = getattr(attr, attr_method)(model)
    else:
        attr_model = getattr(attr, attr_method)(model.forward)
    
    # Prepare background and test data for each class. Smaller datasets may
    # not have the originally assumed 12 validation samples in every class.
    num_background_samples = 2
    max_test_samples = 10
    bg_traffic = []
    test_traffic = {}
    for web in range(num_classes):
        bg_test_X = X[y == web]
        num_available = bg_test_X.shape[0]
        if num_available <= num_background_samples:
            raise ValueError(
                f"Class {web} has only {num_available} attribution samples; "
                f"at least {num_background_samples + 1} are required."
            )

        num_test_samples = min(
            max_test_samples,
            num_available - num_background_samples,
        )
        bg_traffic.append(bg_test_X[:num_background_samples])
        test_traffic[web] = bg_test_X[
            num_background_samples:num_background_samples + num_test_samples
        ]

    # Concatenate all background traffic into a single tensor
    bg_traffic = torch.concat(bg_traffic, axis=0)

    attr_values = []
    # Iterate over each class to calculate attribution values
    for web in tqdm(range(num_classes)):
        # Calculate attributions for the test samples using the background samples
        if attr_method == "DeepLiftShap":
            attr_result = _attribute_in_batches(
                attr_model,
                test_traffic[web],
                bg_traffic,
                target=web,
                device=device,
                input_batch_size=input_batch_size,
                baseline_batch_size=baseline_batch_size,
            )
        else:
            attr_result = attr_model.attribute(
                test_traffic[web].to(device),
                bg_traffic.to(device),
                target=web,
            )
        # Aggregate the attribution results
        attr_result = attr_result.detach().cpu().numpy()
        # Aggregate samples and feature channels while retaining the temporal
        # axis. This also works when a class has fewer than ten test samples.
        aggregate_axes = tuple(range(attr_result.ndim - 1))
        attr_result = attr_result.sum(axis=aggregate_axes)
        attr_values.append(attr_result)
    
    attr_values = np.array(attr_values)
    return attr_values  # Return the attribution values
