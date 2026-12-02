import numpy as np
import torch
import os
import json
import torch.nn.functional as F
from pytorch_metric_learning import miners, losses
from sklearn.metrics.pairwise import cosine_similarity
from .evaluator import measurement


def knn_monitor(net, device, memory_data_loader, test_data_loader, num_classes, k=200, t=0.1):
    """
    Perform k-Nearest Neighbors (kNN) monitoring.

    Parameters:
    net (nn.Module): The neural network model.
    device (torch.device): The device to run the computations on.
    memory_data_loader (DataLoader): DataLoader for the memory bank.
    test_data_loader (DataLoader): DataLoader for the test data.
    num_classes (int): Number of classes.
    k (int): Number of nearest neighbors to use.
    t (float): Temperature parameter for scaling.

    Returns:
    tuple: True labels and predicted labels.
    """
    net.eval()
    total_num = 0
    feature_bank, feature_labels = [], []
    y_pred = []
    y_true = []
    
    with torch.no_grad():
        # Generate feature bank
        for data, target in memory_data_loader:
            feature = net(data.to(device))
            feature = F.normalize(feature, dim=1)
            feature_bank.append(feature.cpu())
            feature_labels.append(target.cpu())

        if not feature_bank:
            raise ValueError("The kNN memory loader is empty")
        feature_bank = torch.cat(
            feature_bank,
            dim=0,
        ).contiguous()
        feature_labels = torch.cat(
            feature_labels,
            dim=0,
        ).contiguous()

        # Loop through test data to predict the label by weighted kNN search
        for data, target in test_data_loader:
            data, target = data.to(device), target.to(device)
            feature = net(data)
            feature = F.normalize(feature, dim=1)
            pred_labels = knn_predict_chunked(
                feature,
                feature_bank,
                feature_labels,
                num_classes,
                k,
                t,
            )
            total_num += data.size(0)
            y_pred.append(pred_labels[:, 0].cpu().numpy())
            y_true.append(target.cpu().numpy())
    
    y_true = np.concatenate(y_true).flatten()
    y_pred = np.concatenate(y_pred).flatten()
    
    return y_true, y_pred

def knn_predict(feature, feature_bank, feature_labels, classes, knn_k, knn_t):
    """
    Predict labels using k-Nearest Neighbors (kNN) with cosine similarity.

    Parameters:
    feature (Tensor): Feature tensor.
    feature_bank (Tensor): Feature bank tensor.
    feature_labels (Tensor): Labels corresponding to the feature bank.
    classes (int): Number of classes.
    knn_k (int): Number of nearest neighbors to use.
    knn_t (float): Temperature parameter for scaling.

    Returns:
    Tensor: Predicted labels.
    """
    sim_matrix = torch.mm(feature, feature_bank)
    sim_weight, sim_indices = sim_matrix.topk(k=knn_k, dim=-1)
    sim_labels = torch.gather(feature_labels.expand(feature.size(0), -1), dim=-1, index=sim_indices)
    sim_weight = (sim_weight / knn_t).exp()

    one_hot_label = torch.zeros(feature.size(0) * knn_k, classes, device=sim_labels.device)
    one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
    pred_scores = torch.sum(one_hot_label.view(feature.size(0), -1, classes) * sim_weight.unsqueeze(dim=-1), dim=1)
    pred_labels = pred_scores.argsort(dim=-1, descending=True)
    
    return pred_labels


def knn_predict_chunked(
    feature,
    feature_bank,
    feature_labels,
    classes,
    knn_k,
    knn_t,
    bank_chunk_size=4096,
):
    """Weighted kNN without moving the complete feature bank to the device."""
    if feature_bank.ndim != 2:
        raise ValueError("feature_bank must be row-major and two-dimensional")
    if feature_bank.shape[0] == 0:
        raise ValueError("feature_bank must not be empty")
    if feature_labels.shape[0] != feature_bank.shape[0]:
        raise ValueError("feature_bank and feature_labels must have equal rows")
    if bank_chunk_size <= 0:
        raise ValueError("bank_chunk_size must be greater than zero")
    if knn_k <= 0:
        raise ValueError("knn_k must be greater than zero")

    effective_k = min(knn_k, feature_bank.shape[0])
    candidate_scores = None
    candidate_labels = None
    for start in range(0, feature_bank.shape[0], bank_chunk_size):
        end = min(start + bank_chunk_size, feature_bank.shape[0])
        bank_chunk = feature_bank[start:end].to(feature.device)
        label_chunk = feature_labels[start:end].to(feature.device)
        similarities = torch.mm(feature, bank_chunk.t())
        chunk_k = min(effective_k, end - start)
        chunk_scores, chunk_indices = similarities.topk(
            k=chunk_k,
            dim=-1,
        )
        chunk_labels = torch.gather(
            label_chunk.expand(feature.size(0), -1),
            dim=-1,
            index=chunk_indices,
        )

        if candidate_scores is None:
            candidate_scores = chunk_scores
            candidate_labels = chunk_labels
        else:
            merged_scores = torch.cat(
                (candidate_scores, chunk_scores),
                dim=1,
            )
            merged_labels = torch.cat(
                (candidate_labels, chunk_labels),
                dim=1,
            )
            retained = min(effective_k, merged_scores.shape[1])
            candidate_scores, retained_indices = merged_scores.topk(
                k=retained,
                dim=-1,
            )
            candidate_labels = torch.gather(
                merged_labels,
                dim=-1,
                index=retained_indices,
            )

    similarity_weights = (candidate_scores / knn_t).exp()
    one_hot = torch.zeros(
        feature.size(0) * effective_k,
        classes,
        device=feature.device,
    )
    one_hot = one_hot.scatter(
        dim=-1,
        index=candidate_labels.reshape(-1, 1),
        value=1.0,
    )
    scores = torch.sum(
        one_hot.view(feature.size(0), effective_k, classes)
        * similarity_weights.unsqueeze(dim=-1),
        dim=1,
    )
    return scores.argsort(dim=-1, descending=True)

def fast_count_burst(arr):
    """
    Count bursts of continuous values in an array.

    Parameters:
    arr (ndarray): Input array.

    Returns:
    ndarray: Length of bursts.
    """
    diff = np.diff(arr)
    change_indices = np.nonzero(diff)[0]
    segment_starts = np.insert(change_indices + 1, 0, 0)
    segment_ends = np.append(change_indices, len(arr) - 1)
    segment_lengths = segment_ends - segment_starts + 1
    segment_signs = np.sign(arr[segment_starts])
    adjusted_lengths = segment_lengths * segment_signs
    
    return adjusted_lengths

def model_train(
    model,
    optimizer,
    train_iter,
    valid_iter,
    loss_name,
    save_metric,
    eval_metrics,
    train_epochs,
    out_file,
    num_classes,
    num_tabs,
    device,
    lradj
):
    if loss_name in ["CrossEntropyLoss", "BCEWithLogitsLoss", "MultiLabelSoftMarginLoss"]:
        criterion = getattr(torch.nn, loss_name)()
    elif loss_name == "TripletMarginLoss":
        criterion = losses.TripletMarginLoss(margin=0.1)
        miner = miners.TripletMarginMiner(margin=0.1, type_of_triplets="semihard")
    elif loss_name == "SupConLoss":
        criterion = losses.SupConLoss(temperature=0.1)
    elif loss_name == "MultiCrossEntropyLoss":
        criterion = torch.nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Loss function {loss_name} is not matched.")

    if lradj != "None":
        scheduler = getattr(torch.optim.lr_scheduler, lradj)(optimizer, step_size=30, gamma=0.74)
    
    assert save_metric in eval_metrics, f"save_metric {save_metric} should be included in {eval_metrics}"
    metric_best_value = 0
    best_epoch = 0

    for epoch in range(train_epochs):
        model.train()
        sum_loss = 0
        sum_count = 0
        
        for index, cur_data in enumerate(train_iter):
            cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
            optimizer.zero_grad()
            outs = model(cur_X)

            if loss_name == "TripletMarginLoss":
                hard_pairs = miner(outs, cur_y)
                loss = criterion(outs, cur_y, hard_pairs)
            elif loss_name == "SupConLoss":
                loss = criterion(outs, cur_y)
            elif loss_name == "MultiCrossEntropyLoss":
                loss = 0
                cur_indices = torch.nonzero(cur_y)
                cur_indices = cur_indices[:,1].view(-1, num_tabs)
                for ct in range(num_tabs):
                    loss_ct = criterion(outs[:, ct], cur_indices[:, ct])
                    loss = loss + loss_ct
            else:
                loss = criterion(outs, cur_y)
            
            loss.backward()
            optimizer.step()
            sum_loss += loss.data.cpu().numpy() * outs.shape[0]
            sum_count += outs.shape[0]

        train_loss = round(sum_loss / sum_count, 3)
        print(f"epoch {epoch}: train_loss = {train_loss}")

        if loss_name in ["TripletMarginLoss", "SupConLoss"]:
            valid_true, valid_pred = knn_monitor(model, device, train_iter, valid_iter, num_classes, 10)
        else:
            with torch.no_grad():
                model.eval()
                sum_loss = 0
                sum_count = 0
                valid_pred = []
                valid_true = []

                for index, cur_data in enumerate(valid_iter):
                    cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                    outs = model(cur_X)
                    
                    if loss_name in ["BCEWithLogitsLoss", "MultiLabelSoftMarginLoss"]:
                        cur_pred = torch.sigmoid(outs)
                    elif loss_name == "CrossEntropyLoss":
                        cur_pred = torch.argsort(outs, dim=1, descending=True)[:,0]
                    elif loss_name == "MultiCrossEntropyLoss":
                        cur_indices = torch.argmax(outs, dim=-1).cpu()
                        cur_pred = torch.zeros((cur_indices.shape[0], num_classes))
                        for cur_tab in range(cur_indices.shape[1]):
                            row_indices = torch.arange(cur_pred.shape[0])
                            cur_pred[row_indices,cur_indices[:,cur_tab]] += 1
                    else:
                        raise ValueError(f"Loss function {loss_name} is not matched.")

                    valid_pred.append(cur_pred.cpu().numpy())
                    valid_true.append(cur_y.cpu().numpy())
                
                valid_pred = np.concatenate(valid_pred)
                valid_true = np.concatenate(valid_true)
        
        valid_result = measurement(valid_true, valid_pred, eval_metrics, num_tabs)
        print(f"{epoch}: {valid_result}")
        
        if valid_result[save_metric] > metric_best_value:
            metric_best_value = valid_result[save_metric]
            best_epoch = epoch
            torch.save(model.state_dict(), out_file)
        print(f"best epoch {best_epoch}: {save_metric}={metric_best_value}")
        if lradj != "None":
            scheduler.step()

def model_eval(
        model, 
        test_iter, 
        valid_iter, 
        eval_method, 
        eval_metrics, 
        out_file, 
        num_classes, 
        ckp_path, 
        scenario,
        num_tabs,
        device
    ):
    if eval_method == "common":
        with torch.no_grad():
            model.eval()
            y_pred = []
            y_true = []

            for index, cur_data in enumerate(test_iter):
                cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                outs = model(cur_X)
                if num_tabs == 1:
                    cur_pred = torch.argsort(outs, dim=1, descending=True)[:,0]
                else:
                    if len(outs.shape) <= 2:
                        cur_pred = torch.sigmoid(outs)
                    else:
                        cur_indices = torch.argmax(outs, dim=-1).cpu()
                        cur_pred = torch.zeros((cur_indices.shape[0], num_classes))
                        for cur_tab in range(cur_indices.shape[1]):
                            row_indices = torch.arange(cur_pred.shape[0])
                            cur_pred[row_indices,cur_indices[:,cur_tab]] += 1

                y_pred.append(cur_pred.cpu().numpy())
                y_true.append(cur_y.cpu().numpy())

            y_pred = np.concatenate(y_pred)
            y_true = np.concatenate(y_true)
    elif eval_method == "kNN":
        y_true, y_pred = knn_monitor(model, device, valid_iter, test_iter, num_classes, 10)
    elif eval_method == "Holmes":
        open_threshold = 1e-2
        spatial_dist_file = os.path.join(ckp_path, "spatial_distribution.npz")
        assert os.path.exists(spatial_dist_file), f"{spatial_dist_file} does not exist, please run spatial_analysis.py first"
        spatial_data = np.load(spatial_dist_file)
        webs_centroid = spatial_data["centroid"]
        webs_radius = spatial_data["radius"]

        with torch.no_grad():
            model.eval()
            y_pred = []
            y_true = []

            for index, cur_data in enumerate(test_iter):
                cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                embs = model(cur_X).cpu().numpy()
                cur_y = cur_y.cpu().numpy()

                all_sims = 1 - cosine_similarity(embs, webs_centroid)
                all_sims -= webs_radius
                outs = np.argmin(all_sims, axis=1)

                if scenario == "Open-world":
                    outs_d = np.min(all_sims, axis=1)
                    open_indices = np.where(outs_d > open_threshold)[0]
                    outs[open_indices] = num_classes - 1

                y_pred.append(outs)
                y_true.append(cur_y)
            y_pred = np.concatenate(y_pred).flatten()
            y_true = np.concatenate(y_true).flatten()
    else:
        raise ValueError(f"Evaluation method {eval_method} is not matched.")
    
    result = measurement(y_true, y_pred, eval_metrics, num_tabs)
    print(result)

    with open(out_file, "w") as fp:
        json.dump(result, fp, indent=4)

