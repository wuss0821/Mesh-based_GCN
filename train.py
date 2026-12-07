"""Train and evaluate full-grid multi-step graph models."""
import argparse
import json
from dataclasses import asdict
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config
from dataset import prepare_train_val_test_dataloaders
from model import GNN, get_total_input_dim, load_gnn_state_dict_compat


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Train a horizon-specific multi-step TCN/GRU/LSTM-GCN model."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[1, 3, 12],
        default=Config().forward_time,
        help="Set forward_time, future_wind_steps, and output_horizon together.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, cuda:0, ...",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Run directory; defaults to runs/<model>_<horizon>h_multistep.",
    )
    parser.add_argument("--model", choices=["temporal_conv_gcn", "tcn_gcn", "gru_gcn", "lstm_gcn"], default=Config().model_name)
    return parser.parse_args()


def _load_state_dict_compat(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _expand_threshold_like(y: torch.Tensor, threshold):
    """Broadcast scalar or node-wise thresholds to single-step [nodes] or multi-step [nodes, horizon] targets."""
    if isinstance(threshold, (float, int)):
        return torch.full_like(y, float(threshold))

    if not torch.is_tensor(threshold):
        threshold = torch.tensor(threshold, dtype=y.dtype, device=y.device)
    else:
        threshold = threshold.to(device=y.device, dtype=y.dtype)

    if threshold.ndim == 0:
        return torch.full_like(y, float(threshold.item()))

    if threshold.ndim == 1:
        # Single-step targets: [nodes].
        if y.ndim == 1:
            if threshold.numel() != y.numel():
                raise ValueError(
                    f"Threshold length does not match y: len(threshold)={threshold.numel()}, len(y)={y.numel()}"
                )
            return threshold

        # Broadcast node thresholds across all future steps.
        if y.ndim == 2:
            if threshold.numel() != y.shape[0]:
                raise ValueError(
                    f"Threshold length does not match the node count in y: len(threshold)={threshold.numel()}, "
                    f"y.shape={tuple(y.shape)}"
                )
            return threshold.view(-1, 1).expand_as(y)

        raise ValueError(f"Unsupported y dimensions: y.ndim={y.ndim}, y.shape={tuple(y.shape)}")

    if threshold.shape == y.shape:
        return threshold

    raise ValueError(
        f"Unsupported threshold dimensions/shape: threshold.shape={tuple(threshold.shape)}, y.shape={tuple(y.shape)}"
    )


def _collect_train_target_matrix(train_dl, cfg: Config):
    """Collect final-step training targets for per-node quantile thresholds."""
    dataset = train_dl.dataset
    norm_suffix = "_n" if cfg.normalization != "none" else ""
    target_key = cfg.node_var_target[0] + norm_suffix
    ft = int(cfg.forward_time)

    # Single-file mode.
    if hasattr(dataset, "raw_data"):
        if dataset._length <= 0:
            raise ValueError("Cannot compute quantile thresholds from an empty training set")
        target_idx = np.arange(dataset.t0 + ft, dataset.t1 + ft + 1, dtype=np.int64)
        y_mat = np.asarray(dataset.raw_data[target_key][target_idx, :], dtype=np.float32)
        return y_mat

    # Multi-file mode.
    if hasattr(dataset, "raw_data_list") and hasattr(dataset, "samples"):
        grouped = {}
        for file_idx, t in dataset.samples:
            grouped.setdefault(int(file_idx), []).append(int(t) + ft)

        mats = []
        for file_idx, target_list in grouped.items():
            target_idx = np.asarray(target_list, dtype=np.int64)
            raw_data = dataset.raw_data_list[file_idx]
            mats.append(np.asarray(raw_data[target_key][target_idx, :], dtype=np.float32))

        if len(mats) == 0:
            raise ValueError("Cannot compute quantile thresholds from an empty training set")
        return np.concatenate(mats, axis=0)

    raise TypeError(f"Unrecognized dataset type: {type(dataset)}")


def _build_peak_thresholds(train_dl, cfg: Config):
    """Return a fixed threshold or per-node training quantiles."""
    mode = str(getattr(cfg, "peak_threshold_mode", "fixed")).lower()

    if mode == "fixed":
        thr = float(getattr(cfg, "peak_threshold_norm", 0.5))
        print(f"High-water threshold mode: fixed | threshold(norm)={thr:.4f}")
        return thr

    if mode != "quantile":
        raise ValueError('cfg.peak_threshold_mode must be "fixed" or "quantile"')

    q = float(getattr(cfg, "peak_threshold_quantile", 0.90))
    y_train = _collect_train_target_matrix(train_dl, cfg)
    thr_all = np.quantile(y_train, q, axis=0).astype(np.float32)

    print(
        f"High-water threshold mode: quantile | q={q:.2f} | full-grid node threshold statistics (normalized): "
        f"min={thr_all.min():.4f}, p50={np.median(thr_all):.4f}, max={thr_all.max():.4f}"
    )
    return torch.tensor(thr_all, dtype=torch.float32)


def _as_final_step(z: torch.Tensor) -> torch.Tensor:
    """Select the final forecast lead for final-step evaluation."""
    if z.ndim == 1:
        return z
    if z.ndim == 2:
        return z[:, -1]
    raise ValueError(f"Unsupported tensor dimensions: shape={tuple(z.shape)}")


def _get_step_weights(cfg: Config, device, dtype, horizon: int):
    weights = getattr(cfg, "multi_step_loss_weights", None)
    if weights is None or len(weights) != horizon:
        return None
    w = torch.tensor(weights, dtype=dtype, device=device)
    if torch.any(w < 0):
        raise ValueError("multi_step_loss_weights must be nonnegative")
    if torch.sum(w) <= 0:
        return None
    # Normalize weights to mean one to preserve the MSE scale.
    w = w / torch.mean(w)
    return w.view(1, -1)


def _weighted_mse_loss(pred: torch.Tensor, y: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Compute weighted multi-step MSE, with ordinary MSE for single-step output."""
    if pred.shape != y.shape:
        raise ValueError(f"Prediction and target shapes differ: pred={tuple(pred.shape)}, y={tuple(y.shape)}")
    mse = (pred - y) ** 2
    if pred.ndim == 2 and pred.shape[1] > 1:
        w = _get_step_weights(cfg, pred.device, pred.dtype, pred.shape[1])
        if w is not None:
            mse = mse * w
    return torch.mean(mse)


def _as_2d_steps(z: torch.Tensor) -> torch.Tensor:
    """Reshape predictions and targets to [nodes, horizon]."""
    if z.ndim == 1:
        return z.view(-1, 1)
    if z.ndim == 2:
        return z
    raise ValueError(f"Unsupported tensor dimensions: shape={tuple(z.shape)}")


def _format_step_metrics(name: str, values, precision: int = 6) -> str:
    """Format per-step metrics for logging."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    body = ", ".join([f"t+{i + 1}:{v:.{precision}f}" for i, v in enumerate(vals)])
    return f"{name}=[{body}]"


def _evaluate_loader(model, loader, device, peak_threshold):
    """Stream validation/test errors over all output steps and return pooled and per-step RMSE, high-water RMSE, bias, and underprediction statistics."""
    model.eval()
    loss_sum = 0.0

    peak_mse_sum = 0.0
    peak_cnt = 0
    peak_under_cnt = 0
    peak_bias_sum = 0.0
    peak_bias_cnt = 0

    peak_ratio_sum = 0.0
    peak_ratio_batches = 0

    step_mse_sum = None
    step_count_sum = None
    step_peak_mse_sum = None
    step_peak_cnt = None
    step_peak_under_cnt = None
    step_peak_bias_sum = None

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            pred = model(data.x, data.edge_index)

            pred_use = pred
            y_use = data.y

            pred_steps = _as_2d_steps(pred_use)
            y_steps = _as_2d_steps(y_use)
            if pred_steps.shape != y_steps.shape:
                raise ValueError(
                    f"pred_steps and y_steps shapes differ: "
                    f"pred={tuple(pred_steps.shape)}, y={tuple(y_steps.shape)}"
                )

            mse_each = (pred_steps - y_steps) ** 2  # [N, H]
            loss_sum += torch.mean(mse_each).item()

            H = int(pred_steps.shape[1])
            if step_mse_sum is None:
                step_mse_sum = np.zeros(H, dtype=np.float64)
                step_count_sum = np.zeros(H, dtype=np.float64)
                step_peak_mse_sum = np.zeros(H, dtype=np.float64)
                step_peak_cnt = np.zeros(H, dtype=np.float64)
                step_peak_under_cnt = np.zeros(H, dtype=np.float64)
                step_peak_bias_sum = np.zeros(H, dtype=np.float64)

            step_mse_sum += mse_each.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            step_count_sum += np.full(H, pred_steps.shape[0], dtype=np.float64)

            thr = _expand_threshold_like(y_steps, peak_threshold)  # [N, H]
            high = (y_steps > thr)
            high_f = high.float()

            if high.any():
                peak_mse_sum += float(mse_each[high].sum().item())
                peak_cnt += int(high.sum().item())
                peak_under_cnt += int(((pred_steps < y_steps) & high).sum().item())
                peak_bias_sum += float((pred_steps[high] - y_steps[high]).sum().item())
                peak_bias_cnt += int(high.sum().item())

            step_peak_mse_sum += (mse_each * high_f).sum(dim=0).detach().cpu().numpy().astype(np.float64)
            step_peak_cnt += high_f.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            step_peak_under_cnt += (((pred_steps < y_steps) & high).float().sum(dim=0)
                                    .detach().cpu().numpy().astype(np.float64))
            step_peak_bias_sum += ((pred_steps - y_steps) * high_f).sum(dim=0).detach().cpu().numpy().astype(np.float64)

            peak_ratio_sum += float(high.float().mean().item())
            peak_ratio_batches += 1

    avg_loss = loss_sum / max(1, len(loader))
    rmse_all = float(np.sqrt(max(avg_loss, 0.0)))
    peak_rmse_all = float(np.sqrt(peak_mse_sum / max(1, peak_cnt)))
    peak_under_ratio_all = float(peak_under_cnt / max(1, peak_cnt))
    peak_bias_all = float(peak_bias_sum / max(1, peak_bias_cnt))
    avg_peak_ratio_all = float(peak_ratio_sum / max(1, peak_ratio_batches))

    if step_mse_sum is None:
        step_metrics = {
            "rmse": np.array([], dtype=np.float64),
            "peak_rmse": np.array([], dtype=np.float64),
            "peak_under_ratio": np.array([], dtype=np.float64),
            "peak_bias": np.array([], dtype=np.float64),
            "peak_ratio": np.array([], dtype=np.float64),
        }
    else:
        step_metrics = {
            "rmse": np.sqrt(step_mse_sum / np.maximum(step_count_sum, 1.0)),
            "peak_rmse": np.sqrt(step_peak_mse_sum / np.maximum(step_peak_cnt, 1.0)),
            "peak_under_ratio": step_peak_under_cnt / np.maximum(step_peak_cnt, 1.0),
            "peak_bias": step_peak_bias_sum / np.maximum(step_peak_cnt, 1.0),
            "peak_ratio": step_peak_cnt / np.maximum(step_count_sum, 1.0),
        }

    return (
        avg_loss,
        rmse_all,
        peak_rmse_all,
        peak_under_ratio_all,
        peak_bias_all,
        avg_peak_ratio_all,
        step_metrics,
    )


def _rapid_change_weighted_loss(
    pred_zeta: torch.Tensor,
    true_zeta: torch.Tensor,
    base_zeta: torch.Tensor,
    alpha: float = 1.5,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Weight MSE by the magnitude of the true change from the current level; this is not an additional difference-of-differences loss."""
    mse_each = (pred_zeta - true_zeta) ** 2

    true_delta = torch.abs(true_zeta - base_zeta).detach()
    delta_mean = torch.mean(true_delta) + 1e-6

    weight = 1.0 + alpha * true_delta / delta_mean
    weight = torch.clamp(weight, min=1.0, max=max_weight)

    return torch.mean(weight * mse_each)




def _full_grid_loss(pred, y, cfg, peak_threshold, y_base=None):
    """Compute the full-grid loss over all future output steps."""
    if pred.shape != y.shape:
        raise ValueError("Prediction and target shapes must match.")
    mse = (pred - y).square()
    if mse.ndim == 2 and mse.shape[1] > 1:
        weights = _get_step_weights(cfg, mse.device, mse.dtype, mse.shape[1])
        if weights is not None:
            mse = mse * weights
    final_y = _as_final_step(y)
    final_pred = _as_final_step(pred)
    high = (final_y > _expand_threshold_like(final_y, peak_threshold)).float()
    if cfg.use_peak_weight:
        weights = 1.0 + cfg.peak_weight_alpha * high
        mse = mse * (weights[:, None] if mse.ndim == 2 else weights)
    loss = mse.mean()
    if cfg.under_penalty_beta > 0:
        loss = loss + cfg.under_penalty_beta * (high * torch.relu(final_y-final_pred).square()).mean()
    if cfg.use_delta_zeta_loss and cfg.delta_zeta_loss_weight > 0:
        if y_base is None:
            raise ValueError("Current water levels are required for change weighting.")
        loss = loss + cfg.delta_zeta_loss_weight * _rapid_change_weighted_loss(
            final_pred, final_y, y_base[:, 0], cfg.rapid_change_alpha, cfg.rapid_change_max_weight)
    return loss


def main():
    args = _parse_args()
    cfg = Config()
    cfg.model_name = args.model
    model_tag = "tcn_gcn" if cfg.model_name in ("temporal_conv_gcn", "tcn_gcn") else cfg.model_name
    cfg.forward_time = int(args.horizon)
    cfg.future_wind_steps = int(args.horizon)
    cfg.multi_step_output = True
    cfg.output_horizon = int(args.horizon)

    script_dir = Path(__file__).resolve().parent
    if not Path(cfg.data_dir).is_absolute():
        cfg.data_dir = str((script_dir / cfg.data_dir).resolve())
    run_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else script_dir / "runs" / f"{model_tag}_{args.horizon}h_multistep"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    print(f"run_dir = {run_dir}")

    # Report dataset splits.
    print("====== Dataset split ======")
    if cfg.use_multi_files:
        print("use_multi_files = True (multi-event mode)")
        print(f"Train typhoons: {len(cfg.train_files)}")
        print(f"Val   typhoons: {len(cfg.val_files)}")
        print(f"Test  typhoons: {len(cfg.test_files)}")
        print("First 5 train files:", cfg.train_files[:5])
        print("First 5 val   files:", cfg.val_files[:5])
        print("First 5 test  files:", cfg.test_files[:5])
    else:
        print("use_multi_files = False (single-event mode)")
        print(f"Single file: {cfg.data_fname}")
        print(
            f"train_ratio = {cfg.train_ratio}, val_ratio = {cfg.val_ratio}, "
            f"test_ratio = {1.0 - cfg.train_ratio - cfg.val_ratio:.3f}"
        )
    print("============================")
    print(f"graph_build_mode = {cfg.graph_build_mode} (fallback_to_knn={cfg.graph_fallback_to_knn})")

    # ===== DataLoader =====
    train_dl, val_dl, test_dl = prepare_train_val_test_dataloaders(cfg)

    sample_batch = next(iter(train_dl))
    print("====== Sample batch info ======")
    print("x shape:", sample_batch.x.shape)
    expected_input_dim = int(get_total_input_dim(cfg))
    actual_input_dim = int(sample_batch.x.shape[-1])
    print("expected input dim:", expected_input_dim)
    print("actual input dim:", actual_input_dim)
    if actual_input_dim != expected_input_dim:
        print(
            f"[WARN] data.x input dimension ({actual_input_dim}) differs from model.get_total_input_dim(cfg) ({expected_input_dim}). "
            "If future_var_observ=[uwind,vwind,air_pressure], ensure the model uses len(future_var_observ); "
            "otherwise future air pressure may not be used."
        )
    print("y shape:", sample_batch.y.shape)
    print("has y_base:", hasattr(sample_batch, "y_base"))
    print("edge_index shape:", sample_batch.edge_index.shape)
    print("================================")

    # Device and model.
    if str(args.device).lower() == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested ({args.device}) but is unavailable.")
    model = GNN(cfg).to(device)
    print(f"model_name = {cfg.model_name}")
    print(f"predict_delta_zeta = {bool(getattr(cfg, 'predict_delta_zeta', False))} | "
          f"multi_step_output = {bool(getattr(cfg, 'multi_step_output', False))} | "
          f"output_horizon = {int(getattr(cfg, 'output_horizon', 1))}")
    print(f"temporal_hidden_dim = {cfg.temporal_hidden_dim}, temporal_num_layers = {cfg.temporal_num_layers}, temporal_kernel_size = {cfg.temporal_kernel_size}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = torch.nn.MSELoss()

    if cfg.train_batch_size != 1 or cfg.test_batch_size != 1:
        raise ValueError("Full-grid node-wise thresholds require batch size 1.")
    print("Training, validation, and test metrics use every mesh node.")
    with open("experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Optional high-water loss settings.
    use_peak_weight = bool(getattr(cfg, "use_peak_weight", False))
    peak_weight_alpha = float(getattr(cfg, "peak_weight_alpha", 2.0))
    under_penalty_beta = float(getattr(cfg, "under_penalty_beta", 0.0))

    peak_threshold = _build_peak_thresholds(
        train_dl=train_dl,
        cfg=cfg,
    )

    if use_peak_weight:
        print(
            f"High-water loss weighting enabled: mode={getattr(cfg, 'peak_threshold_mode', 'fixed')}, "
            f"alpha={peak_weight_alpha}"
        )
    else:
        print("High-water loss weighting disabled (use_peak_weight=False)")

    if under_penalty_beta > 0:
        print(
            f"High-water underprediction penalty enabled: beta={under_penalty_beta} "
            f"(applies only when y exceeds its node threshold and y>pred)"
        )
    else:
        print("High-water underprediction penalty disabled (under_penalty_beta=0)")

    # Optional rapid-change weighting.
    use_delta_zeta_loss = bool(getattr(cfg, "use_delta_zeta_loss", False))
    delta_zeta_loss_weight = float(getattr(cfg, "delta_zeta_loss_weight", 0.0))
    rapid_change_alpha = float(getattr(cfg, "rapid_change_alpha", 1.5))
    rapid_change_max_weight = float(getattr(cfg, "rapid_change_max_weight", 4.0))

    if use_delta_zeta_loss and delta_zeta_loss_weight > 0:
        print(
            f"Rapid-change loss weighting enabled: weight={delta_zeta_loss_weight:.3f}, "
            f"alpha={rapid_change_alpha:.3f}, max_weight={rapid_change_max_weight:.3f}"
        )
    else:
        print("Rapid-change loss weighting disabled")

    # Checkpoint selection and early stopping.
    # score = ValRMSE + lambda_peak * PeakRMSE
    #       + gamma_under * ReLU(-PeakBias)
    #       + gamma_over  * ReLU(+PeakBias)
    LAMBDA_PEAK = float(getattr(cfg, "lambda_peak", 0.6))
    gamma_bias_legacy = float(getattr(cfg, "gamma_bias", 0.8))
    GAMMA_UNDER = float(getattr(cfg, "gamma_under", gamma_bias_legacy))
    GAMMA_OVER = float(getattr(cfg, "gamma_over", 0.3))
    monitor_mode = str(getattr(cfg, "monitor_mode", "score")).lower()

    if monitor_mode not in ["score", "val_rmse"]:
        raise ValueError('cfg.monitor_mode must be "score" or "val_rmse"')

    monitor_name = "Score" if monitor_mode == "score" else "ValRMSE"
    patience = int(getattr(cfg, "patience", 20))
    print(
        f"Main checkpoint/early-stopping metric: {monitor_name} | "
        f"lambda_peak={LAMBDA_PEAK} | gamma_under={GAMMA_UNDER} | gamma_over={GAMMA_OVER} | patience={patience}"
    )

    best_monitor = float("inf")
    best_val_mse = float("inf")
    best_val_rmse = float("inf")
    best_peak_rmse = float("inf")       # Peak RMSE associated with the main checkpoint.
    best_peak_rmse_only = float("inf")  # Best peak RMSE tracked separately.

    best_epoch = -1
    best_epoch_val = -1
    best_epoch_peak = -1

    wait = 0

    best_model_path = f"{model_tag}_score_{cfg.forward_time}h.pt"
    best_val_path = f"{model_tag}_valRMSE_{cfg.forward_time}h.pt"
    best_peak_path = f"{model_tag}_peakRMSE_{cfg.forward_time}h.pt"

    for epoch in range(cfg.max_epoches):
        # ---- Train ----
        model.train()
        train_loss_sum = 0.0

        # Report the fraction of high-water training targets.
        if use_peak_weight:
            data_check = next(iter(train_dl))
            data_check = data_check.to(device)
            y_sel_check = _as_final_step(data_check.y)
            thr_check = _expand_threshold_like(y_sel_check, peak_threshold)
            ratio_peak = (y_sel_check > thr_check).float().mean().item()
            print(f"Current epoch high-water fraction = {ratio_peak:.3f}")

        train_all_loss_sum = 0.0

        for data in train_dl:
            data = data.to(device)
            optimizer.zero_grad()

            # Increment-mode models internally reconstruct water levels.
            # Compare their returned water levels directly with data.y.
            pred = model(data.x, data.edge_index)
            y = data.y

            # Supervise all nodes and all future output steps.
            loss_all = _full_grid_loss(pred, y, cfg, peak_threshold, data.y_base)
            loss = loss_all
            train_all_loss_sum += loss_all.item()

            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()

        avg_train_loss = train_loss_sum / max(1, len(train_dl))
        avg_train_all_loss = train_all_loss_sum / max(1, len(train_dl))

        # ---- Validation ----
        (
            avg_val_loss,
            val_rmse,
            peak_rmse_norm,
            peak_under_ratio,
            peak_bias_norm,
            avg_peak_ratio,
            val_step_metrics,
        ) = _evaluate_loader(
            model=model,
            loader=val_dl,
            device=device,
            peak_threshold=peak_threshold,
        )

        under_bias_penalty = float(max(0.0, -peak_bias_norm))
        over_bias_penalty = float(max(0.0, peak_bias_norm))
        score = (
            val_rmse
            + LAMBDA_PEAK * peak_rmse_norm
            + GAMMA_UNDER * under_bias_penalty
            + GAMMA_OVER * over_bias_penalty
        )

        if monitor_mode == "score":
            monitor_value = score
        else:
            monitor_value = val_rmse

        # Save the minimum-ValRMSE checkpoint.
        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_epoch_val = epoch + 1
            torch.save(model.state_dict(), best_val_path)

        # Save the minimum-PeakRMSE checkpoint.
        if peak_rmse_norm < best_peak_rmse_only - 1e-6:
            best_peak_rmse_only = peak_rmse_norm
            best_epoch_peak = epoch + 1
            torch.save(model.state_dict(), best_peak_path)

        # Save the main checkpoint using the configured monitor.
        if monitor_value < best_monitor - 1e-6:
            best_monitor = monitor_value
            best_val_mse = avg_val_loss
            best_peak_rmse = peak_rmse_norm
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            wait += 1

        print(
            f"Epoch {epoch + 1:04d}/{cfg.max_epoches} | "
            f"TrainLoss = {avg_train_loss:.6f} | "
            f"TrainAll = {avg_train_all_loss:.6f} | "
            f"Val MSE = {avg_val_loss:.6f} | "
            f"ValRMSE = {val_rmse:.6f} | "
            f"PeakRatio = {avg_peak_ratio:.3f} | "
            f"PeakRMSE = {peak_rmse_norm:.6f} | "
            f"PeakBias = {peak_bias_norm:.6f} | "
            f"PeakUnder% = {100.0 * peak_under_ratio:.1f}% | "
            f"{_format_step_metrics('ValStepRMSE', val_step_metrics['rmse'])} | "
            f"{_format_step_metrics('PeakStepRMSE', val_step_metrics['peak_rmse'])} | "
            f"UnderBiasPen = {under_bias_penalty:.6f} | "
            f"OverBiasPen = {over_bias_penalty:.6f} | "
            f"Score = {score:.6f} | "
            f"Monitor({monitor_name}) = {monitor_value:.6f}"
        )

        if wait >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}, "
                f"best {monitor_name} = {best_monitor:.6f} "
                f"(epoch={best_epoch}, ValMSE={best_val_mse:.6f}, PeakRMSE={best_peak_rmse:.6f}, "
                f"lambda_peak={LAMBDA_PEAK:.1f}, gamma_under={GAMMA_UNDER:.1f}, gamma_over={GAMMA_OVER:.1f}); "
                f"best ValRMSE={best_val_rmse:.6f} (epoch={best_epoch_val}); "
                f"best PeakRMSE={best_peak_rmse_only:.6f} (epoch={best_epoch_peak})"
            )
            break

    # Load the best main checkpoint.
    state_dict = _load_state_dict_compat(best_model_path, device)
    load_gnn_state_dict_compat(model, state_dict)

    print(
        f"[Checkpoints] best_main({monitor_name}): {best_model_path} | "
        f"best_by_valRMSE: {best_val_path} | "
        f"best_by_peakRMSE: {best_peak_path}"
    )

    # Evaluate every future step.
    (
        test_avg_loss_all_steps,
        test_rmse_all_steps,
        test_peak_rmse_all_steps,
        test_peak_under_ratio_all_steps,
        test_peak_bias_all_steps,
        test_peak_ratio_all_steps,
        test_step_metrics,
    ) = _evaluate_loader(
        model=model,
        loader=test_dl,
        device=device,
        peak_threshold=peak_threshold,
    )
    print(
        f"[Final-BestModel-AllSteps] TestMSE = {test_avg_loss_all_steps:.6f} | "
        f"TestRMSE = {test_rmse_all_steps:.6f} | "
        f"PeakRatio = {test_peak_ratio_all_steps:.3f} | "
        f"PeakRMSE = {test_peak_rmse_all_steps:.6f} | "
        f"PeakBias = {test_peak_bias_all_steps:.6f} | "
        f"PeakUnder% = {100.0 * test_peak_under_ratio_all_steps:.1f}%"
    )
    print("[Final-BestModel-AllSteps] " + _format_step_metrics("TestStepRMSE", test_step_metrics["rmse"]))
    print("[Final-BestModel-AllSteps] " + _format_step_metrics("TestPeakStepRMSE", test_step_metrics["peak_rmse"]))

    from metrics import evaluate_physical_loader
    scaler = None
    if cfg.normalization == "norm_01":
        normalizer_path = "normalizers_fvcom_train.pkl" if cfg.use_multi_files else "normalizers_fvcom.pkl"
        with open(normalizer_path, "rb") as f:
            scaler = pickle.load(f)["zeta_normalizer"]
    physical = evaluate_physical_loader(model, test_dl, device, scaler)
    with open("test_full_grid_physical_metrics.json", "w", encoding="utf-8") as f:
        json.dump(physical, f, indent=2, allow_nan=False)
    print("Full-grid physical test metrics:", physical)


if __name__ == "__main__":
    main()
