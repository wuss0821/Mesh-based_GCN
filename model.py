"""Interchangeable temporal encoders coupled with a graph network."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from config import Config


TEMPORAL_MODEL_TO_CODE = {
    "temporal_conv_gcn": 0,
    "tcn_gcn": 0,
    "gru_gcn": 1,
    "lstm_gcn": 2,
}
CODE_TO_TEMPORAL_MODEL = {
    0: "temporal_conv_gcn",
    1: "gru_gcn",
    2: "lstm_gcn",
}


def _canonical_model_name(name: str) -> str:
    name = str(name or "temporal_conv_gcn").lower()
    if name == "tcn_gcn":
        return "temporal_conv_gcn"
    if name not in ["temporal_conv_gcn", "gru_gcn", "lstm_gcn"]:
        raise ValueError(
            "model_name must be 'temporal_conv_gcn' / 'gru_gcn' / 'lstm_gcn'"
        )
    return name


def get_observation_feature_dim(cfg: Config) -> int:
    return len(cfg.node_var_observ)


def get_base_input_dim(cfg: Config) -> int:
    return get_observation_feature_dim(cfg) * int(cfg.snapshots)


def get_future_var_names(cfg: Config):
    # Legacy default: future wind components only.
    return list(getattr(cfg, "future_var_observ", ["uwind", "vwind"]))


def get_future_input_dim(cfg: Config) -> int:
    return len(get_future_var_names(cfg)) * int(getattr(cfg, "future_wind_steps", 0))


def get_total_input_dim(cfg: Config) -> int:
    return get_base_input_dim(cfg) + get_future_input_dim(cfg)


def _infer_model_name_from_state_dict(state_dict: dict) -> str:
    if any(k.startswith("hist_gru.") for k in state_dict.keys()):
        return "gru_gcn"
    if any(k.startswith("hist_lstm.") for k in state_dict.keys()):
        return "lstm_gcn"
    return "temporal_conv_gcn"


def _count_recurrent_layers(state_dict: dict, prefix: str) -> int:
    n = 0
    while f"{prefix}.weight_ih_l{n}" in state_dict:
        n += 1
    return n


def inspect_checkpoint_state_dict(state_dict, cfg_template: Config = None):
    info = {}

    if "model_meta" in state_dict:
        meta = state_dict["model_meta"].detach().cpu().view(-1).tolist()
        info["snapshots"] = int(meta[0])
        info["obs_dim"] = int(meta[1])
        info["future_wind_steps"] = int(meta[2])
        info["temporal_hidden_dim"] = int(meta[3])
        info["temporal_num_layers"] = int(meta[4])
        info["temporal_kernel_size"] = int(meta[5])
        info["temporal_use_positional_encoding"] = bool(int(meta[6]))
        # New checkpoints store forcing dimensions and output settings.
        # Older metadata defaults to direct water-level prediction.
        if len(meta) >= 9:
            info["future_input_dim"] = int(meta[7])
            info["future_var_count"] = int(meta[8])
        else:
            info["future_var_count"] = 2
            info["future_input_dim"] = 2 * int(info["future_wind_steps"])

        if len(meta) >= 10:
            info["predict_delta_zeta"] = bool(int(meta[9]))
        else:
            info["predict_delta_zeta"] = False

        if len(meta) >= 12:
            info["output_horizon"] = int(meta[10])
            info["multi_step_output"] = bool(int(meta[11]))
        else:
            info["output_horizon"] = 1
            info["multi_step_output"] = False

        # Metadata for the future temporal encoder.
        # Older checkpoints use a linear future projection.
        if len(meta) >= 17:
            info["future_temporal_encoder"] = bool(int(meta[12]))
            info["future_temporal_num_layers"] = int(meta[13])
            info["future_temporal_kernel_size"] = int(meta[14])
            info["future_temporal_use_positional_encoding"] = bool(int(meta[15]))
            pool_code = int(meta[16])
            info["future_temporal_pool_mode"] = {0: "last", 1: "mean", 2: "last_mean"}.get(pool_code, "last_mean")
        else:
            info["future_temporal_encoder"] = False
            info["future_temporal_num_layers"] = int(info["temporal_num_layers"])
            info["future_temporal_kernel_size"] = int(info["temporal_kernel_size"])
            info["future_temporal_use_positional_encoding"] = bool(info["temporal_use_positional_encoding"])
            info["future_temporal_pool_mode"] = "last_mean"

        # Metadata field 18 identifies the temporal encoder; legacy default is TCN.
        if len(meta) >= 18:
            info["model_name"] = CODE_TO_TEMPORAL_MODEL.get(int(meta[17]), "temporal_conv_gcn")
        else:
            info["model_name"] = _infer_model_name_from_state_dict(state_dict)
    else:
        if cfg_template is None:
            raise ValueError("inspect_checkpoint_state_dict requires cfg_template or checkpoint model_meta")
        info["snapshots"] = int(cfg_template.snapshots)
        info["obs_dim"] = int(len(cfg_template.node_var_observ))
        info["model_name"] = _infer_model_name_from_state_dict(state_dict)
        if "future_proj.weight" in state_dict:
            info["future_input_dim"] = int(state_dict["future_proj.weight"].shape[1])
            # Infer legacy forcing steps assuming two wind components.
            info["future_var_count"] = 2
            info["future_wind_steps"] = int(info["future_input_dim"] // 2)
        else:
            info["future_input_dim"] = 0
            info["future_var_count"] = len(get_future_var_names(cfg_template))
            info["future_wind_steps"] = 0

        if info["model_name"] == "gru_gcn":
            info["temporal_hidden_dim"] = int(state_dict["hist_proj.weight"].shape[0])
            info["temporal_num_layers"] = _count_recurrent_layers(state_dict, "hist_gru")
            info["temporal_kernel_size"] = int(getattr(cfg_template, "temporal_kernel_size", 3))
            info["future_temporal_encoder"] = any(k.startswith("future_gru.") for k in state_dict.keys())
            info["future_temporal_num_layers"] = _count_recurrent_layers(state_dict, "future_gru") or int(info["temporal_num_layers"])
            info["future_temporal_kernel_size"] = int(getattr(cfg_template, "future_temporal_kernel_size", info["temporal_kernel_size"]))
        elif info["model_name"] == "lstm_gcn":
            info["temporal_hidden_dim"] = int(state_dict["hist_proj.weight"].shape[0])
            info["temporal_num_layers"] = _count_recurrent_layers(state_dict, "hist_lstm")
            info["temporal_kernel_size"] = int(getattr(cfg_template, "temporal_kernel_size", 3))
            info["future_temporal_encoder"] = any(k.startswith("future_lstm.") for k in state_dict.keys())
            info["future_temporal_num_layers"] = _count_recurrent_layers(state_dict, "future_lstm") or int(info["temporal_num_layers"])
            info["future_temporal_kernel_size"] = int(getattr(cfg_template, "future_temporal_kernel_size", info["temporal_kernel_size"]))
        else:
            info["temporal_hidden_dim"] = int(state_dict["hist_proj.weight"].shape[0])
            info["temporal_num_layers"] = 0
            while f"temporal_blocks.{info['temporal_num_layers']}.conv1.weight" in state_dict:
                info["temporal_num_layers"] += 1
            info["temporal_kernel_size"] = int(state_dict["temporal_blocks.0.conv1.weight"].shape[-1])
            info["future_temporal_encoder"] = "future_temporal_blocks.0.conv1.weight" in state_dict
            info["future_temporal_num_layers"] = 0
            while f"future_temporal_blocks.{info['future_temporal_num_layers']}.conv1.weight" in state_dict:
                info["future_temporal_num_layers"] += 1
            if info["future_temporal_num_layers"] > 0:
                info["future_temporal_kernel_size"] = int(state_dict["future_temporal_blocks.0.conv1.weight"].shape[-1])
            else:
                info["future_temporal_kernel_size"] = int(info["temporal_kernel_size"])

        info["temporal_use_positional_encoding"] = "time_embedding" in state_dict
        # Without metadata, assume direct water-level prediction.
        info["predict_delta_zeta"] = False
        out_dim = int(state_dict["out.weight"].shape[0]) if "out.weight" in state_dict else len(cfg_template.node_var_target)
        info["output_horizon"] = max(1, out_dim // max(1, len(cfg_template.node_var_target)))
        info["multi_step_output"] = info["output_horizon"] > 1
        info["future_temporal_use_positional_encoding"] = "future_time_embedding" in state_dict
        # Pooling cannot be uniquely inferred without metadata.
        info["future_temporal_pool_mode"] = "last_mean" if "future_pool_proj.weight" in state_dict else "last"

    gcn_dims = []
    idx = 0
    while f"gcn_layers.{idx}.lin.weight" in state_dict:
        gcn_dims.append(int(state_dict[f"gcn_layers.{idx}.lin.weight"].shape[0]))
        idx += 1
    if len(gcn_dims) == 0:
        raise KeyError("No gcn_layers.*.lin.weight found in checkpoint")

    info["convolution_kernels"] = gcn_dims
    info["input_dim"] = info["snapshots"] * info["obs_dim"] + int(info.get("future_input_dim", 0))
    return info


def load_gnn_state_dict_compat(model: nn.Module, state_dict: dict):
    """Load compatible old/new checkpoints, ignoring only mismatched architecture metadata while checking trainable parameters."""
    try:
        return model.load_state_dict(state_dict)
    except RuntimeError as e:
        msg = str(e)
        if "model_meta" not in msg:
            raise
        filtered = {k: v for k, v in state_dict.items() if k != "model_meta"}
        return model.load_state_dict(filtered, strict=False)


class CausalTemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def _crop(self, x, target_len: int):
        if x.size(-1) > target_len:
            x = x[..., :target_len]
        return x

    def forward(self, x):
        # x: [num_nodes_total, T, C]
        res = x
        y = x.transpose(1, 2)                    # [num_nodes_total, C, T]
        y = self.conv1(y)
        y = self._crop(y, x.size(1))
        y = F.gelu(y)
        y = self.dropout(y)
        y = self.conv2(y)
        y = self._crop(y, x.size(1))
        y = y.transpose(1, 2)
        y = self.dropout(y)
        return self.norm(res + y)


class GNN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.config = cfg

        self.model_name = _canonical_model_name(getattr(cfg, "model_name", "temporal_conv_gcn"))
        self.snapshots = int(cfg.snapshots)
        self.obs_dim = get_observation_feature_dim(cfg)
        self.future_wind_steps = int(getattr(cfg, "future_wind_steps", 0))
        self.future_var_names = get_future_var_names(cfg)
        self.future_feat_dim = get_future_input_dim(cfg)
        self.temporal_hidden_dim = int(getattr(cfg, "temporal_hidden_dim", 64))
        self.temporal_pool_mode = str(getattr(cfg, "temporal_pool_mode", "last_mean")).lower()
        self.use_temporal_pe = bool(getattr(cfg, "temporal_use_positional_encoding", True))

        # Encode the future atmospheric sequence separately.
        # If disabled, flatten it before linear projection.
        self.use_future_temporal_encoder = bool(getattr(cfg, "future_temporal_encoder", False))
        self.future_temporal_pool_mode = str(getattr(cfg, "future_temporal_pool_mode", "last_mean")).lower()
        self.future_use_temporal_pe = bool(getattr(cfg, "future_temporal_use_positional_encoding", True))

        self.multi_step_output = bool(getattr(cfg, "multi_step_output", False))
        self.output_horizon = int(getattr(cfg, "output_horizon", cfg.forward_time if self.multi_step_output else 1))
        if not self.multi_step_output:
            self.output_horizon = 1
        self.target_dim = len(cfg.node_var_target)
        self.num_output_variables = self.target_dim * self.output_horizon
        self.num_input_variables = get_total_input_dim(cfg)

        # Output representation:
        # False: direct water-level predictions.
        # True: water-level increments.
        # For multi-step output, accumulate increments to recover water levels.
        self.predict_delta_zeta = bool(getattr(cfg, "predict_delta_zeta", False))
        if self.predict_delta_zeta:
            if "zeta" not in cfg.node_var_observ:
                raise ValueError("cfg.node_var_observ must include zeta when predict_delta_zeta=True")
            if self.target_dim != 1 or list(cfg.node_var_target) != ["zeta"]:
                raise ValueError("predict_delta_zeta=True only supports cfg.node_var_target=['zeta']")
            self.zeta_feature_index = int(list(cfg.node_var_observ).index("zeta"))
        else:
            self.zeta_feature_index = None

        self.hist_proj = nn.Linear(self.obs_dim, self.temporal_hidden_dim)
        if self.use_temporal_pe:
            self.time_embedding = nn.Parameter(
                torch.zeros(1, self.snapshots, self.temporal_hidden_dim)
            )
            nn.init.normal_(self.time_embedding, mean=0.0, std=0.02)
        else:
            self.register_parameter("time_embedding", None)

        num_temporal_layers = int(getattr(cfg, "temporal_num_layers", 2))
        kernel_size = int(getattr(cfg, "temporal_kernel_size", 3))
        temporal_dropout = float(getattr(cfg, "temporal_dropout", 0.1))
        self.temporal_dropout = nn.Dropout(temporal_dropout)

        # Historical encoder: TCN, GRU, or LSTM.
        self.temporal_blocks = nn.ModuleList()
        self.hist_gru = None
        self.hist_lstm = None
        self.hist_rnn_norm = None
        if self.model_name == "gru_gcn":
            self.hist_gru = nn.GRU(
                input_size=self.temporal_hidden_dim,
                hidden_size=self.temporal_hidden_dim,
                num_layers=num_temporal_layers,
                batch_first=True,
                dropout=temporal_dropout if num_temporal_layers > 1 else 0.0,
            )
            self.hist_rnn_norm = nn.LayerNorm(self.temporal_hidden_dim)
        elif self.model_name == "lstm_gcn":
            self.hist_lstm = nn.LSTM(
                input_size=self.temporal_hidden_dim,
                hidden_size=self.temporal_hidden_dim,
                num_layers=num_temporal_layers,
                batch_first=True,
                dropout=temporal_dropout if num_temporal_layers > 1 else 0.0,
            )
            self.hist_rnn_norm = nn.LayerNorm(self.temporal_hidden_dim)
        else:
            self.temporal_blocks = nn.ModuleList([
                CausalTemporalBlock(
                    channels=self.temporal_hidden_dim,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=temporal_dropout,
                )
                for i in range(num_temporal_layers)
            ])

        # Future forcing branch.
        # Legacy path: flatten and project.
        # Temporal path: reshape to [nodes, future_steps, variables].
        #         -> Linear(var_dim, hidden) -> TCN/GRU/LSTM -> pool -> hidden
        self.future_var_dim = len(self.future_var_names)
        self.future_temporal_blocks = nn.ModuleList()
        self.future_gru = None
        self.future_lstm = None
        self.future_rnn_norm = None
        self.future_pool_proj = None
        if self.future_feat_dim > 0:
            if self.use_future_temporal_encoder:
                self.future_proj = nn.Linear(self.future_var_dim, self.temporal_hidden_dim)
                if self.future_use_temporal_pe:
                    self.future_time_embedding = nn.Parameter(
                        torch.zeros(1, self.future_wind_steps, self.temporal_hidden_dim)
                    )
                    nn.init.normal_(self.future_time_embedding, mean=0.0, std=0.02)
                else:
                    self.register_parameter("future_time_embedding", None)

                future_num_layers = int(getattr(cfg, "future_temporal_num_layers", num_temporal_layers))
                future_kernel_size = int(getattr(cfg, "future_temporal_kernel_size", kernel_size))
                future_dropout = float(getattr(cfg, "future_temporal_dropout", temporal_dropout))
                self.future_temporal_dropout = nn.Dropout(future_dropout)

                if self.model_name == "gru_gcn":
                    self.future_gru = nn.GRU(
                        input_size=self.temporal_hidden_dim,
                        hidden_size=self.temporal_hidden_dim,
                        num_layers=future_num_layers,
                        batch_first=True,
                        dropout=future_dropout if future_num_layers > 1 else 0.0,
                    )
                    self.future_rnn_norm = nn.LayerNorm(self.temporal_hidden_dim)
                elif self.model_name == "lstm_gcn":
                    self.future_lstm = nn.LSTM(
                        input_size=self.temporal_hidden_dim,
                        hidden_size=self.temporal_hidden_dim,
                        num_layers=future_num_layers,
                        batch_first=True,
                        dropout=future_dropout if future_num_layers > 1 else 0.0,
                    )
                    self.future_rnn_norm = nn.LayerNorm(self.temporal_hidden_dim)
                else:
                    self.future_temporal_blocks = nn.ModuleList([
                        CausalTemporalBlock(
                            channels=self.temporal_hidden_dim,
                            kernel_size=future_kernel_size,
                            dilation=2 ** i,
                            dropout=future_dropout,
                        )
                        for i in range(future_num_layers)
                    ])

                if self.future_temporal_pool_mode == "last_mean":
                    self.future_pool_proj = nn.Linear(self.temporal_hidden_dim * 2, self.temporal_hidden_dim)
                else:
                    self.future_pool_proj = nn.Identity()
            else:
                # Legacy flattened future projection.
                self.future_proj = nn.Linear(self.future_feat_dim, self.temporal_hidden_dim)
                self.register_parameter("future_time_embedding", None)
                self.future_temporal_dropout = nn.Dropout(0.0)
        else:
            self.future_proj = None
            self.register_parameter("future_time_embedding", None)
            self.future_temporal_dropout = nn.Dropout(0.0)

        if self.temporal_pool_mode == "last_mean":
            fusion_in = self.temporal_hidden_dim * 2
        else:
            fusion_in = self.temporal_hidden_dim
        if self.future_proj is not None:
            fusion_in += self.temporal_hidden_dim

        self.temporal_fuse = nn.Sequential(
            nn.Linear(fusion_in, self.temporal_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(getattr(cfg, "gcn_dropout", 0.1))),
        )

        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        self.gcn_res_proj = nn.ModuleList()
        gcn_dims = [self.temporal_hidden_dim] + list(cfg.convolution_kernels)
        for in_c, out_c in zip(gcn_dims[:-1], gcn_dims[1:]):
            self.gcn_layers.append(GCNConv(in_c, out_c))
            self.gcn_norms.append(nn.LayerNorm(out_c))
            if bool(getattr(cfg, "gcn_use_residual", True)):
                if in_c == out_c:
                    self.gcn_res_proj.append(nn.Identity())
                else:
                    self.gcn_res_proj.append(nn.Linear(in_c, out_c))
            else:
                self.gcn_res_proj.append(nn.Identity())

        self.gcn_dropout = nn.Dropout(float(getattr(cfg, "gcn_dropout", 0.1)))
        self.out = nn.Linear(gcn_dims[-1], self.num_output_variables)

        # Store architecture metadata in checkpoints.
        self.register_buffer(
            "model_meta",
            torch.tensor([
                self.snapshots,
                self.obs_dim,
                self.future_wind_steps,
                self.temporal_hidden_dim,
                num_temporal_layers,
                kernel_size,
                int(self.use_temporal_pe),
                int(self.future_feat_dim),
                int(len(self.future_var_names)),
                int(self.predict_delta_zeta),
                int(self.output_horizon),
                int(self.multi_step_output),
                int(self.use_future_temporal_encoder),
                int(getattr(cfg, "future_temporal_num_layers", num_temporal_layers)),
                int(getattr(cfg, "future_temporal_kernel_size", kernel_size)),
                int(self.future_use_temporal_pe),
                int({"last": 0, "mean": 1, "last_mean": 2}.get(self.future_temporal_pool_mode, 2)),
                int(TEMPORAL_MODEL_TO_CODE.get(self.model_name, 0)),
            ], dtype=torch.long),
            persistent=True,
        )

    def _split_history_and_future(self, x):
        # x: [num_nodes_total, snapshots*obs_dim + len(future_var_observ)*future_wind_steps]
        base_dim = self.snapshots * self.obs_dim
        hist_flat = x[:, :base_dim]
        hist_seq = hist_flat.view(x.size(0), self.snapshots, self.obs_dim)

        # Reverse newest-first inputs to chronological order.
        hist_seq = torch.flip(hist_seq, dims=[1])

        future_flat = None
        if self.future_feat_dim > 0:
            future_flat = x[:, base_dim: base_dim + self.future_feat_dim]
        return hist_seq, future_flat

    def _pool_temporal_sequence(self, seq, pool_mode: str):
        last_feat = seq[:, -1, :]
        mean_feat = seq.mean(dim=1)
        if pool_mode == "last":
            return last_feat
        if pool_mode == "mean":
            return mean_feat
        return torch.cat([last_feat, mean_feat], dim=-1)

    def _run_history_temporal_encoder(self, x):
        if self.model_name == "gru_gcn":
            x, _ = self.hist_gru(x)
            return self.hist_rnn_norm(x)
        if self.model_name == "lstm_gcn":
            x, _ = self.hist_lstm(x)
            return self.hist_rnn_norm(x)
        for blk in self.temporal_blocks:
            x = blk(x)
        return x

    def _run_future_temporal_encoder(self, f):
        if self.model_name == "gru_gcn":
            f, _ = self.future_gru(f)
            return self.future_rnn_norm(f)
        if self.model_name == "lstm_gcn":
            f, _ = self.future_lstm(f)
            return self.future_rnn_norm(f)
        for blk in self.future_temporal_blocks:
            f = blk(f)
        return f

    def _encode_future_forcing(self, future_flat):
        if self.future_proj is None or future_flat is None or future_flat.numel() == 0:
            return None

        if not self.use_future_temporal_encoder:
            # Legacy flattened forcing path.
            return self.future_proj(future_flat)

        # The dataset stores future variables in time-major order:
        # [var1(t+1), var2(t+1), ..., varM(t+1),
        #  var1(t+2), ..., varM(t+future_wind_steps)]
        # Reshape directly to [nodes, future_steps, variables].
        future_seq = future_flat.view(
            future_flat.size(0),
            self.future_wind_steps,
            self.future_var_dim,
        )

        f = self.future_proj(future_seq)
        if self.future_use_temporal_pe and self.future_time_embedding is not None:
            f = f + self.future_time_embedding[:, :self.future_wind_steps, :]
        f = self.future_temporal_dropout(f)

        f = self._run_future_temporal_encoder(f)

        pooled = self._pool_temporal_sequence(f, self.future_temporal_pool_mode)
        if self.future_pool_proj is not None:
            pooled = self.future_pool_proj(pooled)
        return pooled

    def _encode_temporal(self, hist_seq, future_flat=None):
        # hist_seq: [num_nodes_total, snapshots, obs_dim]
        x = self.hist_proj(hist_seq)
        if self.use_temporal_pe and self.time_embedding is not None:
            x = x + self.time_embedding[:, :self.snapshots, :]
        x = self.temporal_dropout(x)

        x = self._run_history_temporal_encoder(x)

        pooled = self._pool_temporal_sequence(x, self.temporal_pool_mode)

        fusion_list = [pooled]
        future_ctx = self._encode_future_forcing(future_flat)
        if future_ctx is not None:
            fusion_list.append(future_ctx)

        fused = torch.cat(fusion_list, dim=-1)
        fused = self.temporal_fuse(fused)
        return fused

    def _current_zeta_from_input(self, x_flat):
        """Extract current normalized zeta from the first historical feature block."""
        if self.zeta_feature_index is None:
            raise RuntimeError("zeta_feature_index is None, cannot build delta-zeta output")
        return x_flat[:, self.zeta_feature_index:self.zeta_feature_index + 1]

    def forward(self, x, edge_index, x_bc=None, bc_location_indices=None, batch=None):
        x_input = x
        hist_seq, future_flat = self._split_history_and_future(x)
        x = self._encode_temporal(hist_seq, future_flat)

        use_residual = bool(getattr(self.config, "gcn_use_residual", True))
        for conv, norm, res_proj in zip(self.gcn_layers, self.gcn_norms, self.gcn_res_proj):
            res = x
            x = conv(x, edge_index)
            x = F.gelu(x)
            x = self.gcn_dropout(x)
            if use_residual:
                x = x + res_proj(res)
            x = norm(x)

        pred_delta_or_zeta = self.out(x)

        if self.predict_delta_zeta:
            current_zeta = self._current_zeta_from_input(x_input)
            if self.multi_step_output:
                # Predict successive water-level increments:
                #   [Δzeta(t+1), Δzeta(t+2), ..., Δzeta(t+H)]
                # Return cumulative water levels:
                #   [zeta(t)+Δ1, zeta(t)+Δ1+Δ2, ..., zeta(t)+sum(Δ1..ΔH)]
                step_delta = pred_delta_or_zeta.view(x_input.size(0), self.output_horizon)
                pred = current_zeta + torch.cumsum(step_delta, dim=1)
            else:
                # Single-target increments are relative to the current water level.
                pred = current_zeta + pred_delta_or_zeta
        else:
            if self.multi_step_output:
                pred = pred_delta_or_zeta.view(x_input.size(0), self.output_horizon)
            else:
                pred = pred_delta_or_zeta
        return pred
