"""Model, data, and training configuration."""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    # =====================
    # Task settings.
    # =====================
    # Forecast lead in hourly steps.
    forward_time: int = 1
    snapshots: int = 24          # Number of historical states per sample.
    future_wind_steps: int = 1  # Number of future forcing steps.
    output_nodes: str = "all"   # Reserved option.

    # =====================
    # Data paths and normalization.
    # =====================
    data_dir: str = str(PACKAGE_DIR / "data" / "fvcom")

    # Match pressure forcing by event, then year.
    # Example pressure layout:
    #   air_press_root_dir = PACKAGE_DIR / "data" / "air_pressure"
    # 0814_wind_0001.nc -> data/air_pressure/08/08_air_press.nc
    use_air_pressure: bool = True
    air_press_root_dir: str = str(PACKAGE_DIR / "data" / "air_pressure")
    air_press_use_year_subdir: bool = True
    air_press_file_suffix: str = "_air_press.nc"
    air_press_var_name: str = "air_pressure"
    air_press_time_tol_days: float = 5e-4


    # Used only in single-file mode.
    data_fname: str = "0313_wind_0001.nc"

    # MinMax scaling to [0, 1].
    # Use "none" to disable scaling.
    normalization: str = "norm_01"

    # =====================
    # Event-level training, validation, and test splits.
    # =====================
    # True: split by event file.
    # False: split one file chronologically.
    use_multi_files: bool = True

    # All input NetCDF files.
    all_files: List[str] = field(default_factory=lambda: [
        "9302_wind_0001.nc",
        "9316_wind_0001.nc",
        "9318_wind_0001.nc",
        "9404_wind_0001.nc",
        "9504_wind_0001.nc",
        "9505_wind_0001.nc",
        "9509_wind_0001.nc",
        "9515_wind_0001.nc",
        "9615_wind_0001.nc",
        "9713_wind_0001.nc",
        "9803_wind_0001.nc",
        "9903_wind_0001.nc",
        "9909_wind_0001.nc",
        "9913_wind_0001.nc",
        "9914_wind_0001.nc",
        "0013_wind_0001.nc",
        "0016_wind_0001.nc",
        "0021_wind_0001.nc",
        "0103_wind_0001.nc",
        "0104_wind_0001.nc",
        "0107_wind_0001.nc",
        "0116_wind_0001.nc",
        "0212_wind_0001.nc",
        "0214_wind_0001.nc",
        "0218_wind_0001.nc",
        "0307_wind_0001.nc",
        "0312_wind_0001.nc",
        "0313_wind_0001.nc",
        "0409_wind_0001.nc",
        "0510_wind_0001.nc",
        "0518_wind_0001.nc",
        "0601_wind_0001.nc",
        "0602_wind_0001.nc",
        "0606_wind_0001.nc",
        "0609_wind_0001.nc",
        "0707_wind_0001.nc",
        "0801_wind_0001.nc",
        "0806_wind_0001.nc",
        "0809_wind_0001.nc",
        "0812_wind_0001.nc",
        "0814_wind_0001.nc",
        "0817_wind_0001.nc",
        "0904_wind_0001.nc",
        "0905_wind_0001.nc",
        "0906_wind_0001.nc",
        "0907_wind_0001.nc",
        "0913_wind_0001.nc",
        "0915_wind_0001.nc",
        "1003_wind_0001.nc",
        "1011_wind_0001.nc",
        "1103_wind_0001.nc",
        "1104_wind_0001.nc",
        "1108_wind_0001.nc",
        "1117_wind_0001.nc",
        "1205_wind_0001.nc",
        "1206_wind_0001.nc",
        "1208_wind_0001.nc",
        "1213_wind_0001.nc",
        "1214_wind_0001.nc",
        "1305_wind_0001.nc",
        "1306_wind_0001.nc",
        "1311_wind_0001.nc",
        "1319_wind_0001.nc",
        "1329_wind_0001.nc",
        "1407_wind_0001.nc",
        "1409_wind_0001.nc",
        "1415_wind_0001.nc",
        "1510_wind_0001.nc",
        "1522_wind_0001.nc",
        "1604_wind_0001.nc",
        "1608_wind_0001.nc",
        "1622_wind_0001.nc",
        "1702_wind_0001.nc",
        "1707_wind_0001.nc",
        "1713_wind_0001.nc",
        "1714_wind_0001.nc",
        "1716_wind_0001.nc",
        "1720_wind_0001.nc",
        "1804_wind_0001.nc",
        "1809_wind_0001.nc",
        "1816_wind_0001.nc",
        "1822_wind_0001.nc",
        "1823_wind_0001.nc",
        "1907_wind_0001.nc",
        "2002_wind_0001.nc",
        "2007_wind_0001.nc",
        "2107_wind_0001.nc",
        "2109_wind_0001.nc",
        "2122_wind_0001.nc",
        "2203_wind_0001.nc",
        "2207_wind_0001.nc",
        "2209_wind_0001.nc",
        "2220_wind_0001.nc",
        "2222_wind_0001.nc",
        "2304_wind_0001.nc",
        "2309_wind_0001.nc",
        "2314_wind_0001.nc",
        "2402_wind_0001.nc",
        "2411_wind_0001.nc",
        "2423_wind_0001.nc",
        "2506_wind_0001.nc",
        "2516_wind_0001.nc",
        "2517_wind_0001.nc",
        "2518_wind_0001.nc",
        "2521_wind_0001.nc",
    ])

# Training files; keep the original split.
    train_files: List[str] = field(default_factory=lambda: [
       "1205_wind_0001.nc",
       "0602_wind_0001.nc",
       "1214_wind_0001.nc",
       "0103_wind_0001.nc",
       "2506_wind_0001.nc",
       "2107_wind_0001.nc",
       "0601_wind_0001.nc",
       "2002_wind_0001.nc",
       "1822_wind_0001.nc",
       "2411_wind_0001.nc",
       "9515_wind_0001.nc",
       "0212_wind_0001.nc",
       "1104_wind_0001.nc",
       "1622_wind_0001.nc",
       "0817_wind_0001.nc",
       "2518_wind_0001.nc",
       "0809_wind_0001.nc",
       "9404_wind_0001.nc",
       "0021_wind_0001.nc",
       "1011_wind_0001.nc",
       "0307_wind_0001.nc",
       "1907_wind_0001.nc",
       "9803_wind_0001.nc",
       "1306_wind_0001.nc",
       "2109_wind_0001.nc",
       "1415_wind_0001.nc",
       "2402_wind_0001.nc",
       "2220_wind_0001.nc",
       "2304_wind_0001.nc",
       "1809_wind_0001.nc",
       "9302_wind_0001.nc",
       "0104_wind_0001.nc",
       "1816_wind_0001.nc",
       "0107_wind_0001.nc",
       "0313_wind_0001.nc",
       "0801_wind_0001.nc",
       "0806_wind_0001.nc",
       "2521_wind_0001.nc",
       "9615_wind_0001.nc",
       "1108_wind_0001.nc",
       "9509_wind_0001.nc",
       "2122_wind_0001.nc",
       "9903_wind_0001.nc",
       "9914_wind_0001.nc",
       "2222_wind_0001.nc",
       "9505_wind_0001.nc",
       "0510_wind_0001.nc",
       "2007_wind_0001.nc",
       "1804_wind_0001.nc",
       "0904_wind_0001.nc",
       "9913_wind_0001.nc",
       "1714_wind_0001.nc",
       "2207_wind_0001.nc",
       "2516_wind_0001.nc",
       "2517_wind_0001.nc",
       "1409_wind_0001.nc",
       "0016_wind_0001.nc",
       "0915_wind_0001.nc",
       "1206_wind_0001.nc",
       "0218_wind_0001.nc",
       "2314_wind_0001.nc",
       "0906_wind_0001.nc",
       "1608_wind_0001.nc",
       "0907_wind_0001.nc",
       "0609_wind_0001.nc",
       "1702_wind_0001.nc",
       "0707_wind_0001.nc",
       "1319_wind_0001.nc",
       "9504_wind_0001.nc",
       "1208_wind_0001.nc",
       "0409_wind_0001.nc",
       "9318_wind_0001.nc",
       "1716_wind_0001.nc",
    ])

    # Validation files for early stopping and checkpoint selection.
    val_files: List[str] = field(default_factory=lambda: [
        "0013_wind_0001.nc",
        "1713_wind_0001.nc",
        "1707_wind_0001.nc",
        "9316_wind_0001.nc",
        "1604_wind_0001.nc",
        "1823_wind_0001.nc",
        "1720_wind_0001.nc",
        "0312_wind_0001.nc",
        "9713_wind_0001.nc",
        "1213_wind_0001.nc",
        "2309_wind_0001.nc",
        "1103_wind_0001.nc",
        "0812_wind_0001.nc",
        "0905_wind_0001.nc",
        "0214_wind_0001.nc",
        "0606_wind_0001.nc",
    ])

    # Held-out test files.
    test_files: List[str] = field(default_factory=lambda: [
        "1407_wind_0001.nc",
        "0913_wind_0001.nc",
        "1329_wind_0001.nc",
        "0518_wind_0001.nc",
        "9909_wind_0001.nc",
        "1510_wind_0001.nc",
        "2209_wind_0001.nc",
        "0116_wind_0001.nc",
        "0814_wind_0001.nc",
        "2423_wind_0001.nc",
        "1117_wind_0001.nc",
        "1003_wind_0001.nc",
        "1311_wind_0001.nc",
        "1522_wind_0001.nc",
        "2203_wind_0001.nc",
        "1305_wind_0001.nc",
    ])

    # Single-file mode only.
    # The remaining fraction is used for testing.
    train_ratio: float = 0.8
    val_ratio: float = 0.1

    # =====================
    # Graph construction and input variables.
    # =====================
    graph_build_mode: str = "mesh"
    graph_fallback_to_knn: bool = True
    neighbourhood_size: int = 5

    # =====================
    # Reference mesh and bathymetry.
    # =====================
    mesh_ref_file: str = "9302_wind_0001.nc"
    force_reference_h: bool = True
    mesh_match_atol_lonlat: float = 1e-6
    check_h_consistency: bool = False

    # Historical node features, stacked across snapshots.
    # Optional derived features:
    #   wind_speed         = sqrt(uwind^2 + vwind^2)
    #   delta_air_pressure = air_pressure(t) - air_pressure(t-1)
    #   delta_zeta         = zeta(t) - zeta(t-1)
    # Derived features are computed and normalized by the dataset module.
    node_var_observ: List[str] = field(default_factory=lambda: [
        "zeta",
        #"uwind",
        #"vwind",
        #"air_pressure",
        #"wind_speed",
        #"delta_air_pressure",
        #"delta_zeta",
        "h",
    ])

    # Future forcing at t+1 through t+future_wind_steps.
    # Wind components and air pressure.
    # Changing the inputs requires a compatible checkpoint or retraining.
    future_var_observ: List[str] = field(default_factory=lambda: [
        "uwind",
        "vwind",
        #"wind_speed",
        "air_pressure",
    ])

    # Water-level targets.
    # Multi-step targets include every future step:
    # [zeta(t+1), ..., zeta(t+output_horizon)].
    node_var_target: List[str] = field(default_factory=lambda: [
        "zeta",
    ])

    # Optional prediction of water-level increments.
    # When enabled with multi-step output, the head predicts:
    #   [Δzeta(t+1), Δzeta(t+2), ..., Δzeta(t+H)]
    # The forward pass accumulates the increments:
    #   [zeta(t+1), zeta(t+2), ..., zeta(t+H)]
    # H is output_horizon, normally equal to forward_time.
    predict_delta_zeta: bool = False
    multi_step_output: bool = True
    output_horizon: int = 1
    # Optional weights for multi-step supervision.
    # An empty or mismatched list gives equal weights to all steps.
    multi_step_loss_weights: List[float] = field(default_factory=lambda: 
                                                 [])
                                                 #[0.2, 0.3, 0.5])

    # =====================
    # Temporal encoder and GCN architecture.
    # =====================
    model_name: str = "temporal_conv_gcn"
    temporal_hidden_dim: int = 64
    temporal_num_layers: int = 2
    temporal_kernel_size: int = 3
    temporal_dropout: float = 0.10 #0.10
    temporal_use_positional_encoding: bool = True
    temporal_pool_mode: str = "last_mean"   # "last" / "mean" / "last_mean"


    # =====================
    # Future atmospheric forcing branch.
    # =====================
    # False: flatten the sequence and apply a linear projection.
    # True: encode the future sequence separately.
    # Fuse its representation with the historical branch.
    # Changing this option requires a compatible checkpoint.
    future_temporal_encoder: bool = True
    future_temporal_num_layers: int = 2
    future_temporal_kernel_size: int = 3
    future_temporal_dropout: float = 0.10
    future_temporal_use_positional_encoding: bool = True
    future_temporal_pool_mode: str = "last_mean"   # "last" / "mean" / "last_mean"

    # Output channels of the GCN layers.
    convolution_kernels: List[int] = field(default_factory=lambda: [
        64, 128, 128
    ]) #64
    gcn_dropout: float = 0.10
    gcn_use_residual: bool = True

    # =====================
    # Training hyperparameters.
    # =====================
    learning_rate: float = 5e-4 #5e-4
    max_epoches: int = 200

    data_shuffle_seed: int = 42
    train_shuffle: bool = True

    train_batch_size: int = 1
    test_batch_size: int = 1

    # =====================
    # Optional high-water loss weighting.
    # =====================
    use_peak_weight: bool = False
    under_penalty_beta: float = 0.0 #1.2 0.0 1.5
    peak_threshold_norm: float = 0.50 # Fallback for fixed-threshold mode.
    peak_threshold_mode: str = "quantile"   # "fixed" / "quantile"
    peak_threshold_quantile: float = 0.80
    peak_weight_alpha: float = 1.8 #1.8

    # =====================
    # Optional water-level change weighting.
    # =====================
    # Weight errors using the change from the current to the final target.
    # Intended for rapidly rising or falling water levels.
    use_delta_zeta_loss: bool = False
    delta_zeta_loss_weight: float = 0.00#0.25
    rapid_change_alpha: float = 2.0
    rapid_change_max_weight: float = 2.0

    # =====================
    # Checkpoint selection and early stopping.
    # =====================
    monitor_mode: str = "score" # val_rmse score
    lambda_peak: float = 0.45
    gamma_under: float = 0.80
    gamma_over: float = 0.15
    patience: int = 25

    # Training, validation, and prediction always use every mesh node.

    def __post_init__(self):
        if self.model_name not in ["temporal_conv_gcn", "tcn_gcn", "gru_gcn", "lstm_gcn"]:
            raise ValueError('model_name must be "temporal_conv_gcn" / "tcn_gcn" / "gru_gcn" / "lstm_gcn"')

        if self.graph_build_mode not in ["mesh", "knn"]:
            raise ValueError('graph_build_mode must be "mesh" or "knn"')

        if self.neighbourhood_size < 1:
            raise ValueError("neighbourhood_size must be >= 1")

        if self.temporal_kernel_size < 2:
            raise ValueError("temporal_kernel_size must be >= 2")
        if self.temporal_num_layers < 1:
            raise ValueError("temporal_num_layers must be >= 1")
        if self.temporal_hidden_dim < 1:
            raise ValueError("temporal_hidden_dim must be >= 1")
        if self.temporal_pool_mode not in ["last", "mean", "last_mean"]:
            raise ValueError('temporal_pool_mode must be "last" / "mean" / "last_mean"')

        if getattr(self, "future_temporal_encoder", False):
            if self.future_wind_steps < 1:
                raise ValueError("When future_temporal_encoder=True, future_wind_steps must be >= 1")
            if self.future_temporal_num_layers < 1:
                raise ValueError("future_temporal_num_layers must be >= 1")
            if self.future_temporal_kernel_size < 2:
                raise ValueError("future_temporal_kernel_size must be >= 2")
            if self.future_temporal_pool_mode not in ["last", "mean", "last_mean"]:
                raise ValueError('future_temporal_pool_mode must be "last" / "mean" / "last_mean"')

        if len(self.future_var_observ) < 1 and self.future_wind_steps > 0:
            raise ValueError("future_var_observ must not be empty when future_wind_steps > 0")
        if "h" in self.future_var_observ:
            raise ValueError("future_var_observ must not contain the static variable h")

        if getattr(self, "predict_delta_zeta", False):
            if "zeta" not in self.node_var_observ:
                raise ValueError("node_var_observ must include zeta when predict_delta_zeta=True")
            if self.node_var_target != ["zeta"]:
                raise ValueError('predict_delta_zeta=True only supports node_var_target=["zeta"]')

        if getattr(self, "multi_step_output", False):
            if self.node_var_target != ["zeta"]:
                raise ValueError('multi_step_output=True only supports node_var_target=["zeta"]')
            if int(getattr(self, "output_horizon", 0)) < 1:
                raise ValueError("output_horizon must be >= 1")
            if int(getattr(self, "output_horizon", 0)) != int(self.forward_time):
                raise ValueError("output_horizon must equal forward_time when multi_step_output=True")

        if self.delta_zeta_loss_weight < 0:
            raise ValueError("delta_zeta_loss_weight must be nonnegative")

        if self.peak_threshold_mode not in ["fixed", "quantile"]:
            raise ValueError('peak_threshold_mode must be "fixed" or "quantile"')
        if not (0.0 < self.peak_threshold_quantile < 1.0):
            raise ValueError('peak_threshold_quantile must be in (0, 1)')

        if self.use_multi_files:
            if not self.train_files or not self.val_files or not self.test_files:
                raise ValueError(
                    "Config.train_files, val_files, and test_files must be nonempty when use_multi_files=True.\n"
                    "Set all three file lists in config.py."
                )

            all_set = set(self.all_files)
            train_set = set(self.train_files)
            val_set = set(self.val_files)
            test_set = set(self.test_files)

            missing = (train_set | val_set | test_set) - all_set
            if missing:
                raise ValueError(
                    f"Split lists contain filenames not listed in all_files: {missing}"
                )

            if train_set & val_set:
                raise ValueError(f"train_files and val_files overlap: {train_set & val_set}")
            if train_set & test_set:
                raise ValueError(f"train_files and test_files overlap: {train_set & test_set}")
            if val_set & test_set:
                raise ValueError(f"val_files and test_files overlap: {val_set & test_set}")

        else:
            if not (0.0 <= self.train_ratio < 1.0):
                raise ValueError("train_ratio must be in [0, 1) in single-file mode.")
            if not (0.0 <= self.val_ratio < 1.0):
                raise ValueError("val_ratio must be in [0, 1) in single-file mode.")
            if self.train_ratio + self.val_ratio >= 1.0:
                raise ValueError("train_ratio + val_ratio must be less than 1.0 in single-file mode.")

            self.train_files = []
            self.val_files = []
            self.test_files = []
