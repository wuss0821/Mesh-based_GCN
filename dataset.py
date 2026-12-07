"""FVCOM data loading, normalization, graphs, and sliding windows."""
import os
import pickle
import copy
import re
from typing import List, Tuple

import netCDF4 as nc
import numpy as np
if not hasattr(np, 'bool'):
    np.bool = bool
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

from config import Config


def _clone_config_like(config):
    """Deep-copy the configuration, with an attribute-copy fallback."""
    try:
        return copy.deepcopy(config)
    except Exception:
        cfg_single = Config()
        for k, v in vars(config).items():
            setattr(cfg_single, k, v)
        return cfg_single


def _reorder_time_first(var):
    """Return a 2D NetCDF variable in [time, other] order."""
    arr = var[:]
    dims = var.dimensions
    if 'time' not in dims:
        raise ValueError(f"Variable {var.name} has no 'time' dimension, dims={dims}")

    if len(dims) != 2:
        raise ValueError(f"Variable {var.name} is not 2D: dims={dims}")

    time_axis = dims.index('time')
    if time_axis == 0:
        return np.array(arr)
    else:
        return np.transpose(arr, (1, 0))




def _extract_numeric_prefix_from_fname(fname: str) -> str:
    """Extract the leading event code from an FVCOM filename."""
    stem = os.path.basename(fname)
    m = re.match(r"^(\d+)", stem)
    if m is None:
        raise ValueError(f"Cannot extract a numeric prefix from filename: {fname}")
    return m.group(1)


def _extract_year_2d_from_fname(fname: str) -> str:
    """Extract the two-digit year from an FVCOM event filename."""
    prefix = _extract_numeric_prefix_from_fname(fname)
    if len(prefix) < 2:
        raise ValueError(f"Filename prefix must contain at least two digits to identify the year: {fname}")
    return prefix[:2]


def _get_air_press_candidate_paths(config: Config, fvcom_fname: str):
    """Try event-specific pressure first, then the yearly pressure file."""
    prefix = _extract_numeric_prefix_from_fname(fvcom_fname)
    yy = prefix[:2]
    root = getattr(config, "air_press_root_dir", config.data_dir)
    suffix = getattr(config, "air_press_file_suffix", "_air_press.nc")
    use_subdir = getattr(config, "air_press_use_year_subdir", True)

    names = [f"{prefix}{suffix}"]
    if yy != prefix:
        names.append(f"{yy}{suffix}")

    candidates = []
    for name in names:
        if use_subdir:
            candidates.append(os.path.join(root, yy, name))
        else:
            candidates.append(os.path.join(root, name))

    # Remove duplicates without changing order.
    uniq = []
    seen = set()
    for p in candidates:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def _get_air_press_path(config: Config, fvcom_fname: str) -> str:
    candidates = _get_air_press_candidate_paths(config, fvcom_fname)
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "No matching pressure file found. Tried: " + " | ".join(candidates)
    )


def _match_time_indices_nearest(src_time: np.ndarray, target_time: np.ndarray, tol_days: float):
    """Match each target time to its nearest source time within tolerance. Return indices and absolute time offsets."""
    src_time = np.asarray(src_time, dtype=np.float64).reshape(-1)
    target_time = np.asarray(target_time, dtype=np.float64).reshape(-1)

    if src_time.size == 0:
        raise ValueError("Cannot match times: the source time series is empty.")

    order = np.argsort(src_time)
    src_sorted = src_time[order]

    pos = np.searchsorted(src_sorted, target_time, side="left")
    pos_r = np.clip(pos, 0, len(src_sorted) - 1)
    pos_l = np.clip(pos - 1, 0, len(src_sorted) - 1)

    d_r = np.abs(src_sorted[pos_r] - target_time)
    d_l = np.abs(src_sorted[pos_l] - target_time)

    choose_l = d_l <= d_r
    best_pos = np.where(choose_l, pos_l, pos_r)
    best_idx = order[best_pos]

    best_diff = np.abs(src_time[best_idx] - target_time)

    bad = best_diff > tol_days
    if np.any(bad):
        bad_i = np.where(bad)[0][:10]
        raise ValueError(
            "Pressure and FVCOM time alignment exceeds tolerance."
            f" {bad.sum()} timestamps exceed tolerance; example target indices={bad_i.tolist()};"
            f" max_diff_days={best_diff.max():.6e}"
        )

    return best_idx, best_diff


def _load_air_pressure_aligned(config: Config, fvcom_fname: str, fvcom_time: np.ndarray, num_nodes: int):
    """Load event/year pressure and align it to FVCOM times; return [time, node]."""
    ap_path = _get_air_press_path(config, fvcom_fname)

    var_name = getattr(config, "air_press_var_name", "air_pressure")
    tol_days = float(getattr(config, "air_press_time_tol_days", 5e-4))

    ds_ap = nc.Dataset(ap_path)
    try:
        if var_name not in ds_ap.variables:
            raise KeyError(f"{ap_path} has no variable {var_name}")

        ap = _reorder_time_first(ds_ap.variables[var_name]).astype(np.float32)
        ap_time = np.array(ds_ap.variables["time"][:], dtype=np.float64).squeeze()
    finally:
        ds_ap.close()

    if ap.ndim != 2:
        raise ValueError(f"air_pressure must be 2D [time, node]; got shape={ap.shape}")

    if ap.shape[1] != num_nodes:
        raise ValueError(
            f"Pressure and FVCOM node counts do not match: "
            f"air_pressure nodes={ap.shape[1]}, fvcom nodes={num_nodes}"
        )

    # Fast path for matching time arrays.
    if ap.shape[0] == len(fvcom_time):
        if np.allclose(ap_time, fvcom_time, atol=tol_days, rtol=0.0):
            print(
                f"[air_pressure] {os.path.basename(fvcom_fname)} <- {ap_path} | "
                f"aligned matching time arrays directly"
            )
            return ap

    best_idx, best_diff = _match_time_indices_nearest(
        src_time=ap_time,
        target_time=fvcom_time,
        tol_days=tol_days
    )

    ap_aligned = ap[best_idx, :]

    print(
        f"[air_pressure] {os.path.basename(fvcom_fname)} <- {ap_path} | "
        f"matched_steps={len(fvcom_time)} | max_dt={best_diff.max():.6e} day | "
        f"mean_dt={best_diff.mean():.6e} day"
    )

    return ap_aligned


def _time_diff_first_zero(arr: np.ndarray) -> np.ndarray:
    """Difference along time, setting the first difference to zero."""
    arr = np.asarray(arr, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    if arr.shape[0] > 1:
        out[1:, :] = arr[1:, :] - arr[:-1, :]
    return out


def _add_derived_time_node_features(data: dict) -> dict:
    """Derive wind speed and first differences of water level and pressure before normalization."""
    if "uwind" in data and "vwind" in data:
        data["wind_speed"] = np.sqrt(
            data["uwind"].astype(np.float32) ** 2
            + data["vwind"].astype(np.float32) ** 2
        ).astype(np.float32)

    if "zeta" in data:
        data["delta_zeta"] = _time_diff_first_zero(data["zeta"])

    if "air_pressure" in data:
        data["delta_air_pressure"] = _time_diff_first_zero(data["air_pressure"])

    return data


def _get_future_var_names(config: Config):
    # Legacy default: future wind components only.
    return list(getattr(config, "future_var_observ", ["uwind", "vwind"]))


def _get_future_forcing_features(t: int, raw_data: dict, config: Config) -> torch.Tensor:
    """Stack future forcing in time-major order; return [nodes, steps * variables]."""
    fw = int(getattr(config, "future_wind_steps", 0))
    future_vars = _get_future_var_names(config)
    if fw <= 0 or len(future_vars) == 0:
        return None

    norm_suffix = "_n" if config.normalization != "none" else ""
    max_t = int(raw_data["zeta"].shape[0])

    future_list = []
    for k in range(1, fw + 1):
        tt = min(t + k, max_t - 1)
        for var_name in future_vars:
            key = var_name + norm_suffix
            if key not in raw_data:
                raise KeyError(
                    f"future_var_observ includes {var_name}, but raw_data has no key {key}. "
                    f"Check that load_fvcom_data/normalise_data generates this variable."
                )
            future_list.append(raw_data[key][tt, :])

    future_arr = np.stack(future_list, axis=0).T
    return torch.tensor(future_arr, dtype=torch.float32)


def _is_multi_step_output(config: Config) -> bool:
    return bool(getattr(config, "multi_step_output", False))


def _get_output_horizon(config: Config) -> int:
    if _is_multi_step_output(config):
        return int(getattr(config, "output_horizon", getattr(config, "forward_time", 1)))
    return 1


def get_target_graph_data(t: int, raw_data: dict, config: Config) -> torch.Tensor:
    """Build direct water-level targets: [nodes, 1] or [nodes, output_horizon]. Multi-step mode requires zeta as the only target."""
    ft = int(config.forward_time)
    if not _is_multi_step_output(config):
        return get_torch_graph_data(t + ft, raw_data, config, "target")

    H = _get_output_horizon(config)
    if list(config.node_var_target) != ["zeta"]:
        raise ValueError('multi_step_output=True only supports node_var_target=["zeta"]')

    y_list = []
    for k in range(1, H + 1):
        y_list.append(get_torch_graph_data(t + k, raw_data, config, "target"))
    return torch.cat(y_list, dim=-1)


def load_fvcom_data(config: Config):
    """Load one FVCOM event, average element winds onto nodes, and optionally replace bathymetry after checking reference coordinates."""
    data_fullpath = os.path.join(config.data_dir, config.data_fname)
    ds = nc.Dataset(data_fullpath)

    lon = np.array(ds.variables['lon'][:], dtype=np.float32).squeeze()
    lat = np.array(ds.variables['lat'][:], dtype=np.float32).squeeze()
    h = np.array(ds.variables['h'][:], dtype=np.float32).squeeze()
    time = np.array(ds.variables['time'][:], dtype=np.float32).squeeze()

    zeta_var = ds.variables['zeta']
    zeta = _reorder_time_first(zeta_var).astype(np.float32)

    uwind_var = ds.variables['uwind_speed']
    vwind_var = ds.variables['vwind_speed']
    uwind_elem = _reorder_time_first(uwind_var).astype(np.float32)
    vwind_elem = _reorder_time_first(vwind_var).astype(np.float32)

    nv_var = ds.variables['nv']
    nv_raw = np.array(nv_var[:], dtype=np.int64)
    nv_dims = nv_var.dimensions

    if len(nv_dims) != 2:
        raise ValueError(f"nv variable must be 2D, got dims={nv_dims}")

    nele_axis = nv_dims.index('nele')
    if nele_axis == 0:
        nv = nv_raw
    else:
        nv = np.transpose(nv_raw, (1, 0))

    nv = nv - 1  # Convert connectivity to zero-based indices.
    ds.close()

    # Optionally use reference bathymetry.
    if getattr(config, "force_reference_h", False):
        ref_fname = getattr(config, "mesh_ref_file", None)
        if ref_fname is None:
            raise ValueError("config.mesh_ref_file is required when force_reference_h=True")

        ref_path = os.path.join(config.data_dir, ref_fname)
        if not os.path.exists(ref_path):
            raise FileNotFoundError(f"Reference mesh file not found: {ref_path}")

        ds_ref = nc.Dataset(ref_path)
        lon_ref = np.array(ds_ref.variables['lon'][:], dtype=np.float32).squeeze()
        lat_ref = np.array(ds_ref.variables['lat'][:], dtype=np.float32).squeeze()
        h_ref = np.array(ds_ref.variables['h'][:], dtype=np.float32).squeeze()
        ds_ref.close()

        if lon.shape != lon_ref.shape or lat.shape != lat_ref.shape or h.shape != h_ref.shape:
            raise ValueError(
                f"Node dimensions differ between {config.data_fname} and {ref_fname}; cannot apply reference bathymetry."
            )

        atol_lonlat = getattr(config, "mesh_match_atol_lonlat", 1e-6)
        if not np.allclose(lon, lon_ref, atol=atol_lonlat, rtol=0.0):
            raise ValueError(f"Longitude mismatch between {config.data_fname} and reference {ref_fname}.")
        if not np.allclose(lat, lat_ref, atol=atol_lonlat, rtol=0.0):
            raise ValueError(f"Latitude mismatch between {config.data_fname} and reference {ref_fname}.")

        # Replace event bathymetry with the reference values.
        h = h_ref.copy()

    num_time, num_nodes = zeta.shape
    _, num_elems = uwind_elem.shape

    use_air_pressure = (
        bool(getattr(config, "use_air_pressure", False))
        or ("air_pressure" in getattr(config, "node_var_observ", []))
        or ("delta_air_pressure" in getattr(config, "node_var_observ", []))
        or ("air_pressure" in getattr(config, "future_var_observ", []))
    )

    air_pressure = None
    if use_air_pressure:
        air_pressure = _load_air_pressure_aligned(
            config=config,
            fvcom_fname=config.data_fname,
            fvcom_time=time,
            num_nodes=num_nodes,
        )

    if np.any(nv < 0) or np.any(nv >= num_nodes):
        raise ValueError(f"nv index out of range: max={nv.max()}, num_nodes={num_nodes}")

    # Map element winds to nodes by averaging adjacent elements.
    uwind_node_sum = np.zeros((num_time, num_nodes), dtype=np.float32)
    vwind_node_sum = np.zeros((num_time, num_nodes), dtype=np.float32)
    count_node = np.zeros(num_nodes, dtype=np.int64)

    for e in range(num_elems):
        nodes = nv[e, :]
        count_node[nodes] += 1

        uw_e = uwind_elem[:, e]
        vw_e = vwind_elem[:, e]
        for n in nodes:
            uwind_node_sum[:, n] += uw_e
            vwind_node_sum[:, n] += vw_e

    count_node[count_node == 0] = 1
    uwind_node = uwind_node_sum / count_node[None, :]
    vwind_node = vwind_node_sum / count_node[None, :]

    data = {
        'lon': lon,
        'lat': lat,
        'h': h,
        't': time,
        'zeta': zeta,
        'uwind': uwind_node,
        'vwind': vwind_node,
        'nv': nv,
    }
    if air_pressure is not None:
        data['air_pressure'] = air_pressure

    # Compute optional derived physical features.
    data = _add_derived_time_node_features(data)
    return data


def load_multi_fvcom_data(config: Config, fn_list: List[str]):
    """Concatenate training records for scaler fitting only. Check mesh consistency; sample windows are subsequently built within individual files."""
    if fn_list is None or len(fn_list) == 0:
        raise ValueError("load_multi_fvcom_data: fn_list is empty.")

    atol_lonlat = getattr(config, "mesh_match_atol_lonlat", 1e-6)
    check_h_consistency = getattr(config, "check_h_consistency", False)

    merged = None
    base_fname = None

    def _max_abs_diff(a, b):
        return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))

    for fname in fn_list:
        cfg_single = _clone_config_like(config)
        cfg_single.data_fname = fname

        data_i = load_fvcom_data(cfg_single)

        if merged is None:
            merged = data_i
            base_fname = fname
            print(
                f"[load_multi_fvcom_data] reference file: {fname}, "
                f"nodes = {merged['lon'].shape[0]}, "
                f"time = {merged['zeta'].shape[0]}"
            )
            continue

        # Check array shapes.
        if merged["lon"].shape != data_i["lon"].shape:
            raise ValueError(
                f"Cannot concatenate files: longitude shape mismatch between {fname} and {base_fname}; "
                f"base={merged['lon'].shape}, current={data_i['lon'].shape}"
            )
        if merged["lat"].shape != data_i["lat"].shape:
            raise ValueError(
                f"Cannot concatenate files: latitude shape mismatch between {fname} and {base_fname}; "
                f"base={merged['lat'].shape}, current={data_i['lat'].shape}"
            )

        # Check node coordinates.
        same_lon = np.allclose(merged["lon"], data_i["lon"], atol=atol_lonlat, rtol=0.0)
        same_lat = np.allclose(merged["lat"], data_i["lat"], atol=atol_lonlat, rtol=0.0)

        if not same_lon or not same_lat:
            lon_diff = _max_abs_diff(merged["lon"], data_i["lon"])
            lat_diff = _max_abs_diff(merged["lat"], data_i["lat"])
            raise ValueError(
                f"Cannot concatenate files: coordinate mismatch between {fname} and {base_fname}. "
                f" max|lon_diff|={lon_diff:.3e}, max|lat_diff|={lat_diff:.3e}"
            )

        # Optionally check bathymetry.
        if check_h_consistency:
            if merged["h"].shape != data_i["h"].shape:
                raise ValueError(
                    f"Cannot concatenate files: bathymetry shape mismatch between {fname} and {base_fname}; "
                    f"base={merged['h'].shape}, current={data_i['h'].shape}"
                )
            same_h = np.allclose(merged["h"], data_i["h"], atol=1e-5, rtol=0.0)
            if not same_h:
                h_diff = _max_abs_diff(merged["h"], data_i["h"])
                raise ValueError(
                    f"Cannot concatenate files: bathymetry mismatch between {fname} and {base_fname}. "
                    f" max|h_diff|={h_diff:.3e}"
                )

        # Concatenate along time.
        concat_keys = ["zeta", "uwind", "vwind", "wind_speed", "delta_zeta", "t"]
        if "air_pressure" in merged and "air_pressure" in data_i:
            concat_keys.append("air_pressure")
        if "delta_air_pressure" in merged and "delta_air_pressure" in data_i:
            concat_keys.append("delta_air_pressure")

        for key in concat_keys:
            merged[key] = np.concatenate([merged[key], data_i[key]], axis=0)

        print(
            f"[load_multi_fvcom_data] concatenated file: {fname}, "
            f"total time records = {merged['zeta'].shape[0]}"
        )

    return merged



def normalise_data(
    data: dict,
    save_path: str = 'normalizers_fvcom.pkl',
    normalizers: dict = None
):
    """Fit per-node MinMax scalers only when none are supplied; otherwise transform. Scale bathymetry across nodes and broadcast over time."""
    fit_mode = normalizers is None
    if fit_mode:
        normalizers = {}

    time_node_vars = [
        k for k in [
            'zeta', 'uwind', 'vwind', 'air_pressure',
            'wind_speed', 'delta_zeta', 'delta_air_pressure'
        ] if k in data
    ]
    for k in time_node_vars:
        assert k + "_n" not in data, f"{k} already normalised"
        arr = data[k]

        if fit_mode:
            scaler = MinMaxScaler()
            data[k + "_n"] = scaler.fit_transform(arr)
            data[k + "_normalizer"] = scaler
            normalizers[k + "_normalizer"] = scaler
        else:
            scaler = normalizers[k + "_normalizer"]
            data[k + "_n"] = scaler.transform(arr)
            data[k + "_normalizer"] = scaler

    assert 'h_n' not in data
    h = data['h']

    if fit_mode:
        scaler_h = MinMaxScaler()
        h_n = scaler_h.fit_transform(h.reshape(-1, 1)).reshape(1, -1)
        normalizers['h_normalizer'] = scaler_h
    else:
        scaler_h = normalizers['h_normalizer']
        h_n = scaler_h.transform(h.reshape(-1, 1)).reshape(1, -1)

    T = data['zeta'].shape[0]
    h_n_time = np.repeat(h_n, T, axis=0)
    data['h_n'] = h_n_time
    data['h_normalizer'] = scaler_h

    if fit_mode and save_path is not None:
        with open(save_path, 'wb') as f:
            pickle.dump(normalizers, f)

    return data, normalizers


def _build_torch_graph_knn(data: dict, config: Config):
    """Build a coordinate-based k-nearest-neighbour graph for fallback or comparison."""
    lon = data['lon']
    lat = data['lat']
    coords = np.vstack((lon, lat)).T

    nbrs = NearestNeighbors(
        n_neighbors=config.neighbourhood_size + 1,
        algorithm='ball_tree'
    ).fit(coords)

    _, indices = nbrs.kneighbors(coords)

    edge_index = []
    num_nodes = indices.shape[0]
    for i in range(num_nodes):
        for j in range(1, indices.shape[1]):
            edge_index.append((i, indices[i, j]))

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    return edge_index


def _build_torch_graph_mesh(data: dict, config: Config):
    """Create bidirectional edges between the nodes of each FVCOM mesh element."""
    if 'nv' not in data:
        raise KeyError("Missing 'nv' in data; cannot build a mesh-connectivity graph.")

    nv = np.asarray(data['nv'], dtype=np.int64)
    num_nodes = int(len(data['lon']))

    if nv.ndim != 2:
        raise ValueError(f"nv must be a 2D array; got shape={nv.shape}")

    edge_set = set()
    invalid_elem_cnt = 0

    for elem in nv:
        # Remove duplicate and invalid nodes.
        nodes = []
        for v in elem.tolist():
            vv = int(v)
            if 0 <= vv < num_nodes:
                nodes.append(vv)

        nodes = sorted(set(nodes))
        if len(nodes) < 2:
            invalid_elem_cnt += 1
            continue

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a = nodes[i]
                b = nodes[j]
                if a == b:
                    continue
                edge_set.add((a, b))
                edge_set.add((b, a))

    if not edge_set:
        raise ValueError("No valid graph edges could be constructed from nv.")

    edge_index = torch.tensor(sorted(edge_set), dtype=torch.long).t().contiguous()

    if invalid_elem_cnt > 0:
        print(f"[WARN] build_torch_graph(mesh): Skipped {invalid_elem_cnt} invalid elements.")

    return edge_index


def build_torch_graph(data: dict, config: Config):
    """Build a mesh-connectivity or coordinate-based kNN graph."""
    mode = getattr(config, 'graph_build_mode', 'mesh')

    if mode == 'knn':
        edge_index = _build_torch_graph_knn(data, config)
        return edge_index

    if mode == 'mesh':
        try:
            edge_index = _build_torch_graph_mesh(data, config)
            return edge_index
        except Exception as e:
            if getattr(config, 'graph_fallback_to_knn', True):
                print(f"[WARN] Mesh graph construction failed; falling back to KNN. Reason: {e}")
                edge_index = _build_torch_graph_knn(data, config)
                return edge_index
            raise

    raise ValueError(f"Unknown graph_build_mode={mode}; expected 'mesh' or 'knn'")



def get_torch_graph_data(t: int, data: dict, config: Config, feature_set: str):
    """Return the selected node features at time t as a [nodes, features] tensor."""
    normalize_suffix = "_n" if config.normalization != "none" else ""

    if feature_set.lower() in ["observe", "x"]:
        variable_names = config.node_var_observ
    elif feature_set.lower() in ["target", "y"]:
        variable_names = config.node_var_target
    else:
        raise ValueError("feature_set must be 'observe' or 'target'")

    arr_list = []
    for k in variable_names:
        key = k + normalize_suffix
        arr_list.append(data[key][t, :])

    x = torch.tensor(np.stack(arr_list, axis=0), dtype=torch.float32).T
    return x


class MyGraphDataset:
    """Build within-file samples using newest-first historical features and future targets."""
    def __init__(self, raw_data: dict, config: Config, mode: str = "train"):
        self.raw_data = raw_data
        self.config = config
        self.graph_edge_index = build_torch_graph(raw_data, config)

        self.max_t = raw_data["zeta"].shape[0]

        ss = config.snapshots
        ft = config.forward_time
        fw = getattr(config, "future_wind_steps", 0)
        self.horizon = max(ft, fw, _get_output_horizon(config))

        if config.use_multi_files:
            raise RuntimeError("MyGraphDataset should not be used when use_multi_files=True")

        train_end = int(self.max_t * config.train_ratio)
        val_end = int(self.max_t * (config.train_ratio + config.val_ratio))

        if mode == "train":
            t0_conf, t1_conf = 0, train_end
        elif mode == "val":
            t0_conf, t1_conf = train_end, val_end
        elif mode == "test":
            t0_conf, t1_conf = val_end, self.max_t
        else:
            raise ValueError("mode must be 'train' / 'val' / 'test'")

        t0_eff = max(t0_conf, ss - 1)
        t1_eff = min(t1_conf, self.max_t - self.horizon - 1)

        if t1_eff < t0_eff:
            self.t0 = 0
            self.t1 = 0
            self._length = 0
        else:
            self.t0 = t0_eff
            self.t1 = t1_eff
            self._length = self.t1 - self.t0 + 1

    def __getitem__(self, idx: int):
        ss = self.config.snapshots
        ft = self.config.forward_time
        fw = getattr(self.config, "future_wind_steps", 0)

        t = self.t0 + idx

        x_list = []
        for ti in range(t, t - ss, -1):
            x_ti = get_torch_graph_data(ti, self.raw_data, self.config, "observe")
            x_list.append(x_ti)
        x = torch.cat(x_list, dim=-1)

        if fw > 0:
            future_feat = _get_future_forcing_features(t, self.raw_data, self.config)
            if future_feat is not None:
                x = torch.cat([x, future_feat], dim=-1)

        data = Data(x=x, edge_index=self.graph_edge_index)

        y = get_target_graph_data(t, self.raw_data, self.config)
        y_base = get_torch_graph_data(t, self.raw_data, self.config, "target")
        data.y = y
        data.y_base = y_base  # Current water level for the optional change-weighted loss.
        data.t_idx = torch.tensor([t], dtype=torch.long)
        return data

    def __len__(self):
        return self._length


class MultiTyphoonDataset:
    """Build event-level samples without allowing input or target windows to cross file boundaries."""
    def __init__(self, raw_data_list: list, config: Config, mode: str = "train"):
        self.raw_data_list = raw_data_list
        self.config = config
        self.mode = mode

        self.graph_edge_indices = []
        for data in self.raw_data_list:
            edge_index = build_torch_graph(data, config)
            self.graph_edge_indices.append(edge_index)

        self.samples = []

        ss = config.snapshots
        ft = config.forward_time
        fw = getattr(config, "future_wind_steps", 0)
        horizon = max(ft, fw, _get_output_horizon(config))

        for file_idx, data in enumerate(self.raw_data_list):
            T = data["zeta"].shape[0]
            for t in range(T):
                if t - ss + 1 < 0:
                    continue
                if t + horizon >= T:
                    continue
                self.samples.append((file_idx, t))

        print(
            f"[MultiTyphoonDataset] mode={mode}, "
            f"files={len(self.raw_data_list)}, samples={len(self.samples)}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        ss = self.config.snapshots
        ft = self.config.forward_time
        fw = getattr(self.config, "future_wind_steps", 0)

        file_idx, t = self.samples[idx]
        raw_data = self.raw_data_list[file_idx]
        edge_index = self.graph_edge_indices[file_idx]
        max_t = raw_data["zeta"].shape[0]

        x_list = []
        for ti in range(t, t - ss, -1):
            x_ti = get_torch_graph_data(ti, raw_data, self.config, "observe")
            x_list.append(x_ti)
        x = torch.cat(x_list, dim=-1)

        if fw > 0:
            future_feat = _get_future_forcing_features(t, raw_data, self.config)
            if future_feat is not None:
                x = torch.cat([x, future_feat], dim=-1)

        y = get_target_graph_data(t, raw_data, self.config)
        y_base = get_torch_graph_data(t, raw_data, self.config, "target")

        data = Data(x=x, edge_index=edge_index)
        data.y = y
        data.y_base = y_base
        data.t_idx = torch.tensor([t], dtype=torch.long)
        return data


def get_data_loader(raw_data: dict, mode: str, config: Config):
    if mode == "train":
        dataset = MyGraphDataset(raw_data, config, mode="train")
        batch_size = config.train_batch_size
        shuffle = config.train_shuffle
    elif mode == "val":
        dataset = MyGraphDataset(raw_data, config, mode="val")
        batch_size = config.test_batch_size
        shuffle = False
    elif mode == "test":
        dataset = MyGraphDataset(raw_data, config, mode="test")
        batch_size = config.test_batch_size
        shuffle = False
    else:
        raise ValueError("mode must be 'train' / 'val' / 'test'")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def _load_and_normalize_file_list(
    config: Config,
    file_list: List[str],
    normalizers: dict = None
):
    raw_list = []
    for fname in file_list:
        cfg_single = _clone_config_like(config)
        cfg_single.data_fname = fname
        data_i = load_fvcom_data(cfg_single)

        if config.normalization == "norm_01":
            raw_i, _ = normalise_data(
                data_i,
                save_path=None,
                normalizers=normalizers
            )
        else:
            raw_i = data_i
        raw_list.append(raw_i)
    return raw_list


def prepare_train_val_test_dataloaders(config: Config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Prepare split loaders. Fit scalers on training records only; use event-file splits in multi-file mode and chronological splits in single-file mode."""
    # Multi-file mode.
    if getattr(config, "use_multi_files", False):
        if not config.train_files:
            raise ValueError("config.train_files is empty while use_multi_files=True")
        if not config.val_files:
            raise ValueError("config.val_files is empty while use_multi_files=True")
        if not config.test_files:
            raise ValueError("config.test_files is empty while use_multi_files=True")

        # Fit scalers using training records only.
        train_merged = load_multi_fvcom_data(config, config.train_files)

        if config.normalization == "norm_01":
            _, normalizers = normalise_data(
                train_merged,
                save_path="normalizers_fvcom_train.pkl",
                normalizers=None
            )
        elif config.normalization == "none":
            normalizers = None
        else:
            raise ValueError("normalization must be 'norm_01' or 'none'")

        # Transform each split with the training scalers.
        train_raw_list = _load_and_normalize_file_list(config, config.train_files, normalizers)
        val_raw_list = _load_and_normalize_file_list(config, config.val_files, normalizers)
        test_raw_list = _load_and_normalize_file_list(config, config.test_files, normalizers)

        train_dataset = MultiTyphoonDataset(train_raw_list, config, mode="train")
        val_dataset = MultiTyphoonDataset(val_raw_list, config, mode="val")
        test_dataset = MultiTyphoonDataset(test_raw_list, config, mode="test")

        train_dl = DataLoader(
            train_dataset,
            batch_size=config.train_batch_size,
            shuffle=config.train_shuffle
        )
        val_dl = DataLoader(
            val_dataset,
            batch_size=config.test_batch_size,
            shuffle=False
        )
        test_dl = DataLoader(
            test_dataset,
            batch_size=config.test_batch_size,
            shuffle=False
        )
        return train_dl, val_dl, test_dl

    # Single-file mode.
    data = load_fvcom_data(config)

    if config.normalization == "norm_01":
        raw_data, _ = normalise_data(
            data,
            save_path="normalizers_fvcom.pkl",
            normalizers=None
        )
    elif config.normalization == "none":
        raw_data = data
    else:
        raise ValueError("normalization must be 'norm_01' or 'none'")

    train_dl = get_data_loader(raw_data, "train", config)
    val_dl = get_data_loader(raw_data, "val", config)
    test_dl = get_data_loader(raw_data, "test", config)

    return train_dl, val_dl, test_dl



def get_observation_feature_dim(config: Config) -> int:
    return len(config.node_var_observ)


def get_base_input_dim(config: Config) -> int:
    return len(config.node_var_observ) * config.snapshots


def get_future_input_dim(config: Config) -> int:
    return len(_get_future_var_names(config)) * int(getattr(config, "future_wind_steps", 0))


def get_total_input_dim(config: Config) -> int:
    return get_base_input_dim(config) + get_future_input_dim(config)
