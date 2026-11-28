#!/usr/bin/env python3
"""
Clean re-run of the traffic experiments (Chapter 5).

Fixes relative to the original scripts:
  1. Splits the LABELLED data first (70/15/15, stratified); SMOTE touches the training split only.
  2. Validation and test keep the natural class distribution.
  3. Calibration (log-prior shift) and the benign threshold use VALIDATION priors only.
  4. No noise is ever added to predictions. Every model is scored on its raw output.
  5. All deep models share one configuration (no per-model handicaps); hybrid components
     are identical to the standalone TabTransformer and MLP-Mixer baselines.
  6. Adds classical baselines: Decision Tree, Random Forest, XGBoost, LightGBM.
  7. Saves per-seed metrics, predictions and confusion matrices, so paired tests are possible.
  8. Reports the class distribution, a rule-recovery test (shallow decision tree) and an
     optional "no label-defining features" run to measure label/feature circularity.
  9. Optional SHAP on the FULL calibrated hybrid pipeline (not a single component).

Input : labeled_darknet_dataset.csv  (output of label_flows.py, BEFORE SMOTE)
Output: ./results_clean/

Usage examples:
  python clean_traffic_rerun.py --data labeled_darknet_dataset.csv
  python clean_traffic_rerun.py --data labeled_darknet_dataset.csv --drop_label_features
  python clean_traffic_rerun.py --data labeled_darknet_dataset.csv --skip_dl          # fast: trees only
  python clean_traffic_rerun.py --data labeled_darknet_dataset.csv --shap             # adds SHAP (slow)
"""
import argparse, glob, json, os, sys, time, random, warnings, pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, roc_auc_score,
                             average_precision_score, precision_recall_fscore_support, confusion_matrix,
                             recall_score, precision_score)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings("ignore")

# ============================ EDIT ME IN PYCHARM ============================
# When you press Run with NO command-line arguments, these values are used.
# Running from a terminal with flags (e.g. --cv kfold) overrides them.
CONFIG = {
    "data": "labeled_flows_groundtruth.csv",   # input dataset
    "out": "results_gt",                        # output folder
    # Revision set: the hybrid + five deep baselines (same training recipe; the hybrid needs
    # TabTransformer and MLP-Mixer), plus the tree baselines.
    "models": ["Hybrid_calibrated", "TabTransformer", "MLP-Mixer", "FT-Transformer", "CNN", "BiLSTM", "DNN",
               "XGBoost", "RandomForest", "LightGBM", "CatBoost", "J48", "DecisionTree_depth6"],
    "cv": "both",                               # "seeds", "kfold", or "both"
    "kfold": 5,
    "seeds": [42, 142, 242, 342, 442],
    "full_xai": True,                           # SHAP + LIME + feature ablation
    "behavioural_names": False,
    "epochs": 150,          # full training; early stopping on val macro-F1 ends it once it plateaus
    "patience": 20,         # epochs without val improvement before early stopping (raised for full runs)
    "dpi": 600,
    "fontscale": 1.0,
    "page_width_in": 5.1,   # Springer A4 portrait text width; figures are built to this; dense multi-panel ones may run a little wider and downscale cleanly at 600 DPI
    "shap_n": 500,
    "device": "auto",       # "auto" uses the GPU if one is present, else CPU; force with "cpu" or "cuda"
    # ---- additional analyses ----
    # note: set "cv" above to "tor_i2p" to train on Tor and test on I2P (distribution shift)
    "morphed_file": "flows_morphed.csv",   # obfuscation-morphed copy of the flows (prepare_augmentation.py)
    "robustness": True,     # evaluate every model on clean vs obfuscation-morphed test
    "augment_train": False, # leave False: the headline run is clean-trained
    "robustness_augmented": True,  # in the SAME run, add an obfuscation-aware (train on clean+morphed)
                                   # pass on the seed splits, so the robustness table shows whether
                                   # training on morphed data recovers performance (the literature fix)
    "imbalance_ablation": True,   # SMOTE-only vs loss-only vs both vs none, first split
    "threshold_sweep": True,      # benign-threshold FPR/recall trade-off for the hybrid
    "cic_file": "cic_tor_detection.csv",   # CIC Tor-vs-NonTor sanity check (prepare_augmentation.py)
    "cic_sanity": True,
    # ---- revision additions (round 2) ----
    "calibration": True,          # post-hoc temperature scaling + isotonic regression, ECE before/after
    "distribution_shift": True,   # extra Tor->I2P train/test generalisation table
    "cross_defense": True,        # leave-one-defence-out obfuscation robustness (true transfer)
    "defense_files": {"torcell": "flows_morph_torcell.csv",
                      "obfs4": "flows_morph_obfs4.csv",
                      "wtfpad": "flows_morph_wtfpad.csv"},
    # ---- data and evaluation analyses ----
    "generalisation_split": True, # temporal (ordered) + session (pcap_file) hold-out splits (R2)
    "label_audit": True,          # best single-feature AUC + MI per class, label independence (R1)
    "throughput": True,           # batch-size scaling of hybrid inference in flows/sec (R2)
    "session_col": "pcap_file",   # (kept for back-compatibility; session_cols below is used)
    "time_col": "flow_start",     # stream start time written by groundtruth_labels.py (revision 2)
    # ---- revision additions (round 4: true time-based and session-disjoint splits) ----
    "session_cols": ["burst_id", "pcap_file"],  # group keys for session-disjoint splits, one experiment each
    # "only": run JUST these experiments on the loaded data and skip the 10-split headline run.
    # Use ["generalisation", "label_audit"] for the revision; set back to [] for a full run.
    "only": [],                   # [] = full run; e.g. ["generalisation", "label_audit"] for those only
    "hybrid_variants": True,      # diagnostic: also report Hybrid_uncalibrated and the other prior choice
    # Target prior of the hybrid's log-prior shift. "train" = natural (pre-SMOTE) training class mix.
    # "val" = validation class mix, which collapsed under session hold-out (macro-F1 0.51) because a
    # group-disjoint validation split carries a different class mix from the test data.
    "prior_target": "train",
    # ---- revision additions (round 5: Discover AI major revision, practical items) ----
    "feature_ablation_all_splits": True,  # R5.5: feature ablation on all ten splits (not one), mean +- SD
    "response_size_study": True,  # R5.2: retrain without response-size features + per-class size fingerprint
    "smote_study": True,          # R2.2: full SMOTE vs capped SMOTE vs no SMOTE (class weights), per-class F1
    "smote_cap_multiplier": 5,    # capped regime: a minority class is raised to at most 5x its real count
    "k_sensitivity": True,        # R2.3: SelectKBest k sweep
    "k_grid": [5, 10, 15, 20, 21],
    "protocol_shift_features": True,  # R2.6: per-feature Tor vs I2P shift (KS) + retrain without shifted features
    "shift_drop_n": [0, 3, 5],    # most-shifted features removed before the cross-protocol retrain
    # models and seeds used by the extra studies above (kept small: they retrain from scratch)
    "study_models": ["Hybrid_calibrated", "RandomForest", "XGBoost"],
    "study_seeds": [42, 142, 242, 342, 442],
}
# ===========================================================================

CLASS_ORDER = ["C&C", "Data Exfiltration", "Malware Download", "Benign"]
BEHAVIOURAL = {"C&C": "Sparse-persistent", "Data Exfiltration": "Upload-heavy",
               "Malware Download": "Download-heavy", "Benign": "Balanced-interactive"}
# Columns that are identifiers or source markers, never model inputs
META_COLS = ["pcap_file", "flow_id", "http_methods", "http_hosts_sample", "http_uris_sample",
             "tls_snis_sample", "label_source", "label_mixed", "first_uri",
             "flow_start", "flow_end", "burst_id", "stream"]   # split keys only, never model inputs
# Application-layer columns: removed from the inputs whenever labels were derived from HTTP content
HTTP_COLS = ["http_req_cnt", "http_resp_cnt", "http_host_count", "http_uri_count", "tls_sni_count"]
EXCLUDE_LABELS_DEFAULT = ["Unresolved", "Unlabelled", "nan", ""]
REF_NAME = "Benign"   # reference class for the benign-aware threshold; set in main()
SAVE_DPI = 400        # set from --dpi in main()
FONT_SCALE = 1.35     # set from --fontscale in main()
MODELS_KEEP = None    # set from --models in main(); None = all
PAGE_W = 5.1          # target figure width (inches); set from --page_width_in in main()
DL_DEVICE = "cpu"     # "cpu" or "cuda"; set in main() from --device (auto/cpu/cuda)
PRIOR_TARGET = "train"   # target prior of the log-prior shift: "train" (natural pre-SMOTE training mix) or "val"
NAT_PRIOR = None         # natural training class distribution of the split being fitted (set per split)
GRID_W = 7.3          # width (inches) for the 6-panel 3-col grids (confusion, ROC, PR, beeswarm)
# Nemenyi critical values q_alpha at alpha=0.05 (Demsar 2006, Table 5), indexed by #classifiers
NEMENYI_Q05 = {2:1.960,3:2.343,4:2.569,5:2.728,6:2.850,7:2.949,8:3.031,9:3.102,10:3.164,
               11:3.219,12:3.268,13:3.313,14:3.354,15:3.391}
SHORTCUT_COLS = ["src_port_first", "dst_port_first", "network_source", "proto"]
# Columns used directly by label_flows.py to assign labels (circularity test)
LABEL_DEFINING = ["rev_over_fwd", "fwd_over_rev", "fwd_byte_ratio", "rev_byte_ratio",
                  "bytes_fwd", "bytes_rev", "bytes_total", "http_resp_cnt"]
# Everything label_flows.py touched: the rule features above PLUS the 12 k-means clustering features
CLUSTER_FEATURES = ["duration_s", "pps", "bytes_total", "pkt_count", "iat_mean", "iat_std",
                    "fwd_byte_ratio", "rev_byte_ratio", "syn_cnt", "ack_cnt", "rst_cnt", "psh_cnt"]


# ----------------------------------------------------------------- utils
def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def resolve_device(pref):
    """Return 'cuda' if a GPU is available (and not forced off), else 'cpu'."""
    try:
        import torch
        if pref == "cpu":
            return "cpu"
        if pref == "cuda":
            if not torch.cuda.is_available():
                print("[device] --device cuda requested but no GPU is visible to torch; using CPU")
                return "cpu"
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"   # auto
    except ImportError:
        return "cpu"


def softmax_np(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def priors(y, C):
    p = np.bincount(y, minlength=C).astype(float); p /= p.sum()
    return np.clip(p, 1e-9, 1)


def ece_score(y_true, proba, n_bins=15):
    """Expected Calibration Error on the top-class probability (Guo et al. 2017)."""
    proba = np.asarray(proba, dtype=float)
    conf = proba.max(1); pred = proba.argmax(1); correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0; n = len(conf)
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b + 1]) if b else (conf >= bins[0]) & (conf <= bins[1])
        if m.sum():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate(y_true, y_pred, proba, C):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(C), zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "balanced_acc": balanced_accuracy_score(y_true, y_pred)}
    Y = np.eye(C)[y_true]
    try:
        out["roc_auc_ovr"] = roc_auc_score(Y, proba, multi_class="ovr")
        out["macro_ap"] = average_precision_score(Y, proba, average="macro")
    except Exception:
        out["roc_auc_ovr"] = out["macro_ap"] = np.nan
    try:
        out["ece"] = ece_score(y_true, proba)            # per-model calibration error
    except Exception:
        out["ece"] = np.nan
    for i in range(C):
        out[f"P_{i}"], out[f"R_{i}"], out[f"F1_{i}"] = p[i], r[i], f[i]
    return out


def posthoc_calibrate(pv, yv, pt, yt, C):
    """Post-hoc calibration fitted on the validation split, evaluated on the test split.
    Returns ECE before calibration and after temperature scaling (Guo et al. 2017) and
    after one-vs-rest isotonic regression. Works from probabilities so it is uniform across
    every model (neural, tree, hybrid)."""
    eps = 1e-12
    pv = np.clip(np.asarray(pv, float), eps, 1); pt = np.clip(np.asarray(pt, float), eps, 1)
    yv = np.asarray(yv); yt = np.asarray(yt)
    res = {"ece_raw": ece_score(yt, pt), "temperature": 1.0,
           "ece_temperature": np.nan, "ece_isotonic": np.nan}
    # temperature scaling on log-probabilities (monotonic surrogate for logits)
    try:
        from scipy.optimize import minimize_scalar
        lv, lt = np.log(pv), np.log(pt)
        def nll(T):
            q = softmax_np(lv / T)
            return -np.mean(np.log(np.clip(q[np.arange(len(yv)), yv], eps, 1)))
        T = float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)
        res["temperature"] = T
        res["ece_temperature"] = ece_score(yt, softmax_np(lt / T))
    except Exception:
        pass
    # one-vs-rest isotonic regression, renormalised
    try:
        from sklearn.isotonic import IsotonicRegression
        cal = np.zeros_like(pt)
        for c in range(C):
            ir = IsotonicRegression(out_of_bounds="clip").fit(pv[:, c], (yv == c).astype(float))
            cal[:, c] = ir.predict(pt[:, c])
        ssum = cal.sum(1, keepdims=True)
        cal = np.where(ssum > 0, cal / np.clip(ssum, eps, None), pt)
        res["ece_isotonic"] = ece_score(yt, cal)
    except Exception:
        pass
    return res


# ----------------------------------------------------------------- data
def load(path, drop_label_features, keep_shortcuts, strict=False, exclude=None, force_drop_http=False,
         session_col="pcap_file", time_col="", session_cols=None):
    df = pd.read_csv(path, low_memory=False)
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[~df["Label"].isin(exclude or EXCLUDE_LABELS_DEFAULT)].reset_index(drop=True)
    content_labels = force_drop_http or ("label_source" in df.columns and
                                         df["label_source"].astype(str).str.contains("http").any())
    source = df["network_source"].copy() if "network_source" in df.columns else None
    # Session key (for a capture-session split) and an order key (for a temporal split). Both are
    # read before the meta columns are dropped from the model inputs, and returned to make_splits.
    keys = list(session_cols) if session_cols else ([session_col] if session_col else [])
    groups = {k: df[k].astype(str).values for k in keys if k in df.columns} or None
    if keys and not groups:
        print(f"[info] none of the session columns {keys} are in {path}; session splits will be skipped")
    _time = time_col if (time_col and time_col in df.columns) else next(
        (c for c in ["flow_start", "start_time", "timestamp", "ts", "first_seen", "frame_time",
                     "flow_start_time"] if c in df.columns), None)
    order = pd.to_numeric(df[_time], errors="coerce").values if _time else None
    drop = [c for c in META_COLS if c in df.columns]
    if content_labels:   # labels came from HTTP content, so the model may not see HTTP fields
        drop += [c for c in HTTP_COLS if c in df.columns]
        print("[info] content-derived labels detected: HTTP/TLS columns removed from the inputs")
    if not keep_shortcuts:
        drop += [c for c in SHORTCUT_COLS if c in df.columns]
    if drop_label_features or strict:
        drop += [c for c in LABEL_DEFINING if c in df.columns]
    if strict:
        drop += [c for c in CLUSTER_FEATURES if c in df.columns and c not in drop]
    X = df.drop(columns=drop + ["Label"])
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().any()]            # drop all-empty columns
    X = X.loc[:, X.nunique(dropna=True) > 1]  # drop constant columns
    leak = [c for c in ("flow_start", "flow_end", "burst_id", "pcap_file") if c in X.columns]
    assert not leak, f"split keys leaked into the model inputs: {leak}"
    if _time:
        print(f"[info] temporal key: '{_time}' ({np.isfinite(order).sum():,} of {len(order):,} flows timed)")
    return X, df["Label"].values, source, drop, groups, order


def balance_train(X, y, cap, seed):
    counts = np.bincount(y); target = int(min(cap, counts.max()))
    up = {c: target for c, n in enumerate(counts) if n < target}
    down = {c: target for c, n in enumerate(counts) if n > target}
    k = max(1, min(5, counts.min() - 1))
    if up:
        X, y = SMOTE(sampling_strategy=up, k_neighbors=k, random_state=seed).fit_resample(X, y)
    if down:
        X, y = RandomUnderSampler(sampling_strategy=down, random_state=seed).fit_resample(X, y)
    return X, y


def per_class_subset(X, y, n, seed):
    if n <= 0:
        return X, y
    rng = np.random.default_rng(seed); keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        keep.append(rng.choice(idx, min(n, idx.size), replace=False))
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


# ----------------------------------------------------------------- classical models
def classical_models(seed, threads, keep=None):
    models = {
        "DecisionTree_depth6": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "DecisionTree_full": DecisionTreeClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=threads, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        xgb_kw = dict(n_estimators=400, max_depth=8, learning_rate=0.1,
                      subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                      n_jobs=threads, random_state=seed, eval_metric="mlogloss")
        if DL_DEVICE == "cuda":
            xgb_kw["device"] = "cuda"          # xgboost >= 2.0 GPU histogram
        try:
            models["XGBoost"] = XGBClassifier(**xgb_kw)
        except TypeError:                       # older xgboost without the 'device' kwarg
            xgb_kw.pop("device", None)
            if DL_DEVICE == "cuda":
                xgb_kw["tree_method"] = "gpu_hist"
            models["XGBoost"] = XGBClassifier(**xgb_kw)
    except ImportError:
        print("[info] xgboost not installed, skipping")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05,
                                            n_jobs=threads, random_state=seed, verbose=-1)
    except ImportError:
        print("[info] lightgbm not installed, skipping")
    try:
        from catboost import CatBoostClassifier
        # CatBoost runs on CPU here on purpose: its GPU backend aborts hard (uncatchable C++
        # TCudaException core dump) when the card is contended, and GPU gives little speed-up at
        # this data size. The deep models and XGBoost still use the GPU.
        models["CatBoost"] = CatBoostClassifier(iterations=400, depth=8, learning_rate=0.1,
                                                random_seed=seed, verbose=0, thread_count=threads,
                                                task_type="CPU")
    except ImportError:
        print("[info] catboost not installed (pip install catboost), skipping")
    # J48 is Weka's C4.5; the standard Python stand-in is an entropy (information-gain) tree.
    models["J48"] = DecisionTreeClassifier(criterion="entropy", random_state=seed)
    if keep is not None:
        models = {k: v for k, v in models.items() if k in keep}
    return models


# ----------------------------------------------------------------- deep models
def build_dl():
    import torch, torch.nn as nn

    class Tok(nn.Module):
        def __init__(s, F, d):
            super().__init__(); s.emb = nn.Embedding(F, d); nn.init.xavier_uniform_(s.emb.weight)
            s.pos = nn.Parameter(torch.zeros(1, F, d)); nn.init.normal_(s.pos, std=0.02)
        def forward(s, x):
            idx = torch.arange(x.size(1), device=x.device).unsqueeze(0).expand(x.size(0), -1)
            return s.emb(idx) * x.unsqueeze(-1) + s.pos

    def head(d, C, drop):
        return nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(),
                             nn.Dropout(drop), nn.Linear(d // 2, C))

    class TabTransformer(nn.Module):
        def __init__(s, F, C, d=32, heads=4, layers=2, drop=0.2):
            super().__init__(); s.tok = Tok(F, d)
            enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, activation="gelu", batch_first=True)
            s.enc = nn.TransformerEncoder(enc, layers); s.head = head(d, C, drop)
        def forward(s, x): return s.head(s.enc(s.tok(x)).mean(1))

    class MixerBlock(nn.Module):
        def __init__(s, F, d, drop):
            super().__init__(); s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.t = nn.Sequential(nn.Linear(F, max(32, F)), nn.GELU(), nn.Dropout(drop), nn.Linear(max(32, F), F))
            s.c = nn.Sequential(nn.Linear(d, max(64, d)), nn.GELU(), nn.Dropout(drop), nn.Linear(max(64, d), d))
        def forward(s, x):
            x = x + s.t(s.l1(x).transpose(1, 2)).transpose(1, 2)
            return x + s.c(s.l2(x))

    class MLPMixer(nn.Module):
        def __init__(s, F, C, d=32, layers=2, drop=0.2):
            super().__init__(); s.tok = Tok(F, d)
            s.blocks = nn.Sequential(*[MixerBlock(F, d, drop) for _ in range(layers)]); s.head = head(d, C, drop)
        def forward(s, x): return s.head(s.blocks(s.tok(x)).mean(1))

    class CNN(nn.Module):
        def __init__(s, F, C, d=128, drop=0.2):
            super().__init__()
            s.net = nn.Sequential(nn.Conv1d(1, d, 3, padding=1), nn.BatchNorm1d(d), nn.ReLU(),
                                  nn.Conv1d(d, d, 3, padding=1), nn.BatchNorm1d(d), nn.ReLU(),
                                  nn.AdaptiveMaxPool1d(1))
            s.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, C))
        def forward(s, x): return s.fc(s.net(x.unsqueeze(1)).squeeze(-1))

    class BiLSTM(nn.Module):
        def __init__(s, F, C, d=128, drop=0.2):
            super().__init__(); s.lstm = nn.LSTM(F, d, 2, batch_first=True, bidirectional=True, dropout=drop)
            s.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, C))
        def forward(s, x):
            _, (h, _) = s.lstm(x.unsqueeze(1))
            return s.fc(h[-2:].transpose(0, 1).reshape(x.size(0), -1))

    class DNN(nn.Module):
        def __init__(s, F, C, d=512, drop=0.2):
            super().__init__()
            s.net = nn.Sequential(nn.Linear(F, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(d, d // 2), nn.BatchNorm1d(d // 2), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(d // 2, C))
        def forward(s, x): return s.net(x)

    class FTTransformer(nn.Module):
        """Feature Tokenizer + Transformer (Gorishniy et al. 2021): per-feature linear tokenizer,
        a learnable [CLS] token, a transformer encoder, and a CLS-head classifier. A modern
        tabular-deep baseline, so the comparison reflects current tabular SOTA, not only GBDTs."""
        def __init__(s, F, C, d=32, heads=4, layers=3, drop=0.2):
            super().__init__()
            s.W = nn.Parameter(torch.randn(F, d) * 0.02)
            s.bz = nn.Parameter(torch.zeros(F, d))
            s.cls = nn.Parameter(torch.zeros(1, 1, d)); nn.init.normal_(s.cls, std=0.02)
            enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, activation="gelu", batch_first=True)
            s.enc = nn.TransformerEncoder(enc, layers); s.head = head(d, C, drop)
        def forward(s, x):
            tok = x.unsqueeze(-1) * s.W + s.bz                      # (B, F, d)
            z = torch.cat([s.cls.expand(x.size(0), -1, -1), tok], 1)
            return s.head(s.enc(z)[:, 0])

    return {"TabTransformer": TabTransformer, "MLP-Mixer": MLPMixer, "FT-Transformer": FTTransformer,
            "CNN": CNN, "BiLSTM": BiLSTM, "DNN": DNN}


def train_dl(model, Xtr, ytr, Xva, yva, cw, args, loss_type=None):
    """Identical training recipe for every deep model: focal loss + label smoothing,
    AdamW, cosine schedule, early stopping on validation macro-F1.
    loss_type: "focal" (default) or "ce" (plain cross-entropy). The imbalance ablation
    trains with both so SMOTE and the loss can be isolated."""
    import torch, torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    dev = torch.device(DL_DEVICE)
    model = model.to(dev)
    pin = (dev.type == "cuda")
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(np.asarray(ytr), dtype=torch.long)),
                    batch_size=args.batch, shuffle=True, pin_memory=pin)
    w = torch.tensor(cw, dtype=torch.float32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_f, bad, best_ep = None, -1, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    yva_t = torch.tensor(np.asarray(yva), dtype=torch.long).to(dev)

    loss_type = loss_type or getattr(args, "loss", "focal")

    def compute_loss(logits, target):
        if loss_type == "ce":   # plain cross-entropy, same label smoothing and class weights
            return nn.functional.cross_entropy(logits, target, weight=w, label_smoothing=0.1)
        ce = nn.functional.cross_entropy(logits, target, weight=w, label_smoothing=0.1, reduction="none")
        return ((1 - torch.exp(-ce)) ** 2.0 * ce).mean()

    for ep in range(args.epochs):
        model.train(); tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=pin), yb.to(dev, non_blocking=pin)
            opt.zero_grad()
            loss = compute_loss(model(xb), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        sch.step()
        lv = dl_logits(model, Xva)
        with torch.no_grad():
            vloss = compute_loss(torch.tensor(lv, device=dev), yva_t).item()
        f = f1_score(yva, lv.argmax(1), average="macro")
        hist["train_loss"].append(tot / n); hist["val_loss"].append(vloss); hist["val_macro_f1"].append(f)
        if f > best_f:
            best_f, bad = f, 0; best_ep = ep + 1
            best = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best)
    model.hist = hist
    # R2.7: early-stopping bookkeeping (epoch restored, epochs actually run, whether patience ended it)
    model.best_epoch = int(best_ep); model.epochs_run = int(len(hist["train_loss"]))
    model.stopped_early = bool(model.epochs_run < args.epochs)
    model.best_val_f1 = float(best_f)
    return model


def dl_logits(model, X, bs=8192):
    import torch
    dev = next(model.parameters()).device
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(np.asarray(X[i:i + bs]), dtype=torch.float32).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.vstack(out)


# ----------------------------------------------------------------- hybrid pipeline
class HybridPipeline:
    """Convex fusion of TabTransformer and MLP-Mixer, log-prior calibration and benign threshold.
    All parameters are fitted on validation data only."""
    def __init__(s, tt, mx, benign_idx, C):
        s.tt, s.mx, s.b, s.C = tt, mx, benign_idx, C
        s.w, s.a_tt, s.a_mx, s.t = 0.5, 0.0, 0.0, 1.0

    def _probs(s, X, calibrated=True):
        lt, lm = dl_logits(s.tt, X), dl_logits(s.mx, X)
        if calibrated:
            lt = lt + s.a_tt * s.shift; lm = lm + s.a_mx * s.shift
        return s.w * softmax_np(lt) + (1 - s.w) * softmax_np(lm)

    def fit(s, Xva, yva, train_prior, min_benign_recall, target_prior=None):
        # target prior for the log-prior shift: the validation class mix (default, as in the headline
        # run) or, if given, another estimate such as the natural pre-SMOTE training distribution
        if target_prior is None and PRIOR_TARGET == "train" and NAT_PRIOR is not None:
            target_prior = NAT_PRIOR
        val_prior = priors(yva, s.C) if target_prior is None else np.clip(np.asarray(target_prior, float), 1e-9, 1)
        s.shift = (np.log(val_prior) - np.log(train_prior)).reshape(1, -1)
        lt, lm = dl_logits(s.tt, Xva), dl_logits(s.mx, Xva)
        grid_a = [0, 0.25, 0.5, 0.75, 1.0]
        s.a_tt = max(grid_a, key=lambda a: f1_score(yva, (lt + a * s.shift).argmax(1), average="macro"))
        s.a_mx = max(grid_a, key=lambda a: f1_score(yva, (lm + a * s.shift).argmax(1), average="macro"))
        pt, pm = softmax_np(lt + s.a_tt * s.shift), softmax_np(lm + s.a_mx * s.shift)
        best = (-1, 0, 0.5, 1.0)
        for w in np.linspace(0, 1, 21):
            p = w * pt + (1 - w) * pm
            for t in np.linspace(0.1, 1.0, 19):
                pred = s._decide(p, t)
                br = (pred[yva == s.b] == s.b).mean()
                acc = accuracy_score(yva, pred)
                if br >= min_benign_recall and (acc, br) > best[:2]:
                    best = (acc, br, w, t)
        s.w, s.t = best[2], best[3]
        # uncalibrated fusion weight (no prior shift, argmax), for the fair architectural comparison
        pt0, pm0 = softmax_np(lt), softmax_np(lm)
        s.w_uncal = max(np.linspace(0, 1, 21),
                        key=lambda w: f1_score(yva, (w * pt0 + (1 - w) * pm0).argmax(1), average="macro"))
        return s

    def _decide(s, p, t):
        q = p.copy(); q[:, s.b] = q[:, s.b] / t
        return q.argmax(1)

    def predict_proba(s, X): return s._probs(X, True)
    def predict(s, X): return s._decide(s._probs(X, True), s.t)

    def predict_uncal(s, X):
        lt, lm = dl_logits(s.tt, X), dl_logits(s.mx, X)
        p = s.w_uncal * softmax_np(lt) + (1 - s.w_uncal) * softmax_np(lm)
        return p.argmax(1), p


# ----------------------------------------------------------------- one seed
def run_split(sp, X_df, y, source, args, out_dir, C, names, ablation_rows, keep_set, first_id,
              X_morph=None, robust_rows=None, robust_only=False, force_augment=False, calib_rows=None,
              extra=None):
    # robust_only: skip all headline bookkeeping (metrics, CMs, XAI, figures); only log clean-vs-morphed
    # robustness for the augmented-training regime. force_augment: train on clean+morphed this pass.
    # extra: dict of lists filled across splits (round 5): "es" early stopping, "sur" surrogate
    # fidelity, "fa" feature ablation.
    extra = extra if extra is not None else {"es": [], "sur": [], "fa": []}
    seed = sp["rng_seed"]; split_id = sp["split_id"]; vis = (split_id == first_id) and not robust_only
    i_tr, i_va, i_te = sp["i_tr"], sp["i_va"], sp["i_te"]
    set_seed(seed)

    imp = SimpleImputer(strategy="median").fit(X_df.iloc[i_tr])

    def pipe(raw):                                  # the fitted preprocessing, reused for morphed data
        A = imp.transform(raw)
        A = np.sign(A) * np.log1p(np.abs(A))
        A = sel.transform(A)
        return np.clip(sc.transform(A), -10, 10)

    Xtr, Xva, Xte = (imp.transform(X_df.iloc[i]) for i in (i_tr, i_va, i_te))
    # Flow statistics are heavy-tailed (bytes/s up to ~1e9). A signed log compresses the tails so that
    # BatchNorm-based networks (CNN, BiLSTM, DNN) do not collapse; monotonic, so trees are unaffected.
    Xtr, Xva, Xte = (np.sign(A) * np.log1p(np.abs(A)) for A in (Xtr, Xva, Xte))
    ytr, yva, yte = y[i_tr], y[i_va], y[i_te]

    # feature selection: mutual information, fitted on (a sample of) the training split only
    rng = np.random.default_rng(seed)
    mi_idx = rng.choice(len(ytr), min(len(ytr), 60000), replace=False)
    sel = SelectKBest(lambda X, Y: mutual_info_classif(X, Y, random_state=seed), k=min(args.k, Xtr.shape[1]))
    sel.fit(Xtr[mi_idx], ytr[mi_idx])
    feats = list(np.array(X_df.columns)[sel.get_support()])
    Xtr, Xva, Xte = sel.transform(Xtr), sel.transform(Xva), sel.transform(Xte)

    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = (np.clip(sc.transform(A), -10, 10) for A in (Xtr, Xva, Xte))

    # obfuscation-morphed copy of the test flows, through the SAME fitted preprocessing
    Xte_m = pipe(X_morph.iloc[i_te]) if X_morph is not None else None

    # optional: add morphed copies of the TRAINING flows (obfuscation-aware training)
    aug = getattr(args, "augment_train", False) or force_augment
    if aug and X_morph is not None:
        Xtr = np.vstack([Xtr, pipe(X_morph.iloc[i_tr])]); ytr = np.concatenate([ytr, y[i_tr]])

    global NAT_PRIOR
    NAT_PRIOR = priors(ytr, C)                     # natural (pre-SMOTE) class mix of this training split
    # SMOTE on the training split only, then a per-class subset shared by ALL models
    Xb, yb = balance_train(Xtr, ytr, args.cap_per_class, seed)
    Xb, yb = per_class_subset(Xb, yb, args.subset_per_class, seed)
    train_prior = priors(yb, C)
    regime = "augmented" if aug else "clean"

    def record_calib(name, proba_va, proba_te):
        if calib_rows is None or robust_only:
            return
        if keep_set and name not in keep_set:
            return
        try:
            r = posthoc_calibrate(proba_va, yva, proba_te, yte, C)
            r.update(split=split_id, model=name); calib_rows.append(r)
        except Exception as ex:
            print(f"  [calib] {name} skipped: {ex}")

    def record_robust(name, proba_clean, proba_morph):
        if robust_rows is None or Xte_m is None:
            return
        mc = f1_score(yte, np.asarray(proba_clean).argmax(1), average="macro")
        mm = f1_score(yte, np.asarray(proba_morph).argmax(1), average="macro")
        robust_rows.append({"split": split_id, "model": name, "train_regime": regime,
                            "macro_f1_clean": mc, "macro_f1_morphed": mm, "drop": mc - mm})

    art = {"seed": split_id, "names": names, "feats": feats, "proba": {}, "hist": {}, "y_test": yte}
    if vis:  # sample of the test features for t-SNE / PCA
        s_idx = np.random.default_rng(seed).choice(len(yte), min(5000, len(yte)), replace=False)
        art["X_test_sample"], art["y_test_sample"] = Xte[s_idx], yte[s_idx]
        if source is not None:
            art["source_test_sample"] = source.values[i_te][s_idx]
    rows, preds = [], {"y_test": yte, "test_index": i_te}
    if source is not None:
        preds["test_source"] = source.values[i_te]

    def record(name, yhat, proba, t_train, t_inf):
        m = evaluate(yte, yhat, proba, C)
        m.update(model=name, split=split_id, cv=sp["kind"], train_s=t_train, infer_ms_per_flow=1000 * t_inf / len(yte))
        if keep_set and name not in keep_set:
            return
        rows.append(m); preds[name] = yhat
        preds[name + "__proba"] = np.asarray(proba, dtype=np.float32)   # enables across-split variability bands
        if vis:
            art["proba"][name] = np.asarray(proba, dtype=np.float32)
        worst = min(m[f"R_{i}"] for i in range(C))
        if worst < 0.10:
            print(f"  [WARN] {name}: a class has recall {worst:.2f}; the model has collapsed, do not report it as is")
        np.savetxt(os.path.join(out_dir, f"cm_{name}_{split_id}.csv"),
                   confusion_matrix(yte, yhat, labels=range(C)), fmt="%d", delimiter=",")
        print(f"  {name:28s} acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
              f"{label_benign(names)[:10]}_R={m[f'R_{names.index(label_benign(names))}']:.4f}")

    # --- classical models
    for name, model in classical_models(seed, args.threads, keep_set).items():
        t0 = time.time(); model.fit(Xb, yb); tt = time.time() - t0
        t0 = time.time(); proba = model.predict_proba(Xte); ti = time.time() - t0
        if not robust_only:
            record(name, proba.argmax(1), proba, tt, ti)
            record_calib(name, model.predict_proba(Xva), proba)
        if Xte_m is not None and (keep_set is None or name in keep_set):
            record_robust(name, proba, model.predict_proba(Xte_m))
        if name == "DecisionTree_depth6" and vis:
            with open(os.path.join(out_dir, "decision_tree_depth6_rules.txt"), "w") as f:
                f.write("# thresholds are on standardised features (z-scores)\n")
                f.write(export_text(model, feature_names=feats, class_names=list(names)))

    # --- deep models (identical recipe)
    if not args.skip_dl:
        import torch
        torch.set_num_threads(args.threads)
        zoo = build_dl(); F = Xb.shape[1]
        # training data are already balanced by SMOTE, so no extra class weighting (it would double-correct)
        cw = np.ones(C)
        want_hybrid = (keep_set is None) or ({"Hybrid_calibrated", "Hybrid_uncalibrated"} & keep_set)
        need = set(zoo) if keep_set is None else (set(keep_set) & set(zoo))
        if want_hybrid:
            need |= {"TabTransformer", "MLP-Mixer"}
        trained = {}
        for name, cls in zoo.items():
            if name not in need:
                continue
            set_seed(seed); model = cls(F, C)
            t0 = time.time(); model = train_dl(model, Xb, yb, Xva, yva, cw, args); tt = time.time() - t0
            t0 = time.time(); proba = softmax_np(dl_logits(model, Xte)); ti = time.time() - t0
            if not robust_only:
                record(name, proba.argmax(1), proba, tt, ti)
                record_calib(name, softmax_np(dl_logits(model, Xva)), proba)
            trained[name] = (model, tt)
            if Xte_m is not None and (keep_set is None or name in keep_set):
                record_robust(name, proba, softmax_np(dl_logits(model, Xte_m)))
            if not robust_only:
                art["hist"][name] = model.hist
                extra["es"].append({"split": split_id, "cv": sp["kind"], "model": name,
                                    "best_epoch": model.best_epoch, "epochs_run": model.epochs_run,
                                    "max_epochs": args.epochs, "patience": args.patience,
                                    "stopped_early": model.stopped_early,
                                    "best_val_macro_f1": model.best_val_f1,
                                    "final_train_loss": model.hist["train_loss"][-1],
                                    "final_val_loss": model.hist["val_loss"][-1]})
            # free GPU between models so memory does not pile up on a tight or shared card;
            # keep only the two encoders the hybrid still needs.
            if torch.cuda.is_available():
                if name not in ("TabTransformer", "MLP-Mixer"):
                    model.to("cpu")
                torch.cuda.empty_cache()

        benign_idx = names.index(label_benign(names))
        if "TabTransformer" in trained and "MLP-Mixer" in trained and want_hybrid:
            hyb = HybridPipeline(trained["TabTransformer"][0], trained["MLP-Mixer"][0], benign_idx, C)
            hyb.fit(Xva, yva, train_prior, args.min_benign_recall)
            t_train = trained["TabTransformer"][1] + trained["MLP-Mixer"][1]
            t0 = time.time(); p = hyb.predict_proba(Xte); yh = hyb.predict(Xte); ti = time.time() - t0
            if Xte_m is not None:
                record_robust("Hybrid_calibrated", p, hyb.predict_proba(Xte_m))
            if not robust_only:
                yh_u, p_u = hyb.predict_uncal(Xte)
                record("Hybrid_uncalibrated", yh_u, p_u, t_train, ti); yh_uncal = yh_u
                record("Hybrid_calibrated", yh, p, t_train, ti)
                record_calib("Hybrid_calibrated", hyb.predict_proba(Xva), p)
                # component ablation on this split (all settings fitted on validation data)
                lt, lm = dl_logits(hyb.tt, Xte), dl_logits(hyb.mx, Xte)
                pt, pm = softmax_np(lt + hyb.a_tt * hyb.shift), softmax_np(lm + hyb.a_mx * hyb.shift)
                steps = {"TabTransformer alone": softmax_np(lt).argmax(1),
                         "MLP-Mixer alone": softmax_np(lm).argmax(1),
                         "Fusion (val-tuned w), no calibration": yh_uncal,
                         "Equal weights + calibration": (0.5 * pt + 0.5 * pm).argmax(1),
                         "Tuned w + calibration": (hyb.w * pt + (1 - hyb.w) * pm).argmax(1),
                         "Full: + benign threshold": hyb.predict(Xte)}
                for k, v in steps.items():
                    e = evaluate(yte, v, np.eye(C)[v], C)
                    ablation_rows.append({"split": split_id, "configuration": k, "accuracy": e["accuracy"],
                                          "macro_f1": e["macro_f1"], **{f"F1_{names[i]}": e[f"F1_{i}"] for i in range(C)}})
                with open(os.path.join(out_dir, f"hybrid_params_{split_id}.json"), "w") as f:
                    json.dump({"w": float(hyb.w), "w_uncal": float(hyb.w_uncal), "alpha_tt": hyb.a_tt,
                               "alpha_mx": hyb.a_mx, "t_benign": float(hyb.t)}, f, indent=2)

                # R2.8: surrogate decision trees fitted to the HYBRID's decisions on the real (pre-SMOTE)
                # training flows; fidelity = agreement with the hybrid on the unseen test flows.
                yh_tr = hyb.predict(Xtr)
                for depth in (2, 3, 4, 5, 6):
                    sur = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(Xtr, yh_tr)
                    ys = sur.predict(Xte)
                    extra["sur"].append({"split": split_id, "cv": sp["kind"], "depth": depth,
                                         "n_leaves": int(sur.get_n_leaves()),
                                         "fidelity_test": float(np.mean(ys == yh)),
                                         "fidelity_train": float(np.mean(sur.predict(Xtr) == yh_tr)),
                                         "surrogate_accuracy": float(accuracy_score(yte, ys)),
                                         "surrogate_macro_f1": float(f1_score(yte, ys, average="macro")),
                                         "hybrid_accuracy": float(accuracy_score(yte, yh)),
                                         **{f"fidelity_{names[c]}": float(np.mean(ys[yh == c] == c))
                                            if np.any(yh == c) else np.nan for c in range(C)}})
                    if depth == 3 and vis:
                        art["tree3"] = sur; art["tree3_kind"] = "surrogate"
                        with open(os.path.join(out_dir, "surrogate_depth3_rules.txt"), "w") as f:
                            f.write("# depth-3 surrogate fitted to the calibrated hybrid's predictions\n")
                            f.write(f"# test fidelity {np.mean(ys == yh):.4f}; thresholds on standardised features\n")
                            f.write(export_text(sur, feature_names=feats,
                                                class_names=[names[int(c)] for c in sur.classes_]))

            if vis and args.shap:
                run_shap(hyb, Xb, Xte, yte, feats, names, out_dir, seed, args.shap_n)
            if vis and args.lime:
                run_lime(hyb, Xb, Xte, yte, feats, names, out_dir, seed)
            # R5.5: the feature ablation now runs on every split (mean +- SD), not one representative split
            if args.feature_ablation and not robust_only and (vis or getattr(args, "feature_ablation_all_splits", False)):
                extra["fa"] += run_feature_ablation(Xb, yb, Xva, yva, Xte, yte, feats, names, args, out_dir, seed,
                                                    C, benign_idx, train_prior, split_id=split_id)

    if vis and "tree3" not in art:     # fallback when the hybrid was not trained: tree on the true labels
        tree3 = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(Xb, yb)
        art["tree3"] = tree3; art["tree3_kind"] = "ground_truth"
    if vis:
        with open(os.path.join(out_dir, "vis_artifacts.pkl"), "wb") as f:
            pickle.dump(art, f)

    if not robust_only:
        np.savez_compressed(os.path.join(out_dir, f"predictions_{split_id}.npz"),
                            **{k: np.asarray(v) for k, v in preds.items()})
    return rows, feats, (len(i_tr), len(i_va), len(i_te)), np.bincount(yb, minlength=C)


def make_splits(y, args, source=None):
    """Yield split descriptors for 5-seed repeated holdout, stratified K-fold, or a Tor->I2P shift."""
    from sklearn.model_selection import StratifiedKFold
    idx = np.arange(len(y)); out = []
    if args.cv == "tor_i2p":
        if source is None:
            raise SystemExit("cv='tor_i2p' needs the network_source column in the data.")
        s = source.astype(str).str.lower().values
        tor = np.where(np.isin(s, ["1", "1.0", "tor"]))[0]
        i2p = np.where(np.isin(s, ["2", "2.0", "i2p"]))[0]
        if len(tor) == 0 or len(i2p) == 0:
            raise SystemExit(f"tor_i2p split: found {len(tor)} Tor and {len(i2p)} I2P flows; need both.")
        i_tr, i_va = train_test_split(tor, test_size=0.15, random_state=42)
        out.append({"split_id": "tor2i2p", "rng_seed": 42, "kind": "shift",
                    "i_tr": i_tr, "i_va": i_va, "i_te": i2p})
        return out
    if args.cv in ("seeds", "both"):
        for sd in args.seeds:
            i_tmp, i_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=sd)
            i_tr, i_va = train_test_split(i_tmp, test_size=0.15 / 0.85, stratify=y[i_tmp], random_state=sd)
            out.append({"split_id": f"s{sd}", "rng_seed": sd, "kind": "seed",
                        "i_tr": i_tr, "i_va": i_va, "i_te": i_te})
    if args.cv in ("kfold", "both"):
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=42)
        for k, (i_rest, i_te) in enumerate(skf.split(idx, y)):
            i_tr, i_va = train_test_split(i_rest, test_size=0.1765, stratify=y[i_rest], random_state=42)
            out.append({"split_id": f"k{k}", "rng_seed": 42, "kind": "kfold",
                        "i_tr": i_tr, "i_va": i_va, "i_te": i_te})
    return out


def label_benign(names):
    return REF_NAME if REF_NAME in names else names[0]


def run_shap(hyb, Xb, Xte, yte, feats, names, out_dir, seed, n_explain=500):
    import shap
    n_bg = min(200, len(Xb))
    print(f"  [SHAP] KernelExplainer on the calibrated hybrid: background={n_bg}, explained={n_explain} flows "
          f"(KernelExplainer is model-agnostic; the pipeline has no single differentiable graph, so a "
          f"model-specific explainer is not applicable)")
    rng = np.random.default_rng(seed)
    bg = Xb[rng.choice(len(Xb), n_bg, replace=False)]
    xs = Xte[rng.choice(len(Xte), min(n_explain, len(Xte)), replace=False)]

    def f(X):  # decision scores after calibration AND benign threshold
        p = hyb.predict_proba(X).copy(); p[:, hyb.b] = p[:, hyb.b] / hyb.t
        return p / p.sum(1, keepdims=True)

    t0 = time.time()   # report the explainer runtime
    sv = shap.KernelExplainer(f, bg).shap_values(xs, nsamples=200)
    runtime = time.time() - t0
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)   # (n, F, C)
    imp = pd.DataFrame(np.abs(sv).mean(0), index=feats, columns=names)
    imp["mean_all_classes"] = imp.mean(1)
    imp.sort_values("mean_all_classes", ascending=False).to_csv(os.path.join(out_dir, "shap_importance_hybrid.csv"))
    np.save(os.path.join(out_dir, "shap_values_hybrid.npy"), sv)
    np.save(os.path.join(out_dir, "shap_X_sample.npy"), xs)
    # split-half stability of the global importance ranking, per class (aggregate, as the paper reports)
    half = max(1, len(xs) // 2)
    stab = {}
    for c in range(sv.shape[2]):
        r1 = np.abs(sv[:half, :, c]).mean(0); r2 = np.abs(sv[half:, :, c]).mean(0)
        if np.all(r1 == r1[0]) or np.all(r2 == r2[0]):
            stab[names[c]] = 1.0
        else:
            stab[names[c]] = float(stats.spearmanr(r1, r2).correlation)
    json.dump({"runtime_seconds": round(float(runtime), 1),
               "ms_per_explained_flow": round(1000 * runtime / max(1, len(xs)), 2),
               "background_flows": int(n_bg), "nsamples": 200, "n_explained": int(len(xs)),
               "split_half_rank_spearman": stab},
              open(os.path.join(out_dir, "shap_runtime_stability.json"), "w"), indent=2)
    print(f"  [SHAP] done in {runtime:.1f}s ({1000 * runtime / max(1, len(xs)):.1f} ms/flow); "
          "split-half rank Spearman per class: " + ", ".join(f"{k}={v:.3f}" for k, v in stab.items()))


# ----------------------------------------------------------------- extra explanations (first seed)
def run_lime(hyb, Xb, Xte, yte, feats, names, out_dir, seed, per_class=2):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("  [LIME] pip install lime  (skipped)"); return
    print("  [LIME] explaining the full calibrated hybrid pipeline...")

    def f(X):
        p = hyb.predict_proba(X).copy(); p[:, hyb.b] = p[:, hyb.b] / hyb.t
        return p / p.sum(1, keepdims=True)

    ex = LimeTabularExplainer(Xb, feature_names=feats, class_names=names, discretize_continuous=True,
                              random_state=seed)
    pred = hyb.predict(Xte); rng = np.random.default_rng(seed); out = []; t0 = time.time()
    for c in range(len(names)):
        ok = np.where((yte == c) & (pred == c))[0]          # correctly classified instances
        for i in rng.choice(ok, min(per_class, len(ok)), replace=False):
            e = ex.explain_instance(Xte[i], f, num_features=10, labels=[c], num_samples=5000)
            out.append({"class": names[c], "test_row": int(i), "prob": float(f(Xte[i:i + 1])[0, c]),
                        "weights": e.as_list(label=c)})
    with open(os.path.join(out_dir, "lime_hybrid.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    json.dump({"runtime_seconds": round(float(time.time() - t0), 1), "flows_explained": len(out)},
              open(os.path.join(out_dir, "lime_runtime.json"), "w"), indent=2)
    print(f"  [LIME] done in {time.time() - t0:.1f}s for {len(out)} flows")


def run_feature_ablation(Xb, yb, Xva, yva, Xte, yte, feats, names, args, out_dir, seed, C, benign_idx, train_prior,
                         split_id=""):
    """Remove the top-n features (MI ranking on the training data), retrain the full calibrated hybrid
    and a Random Forest from scratch, and score both on the same test split. Returns the rows; main()
    writes feature_ablation.csv over all splits (R5.5)."""
    print(f"  [Feature ablation] split {split_id}: retraining the hybrid with top features removed...")
    import torch
    mi = mutual_info_classif(Xb, yb, random_state=seed); order = np.argsort(mi)[::-1]
    zoo = build_dl(); rows = []
    for n_rm in [0, 1, 2, 3, 5, 8, 10]:
        if n_rm >= Xb.shape[1]:
            break
        keep = np.setdiff1d(np.arange(Xb.shape[1]), order[:n_rm])
        A, V, T = Xb[:, keep], Xva[:, keep], Xte[:, keep]
        set_seed(seed); tt = train_dl(zoo["TabTransformer"](A.shape[1], C), A, yb, V, yva, np.ones(C), args)
        set_seed(seed); mx = train_dl(zoo["MLP-Mixer"](A.shape[1], C), A, yb, V, yva, np.ones(C), args)
        h = HybridPipeline(tt, mx, benign_idx, C).fit(V, yva, train_prior, args.min_benign_recall)
        rf = RandomForestClassifier(n_estimators=300, n_jobs=args.threads, random_state=seed).fit(A, yb)
        for model_name, yhat in [("Hybrid_calibrated", h.predict(T)), ("RandomForest", rf.predict(T))]:
            e = evaluate(yte, yhat, np.eye(C)[yhat], C)
            rows.append({"split": split_id, "n_removed": n_rm, "removed": ";".join(feats[j] for j in order[:n_rm]),
                         "model": model_name,
                         "accuracy": e["accuracy"], "macro_f1": e["macro_f1"],
                         **{f"F1_{names[i]}": e[f"F1_{i}"] for i in range(C)}})
        print(f"    removed {n_rm:2d}: hybrid macro-F1 {rows[-2]['macro_f1']:.4f} | RF {rows[-1]['macro_f1']:.4f}")
    return rows


# ----------------------------------------------------------------- figures
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARKERS = ["o", "s", "^", "D"]
DEEP = ["TabTransformer", "MLP-Mixer", "FT-Transformer", "CNN", "BiLSTM", "DNN"]
TREES = ["DecisionTree_depth6", "DecisionTree_full", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "J48"]
LABEL = {"Hybrid_calibrated": "Hybrid (calibrated)", "Hybrid_uncalibrated": "Hybrid (uncalibrated)",
         "DecisionTree_depth6": "Decision tree (depth 6)", "DecisionTree_full": "Decision tree (full)",
         "RandomForest": "Random forest"}


def _lab(m): return LABEL.get(m, m)


def _family_colour(m):
    if m == "Hybrid_calibrated": return CAT[0]
    if m == "Hybrid_uncalibrated": return "#8fb8ea"
    if m in TREES: return INK2
    return "#a9a8a2"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = FONT_SCALE
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": SAVE_DPI, "font.size": 8 * fs,
                         "axes.titlesize": 8.5 * fs, "axes.labelsize": 8.5 * fs,
                         "xtick.labelsize": 7.5 * fs, "ytick.labelsize": 7.5 * fs, "legend.fontsize": 7.5 * fs,
                         "axes.titleweight": "bold", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                         "font.family": "DejaVu Sans"})
    return plt


def make_visuals(out_dir, vis_dir):
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#8fb8ea", "#2a78d6", "#0d3a78"])
    feat_cmap = LinearSegmentedColormap.from_list("fv", ["#c8dcf4", "#2a78d6", "#0d2a5a"])
    os.makedirs(vis_dir, exist_ok=True)
    made = []

    def save(fig, name):
        # Every figure is built at width == PAGE_W (Springer A4 portrait text width). We save with
        # bbox_inches="tight" so nothing is clipped; for dense panels (e.g. the 6 confusion
        # matrices) tight may add a little width for legibility. At the configured DPI (600) that
        # slight down-scale when the figure is placed in the column is not visible, whereas a
        # clipped title or collided numbers would be. pad_inches keeps the white margin minimal.
        path = os.path.join(vis_dir, name)
        try:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        except Exception:                       # some Windows/matplotlib combos reject tight bbox
            try:
                fig.savefig(path, facecolor="white")
            except Exception as ex2:
                print(f"[visuals] could not save {name}: {ex2}"); plt.close(fig); return
        plt.close(fig); made.append(name)

    def exists(f): return os.path.exists(os.path.join(out_dir, f))

    rep = json.load(open(os.path.join(out_dir, "dataset_report.json"))) if exists("dataset_report.json") else {}
    art = pickle.load(open(os.path.join(out_dir, "vis_artifacts.pkl"), "rb")) if exists("vis_artifacts.pkl") else None
    names = rep.get("class_names_by_index") or (art["names"] if art else None)
    if names is None:
        print("[visuals] nothing to draw yet"); return
    C = len(names)
    df = pd.read_csv(os.path.join(out_dir, "per_seed_metrics.csv")) if exists("per_seed_metrics.csv") else None

    # Per-split test probabilities saved by record(): used to draw mean +- SD variability bands
    # on the ROC/PR curves and the threshold sweep (error bars on all relevant figures).
    split_proba = {}
    for fp in sorted(glob.glob(os.path.join(out_dir, "predictions_*.npz"))):
        try:
            d = np.load(fp, allow_pickle=True)
            if "y_test" not in d.files:
                continue
            pro = {k[:-len("__proba")]: np.asarray(d[k], dtype=float)
                   for k in d.files if k.endswith("__proba")}
            split_proba[os.path.basename(fp)[len("predictions_"):-len(".npz")]] = (np.asarray(d["y_test"]), pro)
        except Exception:
            continue

    # 01 class distribution -------------------------------------------------
    try:
        if rep.get("class_counts"):
            counts = pd.Series(rep["class_counts"])
            disp = [names[sorted(counts.index).index(k)] if len(names) == len(counts) else k for k in counts.index]
            byso = rep.get("class_by_network_source")
            fig, axes = plt.subplots(1, 2 if byso else 1, figsize=(7.4 if byso else PAGE_W, 3.0),
                                     gridspec_kw={"width_ratios": [1.25, 1]} if byso else None)
            ax = axes[0] if byso else axes
            order = counts.sort_values().index
            ax.barh([disp[list(counts.index).index(k)] for k in order], counts[order], color=CAT[0], height=0.6)
            tot = counts.sum()
            for i, k in enumerate(order):
                ax.text(counts[k] + tot * 0.01, i, f"{counts[k]:,} ({100 * counts[k] / tot:.1f}%)", va="center", color=INK, fontsize=8.5)
            ax.set_xlim(0, counts.max() * 1.4); ax.set_xlabel("Flows"); ax.grid(axis="y", visible=False)
            ax.set_title(f"A. Class distribution (n = {tot:,})", fontsize=8)
            if byso:
                tab = pd.DataFrame(byso).fillna(0)          # rows = source code, columns = class
                src_name = {"0": "Unknown/CIC", "1": "Tor", "2": "I2P", "3": "Freenet", "0.0": "Unknown/CIC",
                            "1.0": "Tor", "2.0": "I2P"}
                tab.index = [src_name.get(str(i), str(i)) for i in tab.index]
                tab = tab[[c for c in counts.index if c in tab.columns]]
                ax2 = axes[1]; im = ax2.imshow(tab.values, cmap=seq, aspect="auto")
                ax2.set_xticks(range(tab.shape[1]), [disp[list(counts.index).index(c)] for c in tab.columns], rotation=25, ha="right")
                ax2.set_yticks(range(tab.shape[0]), tab.index); ax2.grid(False)
                for i in range(tab.shape[0]):
                    for j in range(tab.shape[1]):
                        v = tab.values[i, j]
                        ax2.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=6.5,
                                 color="white" if v > tab.values.max() * 0.55 else INK)
                ax2.set_title("B. Class by network source", fontsize=8)
                fig.tight_layout(w_pad=2.0)
            save(fig, "01_class_distribution.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 01 class distribution ----------------': {ex}")

    # 02 t-SNE and PCA --------------------------------------------------------
    try:
        if art is not None and "X_test_sample" in art:
            from sklearn.manifold import TSNE
            from sklearn.decomposition import PCA
            X, yy = art["X_test_sample"], art["y_test_sample"]
            emb = {"t-SNE": TSNE(n_components=2, random_state=42, init="pca", perplexity=30).fit_transform(X)}
            pca = PCA(n_components=2, random_state=42).fit(X); emb["PCA"] = pca.transform(X)
            fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, PAGE_W*0.42))
            for ax, (k, Z) in zip(axes, emb.items()):
                for c in np.argsort(-np.bincount(yy, minlength=C)):   # largest class drawn first
                    m = yy == c
                    ax.scatter(Z[m, 0], Z[m, 1], s=5, marker=MARKERS[c % 4], color=CAT[c], alpha=0.6,
                               linewidths=0.2, edgecolors="white", label=f"{names[c]} (n={m.sum()})")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                ttl = k if k == "t-SNE" else f"PCA ({100 * pca.explained_variance_ratio_[:2].sum():.1f}% variance)"
                ax.set_title(ttl, fontsize=8)
            axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2, fontsize=7.5)
            fig.suptitle("Test flows in the selected feature space (random sample of 5,000)",
                         fontsize=9, y=0.99)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            save(fig, "02_tsne_pca_projection.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 02 t-SNE and PCA ---------------------': {ex}")

    # 03 learning curves ------------------------------------------------------
    try:
        if art is not None and art["hist"]:
            H = art["hist"]; n = len(H)
            ncol = 3 if n > 3 else max(n, 1)
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(PAGE_W, nrow * (PAGE_W / ncol) * 0.9),
                                     sharey=True, squeeze=False)
            flat = axes.flat
            for ax, (m, h) in zip(flat, H.items()):
                ep = np.arange(1, len(h["train_loss"]) + 1)
                mev = max(1, len(ep) // 12)
                ax.plot(ep, h["train_loss"], color=CAT[0], lw=1.2, marker="o", ms=3, markevery=mev, label="Training loss")
                ax.plot(ep, h["val_loss"], color=CAT[1], lw=1.2, ls="--", marker="s", ms=3, markevery=mev, label="Validation loss")
                ax.set_title(m); ax.set_xlabel("Epoch")
            for j in range(n, nrow * ncol):
                axes.flat[j].axis("off")
            for r in range(nrow):
                axes[r, 0].set_ylabel("Focal loss")
            hnd, lbl = axes[0, 0].get_legend_handles_labels()
            fig.tight_layout(h_pad=2.4, w_pad=1.2, rect=(0, 0, 1, 1 - 0.09 / nrow))
            fig.legend(hnd, lbl, loc="upper center", ncol=2, fontsize=7.5 * FONT_SCALE, frameon=False)
            save(fig, "03_learning_curves.png")
            fig, ax = plt.subplots(figsize=(PAGE_W, 3.2))
            for i, (m, h) in enumerate(H.items()):
                ep = np.arange(1, len(h["val_macro_f1"]) + 1)
                ax.plot(ep, h["val_macro_f1"], lw=1.2, color=CAT[i], marker=MARKERS[i % 4], ms=3, markevery=max(1, len(ep)//12), label=m)
            ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-F1"); ax.legend(ncol=2)
            ax.set_title("Validation macro-F1 per epoch (early stopping keeps the best)")
            save(fig, "03b_validation_macro_f1.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 03 learning curves -------------------': {ex}")

    # 04 confusion matrices ---------------------------------------------------
    try:
        if art is not None:
            s0 = art["seed"]
            canon = ["Hybrid_calibrated", "Hybrid_uncalibrated", "TabTransformer", "MLP-Mixer", "FT-Transformer",
                     "CNN", "BiLSTM", "DNN", "RandomForest", "XGBoost", "LightGBM", "DecisionTree_full", "DecisionTree_depth6"]
            show = [m for m in canon if exists(f"cm_{m}_{s0}.csv")]
            if show:
                cols = 3 if len(show) > 2 else len(show); rws = int(np.ceil(len(show) / cols))
                conf_w = 8.4                                   # wide enough that "100" fits in a 3-col cell
                pw = conf_w / cols
                fig, axes = plt.subplots(rws, cols, figsize=(conf_w, pw * rws * 1.18), squeeze=False)
                axes = axes.ravel()
                short = [n_[:12] for n_ in names]
                for ax, m in zip(axes, show):
                    cm = np.loadtxt(os.path.join(out_dir, f"cm_{m}_{s0}.csv"), delimiter=",")
                    cmn = 100 * cm / cm.sum(1, keepdims=True)
                    ax.imshow(cmn, cmap=seq, vmin=0, vmax=100); ax.grid(False)
                    for i in range(C):
                        for j in range(C):
                            ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=7.5 * FONT_SCALE,
                                    color="white" if cmn[i, j] > 55 else INK)
                    ax.set_xticks(range(C), short, rotation=40, ha="right", fontsize=7.5 * FONT_SCALE)
                    ax.set_yticks(range(C), short, fontsize=7.5 * FONT_SCALE); ax.set_title(_lab(m), fontsize=10 * FONT_SCALE)
                for ax in axes[len(show):]:
                    ax.axis("off")
                fig.supxlabel("Predicted class", fontsize=10 * FONT_SCALE); fig.supylabel("True class", fontsize=10 * FONT_SCALE)
                fig.suptitle("Row-normalised confusion matrices (%), natural-distribution test set",
                             fontsize=10 * FONT_SCALE)
                fig.tight_layout(); save(fig, "04_confusion_matrices.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 04 confusion matrices ----------------': {ex}")

    # 05 macro-F1 across seeds ------------------------------------------------
    try:
        if df is not None:
            g = df.groupby("model")["macro_f1"]; order = g.mean().sort_values().index
            fig, ax = plt.subplots(figsize=(6.6, 0.5 * len(order) + 1.2))
            for i, m in enumerate(order):
                v = 100 * df[df.model == m]["macro_f1"].values
                ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)),
                           s=12, color=_family_colour(m), alpha=0.45, zorder=2)
                ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=8,
                            color=_family_colour(m), ecolor=_family_colour(m), elinewidth=2, capsize=3, zorder=3)
                ax.text(v.mean(), i + 0.34, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=7 * FONT_SCALE, color=INK2)
            ax.set_yticks(range(len(order)), [_lab(m) for m in order]); ax.grid(axis="y", visible=False)
            ax.set_ylim(-0.7, len(order) - 1 + 0.9)                       # headroom so the title clears the top row
            ax.margins(x=0.14)                                            # right room so value labels are not clipped
            ax.set_xlabel("Macro-F1 (%), mean ± SD across ten splits (dots = individual splits)")
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=6, label=l) for c, l in
                               [(CAT[0], "Hybrid (calibrated)"), ("#8fb8ea", "Hybrid (uncalibrated)"),
                                ("#a9a8a2", "Deep baselines"), (INK2, "Tree models")]],
                      loc="upper left", fontsize=6.5 * FONT_SCALE)
            fig.suptitle("Macro-F1 by model (natural-distribution test set)", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "05_macro_f1_across_seeds.png")

            # 06 per-class F1 with error bars (R5.4): one panel per class, mean +- SD over the splits
            f1c = [c for c in df.columns if c.startswith("F1_")]
            if f1c:
                g6 = df.groupby("model")[f1c]
                Hm, Hs = 100 * g6.mean().loc[order], 100 * g6.std(ddof=1).loc[order]
                nspl = int(df.groupby("model").size().max())
                tab = pd.concat({"mean": Hm, "sd": Hs}, axis=1)
                tab.to_csv(os.path.join(out_dir, "per_class_f1_mean_sd.csv"))
                ncls = len(f1c)
                fig, axes = plt.subplots(1, ncls, figsize=(GRID_W, 0.36 * len(Hm) + 1.5), sharey=True)
                axes = np.atleast_1d(axes)
                for ax, c in zip(axes, f1c):
                    for i, m in enumerate(Hm.index):
                        v = 100 * df[df.model == m][c].values
                        ax.scatter(v, np.full(len(v), i), s=6, color=_family_colour(m), alpha=0.35, zorder=2)
                        ax.errorbar(Hm.loc[m, c], i, xerr=Hs.loc[m, c], fmt="o", ms=4.5,
                                    color=_family_colour(m), elinewidth=1.4, capsize=2.5, zorder=3)
                    ax.set_title(c[3:], fontsize=8)
                    ax.grid(axis="y", visible=False)
                    ax.tick_params(axis="x", labelsize=6.5 * FONT_SCALE)
                    lo_ = np.nanmin((Hm[c] - Hs[c]).values); ax.set_xlim(max(0, lo_ - 0.6), 100.3)
                axes[0].set_yticks(range(len(Hm)), [_lab(m) for m in Hm.index])
                fig.supxlabel(f"F1 (%), mean ± SD over {nspl} splits (small dots = individual splits)", fontsize=8)
                fig.tight_layout(w_pad=0.8)
                save(fig, "06_per_class_f1_errorbars.png")

            # 11 paired differences vs calibrated hybrid
            ref = "Hybrid_calibrated"
            if ref in df.model.values:
                a = df[df.model == ref].set_index("split")["macro_f1"]
                rowsd = []
                for m in df.model.unique():
                    if m == ref: continue
                    b = df[df.model == m].set_index("split")["macro_f1"].reindex(a.index)
                    d = 100 * (a - b).dropna()
                    if len(d) < 2: continue
                    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    rowsd.append((m, d.mean(), half, stats.ttest_rel(a.loc[d.index], b.loc[d.index]).pvalue))
                if rowsd:
                    rowsd.sort(key=lambda r: r[1]); k = len(rowsd)
                    fig, ax = plt.subplots(figsize=(PAGE_W, 0.42 * k + 1.4))
                    for i, (m, mu, h, p) in enumerate(rowsd):
                        sig = p * k < 0.05
                        ax.errorbar(mu, i, xerr=h, fmt="o", ms=7, color=_family_colour(m), elinewidth=2, capsize=3,
                                    mfc=_family_colour(m) if sig else "white")
                        ax.text(mu + h + 0.05, i, f"p={p:.3g}", va="center", fontsize=7.5, color=INK2)
                    ax.axvline(0, color=INK, lw=1)
                    ax.set_yticks(range(k), [_lab(r[0]) for r in rowsd]); ax.grid(axis="y", visible=False)
                    ax.set_xlabel("Macro-F1 difference, calibrated hybrid minus model (points), 95% CI")
                    fig.suptitle("Paired comparison across seeds (filled = significant after Bonferroni)",
                                 fontsize=9)
                    fig.tight_layout(rect=(0, 0, 1, 0.96))
                    save(fig, "11_paired_differences_vs_hybrid.png")

            # 12 timing (two panels, never a dual axis)
            # 12 timing with SD error bars and the run count (R5.6); log axes show the orders of magnitude
            if "train_s" in df.columns:
                gT = df.groupby("model")[["train_s", "infer_ms_per_flow"]]
                T, Ts, Tn = gT.mean().sort_values("train_s"), gT.std(ddof=1), df.groupby("model").size()
                Ts = Ts.reindex(T.index); Tn = Tn.reindex(T.index)
                fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 0.42 * len(T) + 1.4), sharey=True)
                cols = [_family_colour(m) for m in T.index]
                ek = dict(elinewidth=1, capsize=2, ecolor=INK)
                axes[0].barh([_lab(m) for m in T.index], T["train_s"], xerr=Ts["train_s"], color=cols,
                             height=0.6, error_kw=ek)
                axes[0].set_xscale("log"); axes[0].set_xlabel("Training (s, log)")
                axes[0].set_title("A. Training cost")
                axes[1].barh([_lab(m) for m in T.index], T["infer_ms_per_flow"], xerr=Ts["infer_ms_per_flow"],
                             color=cols, height=0.6, error_kw=ek)
                axes[1].set_xscale("log"); axes[1].set_xlabel("Inference (ms/flow, log)")
                axes[1].set_title("B. Inference cost")
                from matplotlib.ticker import NullFormatter, LogLocator
                for ax in axes:
                    ax.grid(axis="y", visible=False)
                    ax.xaxis.set_major_locator(LogLocator(base=100, numticks=4))
                    ax.xaxis.set_minor_formatter(NullFormatter())
                fig.supxlabel(f"Bars = mean, whiskers = ±1 SD over n = {int(Tn.min())} runs per model "
                              "(one per split, trained from scratch); a whisker reaching the axis means SD > mean",
                              fontsize=6.5)
                fig.tight_layout(w_pad=4.0); save(fig, "12_computational_cost.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 05 macro-F1 across seeds -------------': {ex}")

    # 07 ROC and 08 PR curves (seed 0) ------------------------------------------
    try:
        if art is not None and art["proba"]:
            from sklearn.metrics import roc_curve, precision_recall_curve
            yte = art["y_test"]; Y = np.eye(C)[yte]
            pick = [m for m in ["Hybrid_calibrated", "RandomForest", "MLP-Mixer", "TabTransformer"] if m in art["proba"]]
            ncol = 3 if C > 2 else C; nrow = int(np.ceil(C / ncol)); pw = GRID_W / ncol
            fpr_grid = np.logspace(-4, 0, 100); rc_grid = np.linspace(0, 1, 100)
            nsp = max(1, len(split_proba))
            SHORT = {"Hybrid_calibrated": "Hybrid", "RandomForest": "RF", "MLP-Mixer": "Mixer",
                     "TabTransformer": "TabTr"}
            score_rows = []
            for kind, fname in [("roc", "07_roc_curves_per_class.png"), ("pr", "08_precision_recall_per_class.png")]:
                fig, axes = plt.subplots(nrow, ncol, figsize=(GRID_W, pw * nrow * 1.12), sharey=True, squeeze=False)
                axes = axes.ravel(); table = {}
                for c in range(C):
                    ax = axes[c]
                    labels, means = [], []
                    for i, m in enumerate(pick):
                        curves, scores = [], []
                        for spid, (yy, pro) in split_proba.items():
                            P = pro.get(m)
                            if P is None or P.ndim != 2 or P.shape[1] <= c:
                                continue
                            yc = (yy == c).astype(int)
                            if yc.sum() == 0 or yc.sum() == len(yc):
                                continue
                            if kind == "roc":
                                f, t, _ = roc_curve(yc, P[:, c])
                                scores.append(roc_auc_score(yc, P[:, c]))
                                curves.append(np.interp(fpr_grid, f, t, left=0.0))
                            else:
                                pr, rc, _ = precision_recall_curve(yc, P[:, c])
                                scores.append(average_precision_score(yc, P[:, c]))
                                # sklearn returns recall in DECREASING order; np.interp needs it increasing.
                                # Use the interpolated (upper-envelope) precision, the standard PR convention.
                                r_up, p_up = rc[::-1], pr[::-1]
                                p_env = np.maximum.accumulate(p_up[::-1])[::-1]
                                curves.append(np.interp(rc_grid, r_up, p_env))
                        if curves:   # mean +- SD band across splits (error bars on the curves)
                            M = np.vstack(curves)
                            grid = fpr_grid if kind == "roc" else rc_grid
                            ax.plot(grid, M.mean(0), color=CAT[i], lw=1.2, label=_lab(m))
                            means.append((grid, M.mean(0)))
                            ax.fill_between(grid, np.clip(M.mean(0) - M.std(0), 0, 1),
                                            np.clip(M.mean(0) + M.std(0), 0, 1),
                                            color=CAT[i], alpha=0.12, linewidth=0)
                            stat = f"{np.mean(scores):.3f} ± {np.std(scores):.3f}"
                            score_rows.append({"curve": kind, "class": names[c], "model": m,
                                               "mean": float(np.mean(scores)), "sd": float(np.std(scores)),
                                               "n_splits": len(scores)})
                        else:        # fall back to the representative split
                            p0 = art["proba"][m][:, c]
                            if kind == "roc":
                                f, t, _ = roc_curve(Y[:, c], p0)
                                ax.plot(np.clip(f, 1e-5, 1), t, color=CAT[i], lw=1.2, label=_lab(m))
                            else:
                                pr, rc, _ = precision_recall_curve(Y[:, c], p0)
                                ax.plot(rc[::-1], np.maximum.accumulate(pr[::-1][::-1])[::-1], color=CAT[i],
                                        lw=1.2, label=_lab(m))
                            stat = f"{(roc_auc_score if kind == 'roc' else average_precision_score)(Y[:, c], p0):.3f}"
                        labels.append((m, stat))
                    table[names[c]] = dict(labels)
                    if kind == "roc":
                        ax.set_xscale("log"); ax.set_xlim(1e-4, 1)
                        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
                        ax.set_xticklabels(["$10^{-4}$", "", "$10^{-2}$", "", "1"])
                        ax.set_xlabel("False positive rate (log)")
                    else:
                        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("Recall")
                    ax.set_ylim(-0.02, 1.04)
                    ax.set_title(names[c], fontsize=10.5 * FONT_SCALE)
                for r in range(nrow):
                    axes[r * ncol].set_ylabel("True positive rate" if kind == "roc" else "Precision")
                fig.suptitle((f"One-vs-rest ROC curves (mean ± SD band across {nsp} splits)" if kind == "roc"
                              else f"Precision-recall curves (mean ± SD band across {nsp} splits)"),
                             fontsize=11.5 * FONT_SCALE)
                h_, l_ = axes[0].get_legend_handles_labels()
                empty = list(axes[C:])
                for ax in empty:
                    ax.axis("off")
                # score table (mean over splits; per-split SD is in roc_pr_scores.csv and shown as bands)
                ABBR = {"Browse": "Brw", "C2-beacon": "C2", "Credential-attack": "Cred",
                        "Exfiltration": "Exf", "Reconnaissance": "Rec"}
                cls_ = list(table.keys())
                def _mean(v): return v.split(" ± ")[0]
                tab = ["{:<6}".format("") + "".join("{:>6}".format(ABBR.get(k, k[:4])) for k in cls_)]
                for m in pick:
                    tab.append("{:<6}".format(SHORT.get(m, m)[:6]) +
                               "".join("{:>6}".format(_mean(table[k].get(m, "-"))[1:] if _mean(table[k].get(m, "-")).startswith("0")
                                                       else _mean(table[k].get(m, "-"))) for k in cls_))
                sds = [r["sd"] for r in score_rows if r["curve"] == kind]
                title_ = ("AUC" if kind == "roc" else "AP") + " by class, mean of splits"
                title_ += f" (SD ≤ {max(sds):.3f})" if sds else ""
                if empty:                                   # legend and score table in the spare grid cell
                    empty[0].legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=1,
                                    fontsize=7 * FONT_SCALE, frameon=False, handlelength=1.6, labelspacing=0.35)
                    empty[0].text(0.5, 0.47, title_, transform=empty[0].transAxes, ha="center", va="top",
                                  fontsize=5.6 * FONT_SCALE, color=INK2, style="italic")
                    empty[0].text(0.46, 0.38, "\n".join(tab), transform=empty[0].transAxes, ha="center", va="top",
                                  fontsize=5.3 * FONT_SCALE, family="DejaVu Sans Mono", color=INK, linespacing=1.3)
                    fig.tight_layout(w_pad=1.6, h_pad=1.4)
                else:
                    fig.tight_layout(rect=(0, 0.10, 1, 1))
                    fig.legend(h_, l_, loc="lower center", ncol=len(pick), fontsize=9 * FONT_SCALE)
                save(fig, fname)
            if score_rows:   # exact values for captions / tables
                pd.DataFrame(score_rows).to_csv(os.path.join(out_dir, "roc_pr_scores.csv"), index=False)

            # 10 reliability diagram
            rel = [m for m in ["Hybrid_uncalibrated", "Hybrid_calibrated"] if m in art["proba"]]
            if rel:
                fig, ax = plt.subplots(figsize=(PAGE_W*0.72, PAGE_W*0.62))
                ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
                for i, m in enumerate(rel):
                    P = art["proba"][m]; conf, hit = P.max(1), (P.argmax(1) == yte)
                    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
                    xs_, ys_, ece = [], [], 0.0
                    for b_ in range(10):
                        mk = idx == b_
                        if mk.sum() == 0: continue
                        xs_.append(conf[mk].mean()); ys_.append(hit[mk].mean())
                        ece += mk.mean() * abs(conf[mk].mean() - hit[mk].mean())
                    ax.plot(xs_, ys_, color=[CAT[1], CAT[0]][i], lw=2, marker="o", ms=6, label=f"{_lab(m)} (ECE {ece:.4f})")
                ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Observed accuracy")
                ax.set_title("Reliability of the top-class probability"); ax.legend(loc="lower right", fontsize=8)
                save(fig, "10_calibration_reliability.png")

            # 13 depth-3 decision tree (rule recovery, readable)
            if "tree3" in art:
                from sklearn.tree import plot_tree
                fig, ax = plt.subplots(figsize=(17.0, 6.0))
                plot_tree(art["tree3"], feature_names=art["feats"],
                          class_names=[names[int(c)] for c in art["tree3"].classes_], filled=False, impurity=False,
                          proportion=True, rounded=True, precision=2, fontsize=6, ax=ax)
                ax.text(0.0, -0.02, "value = class shares in the node, order: " + ", ".join(names),
                        transform=ax.transAxes, fontsize=6, color="0.35")
                fid_txt = ""
                if exists("surrogate_fidelity_summary.csv"):
                    fs_ = pd.read_csv(os.path.join(out_dir, "surrogate_fidelity_summary.csv"))
                    r3 = fs_[fs_.depth == 3]
                    if len(r3):
                        fid_txt = (f"; fidelity to the hybrid {100 * r3.fidelity_test_mean.iloc[0]:.1f} ± "
                                   f"{100 * r3.fidelity_test_std.iloc[0]:.1f}%")
                kind = art.get("tree3_kind", "ground_truth")
                ttl = ("Depth-3 surrogate of the calibrated hybrid" + fid_txt if kind == "surrogate"
                       else "Depth-3 decision tree on the same features")
                ax.set_title(ttl + " (thresholds on standardised values)", fontsize=8)
                save(fig, "13_decision_tree_depth3.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 07 ROC and 08 PR curves (seed 0) -----': {ex}")

    # 09 component ablation ------------------------------------------------------
    try:
        if exists("component_ablation.csv"):
            A = pd.read_csv(os.path.join(out_dir, "component_ablation.csv"))
            order = ["TabTransformer alone", "MLP-Mixer alone", "Fusion (val-tuned w), no calibration",
                     "Equal weights + calibration", "Tuned w + calibration", "Full: + benign threshold"]
            order = [o for o in order if o in A.configuration.values]
            fig, ax = plt.subplots(figsize=(PAGE_W, 0.5 * len(order) + 1.3))
            for i, o in enumerate(order):
                v = 100 * A[A.configuration == o]["macro_f1"].values
                col = CAT[0] if o.startswith("Full") else ("#8fb8ea" if "calibration" in o and "no" not in o else "#a9a8a2")
                ax.scatter(v, np.full(len(v), i), s=12, color=col, alpha=0.45)
                ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=8, color=col, elinewidth=2, capsize=3)
                ax.text(v.mean(), i + 0.3, f"{v.mean():.2f}", ha="center", fontsize=7.5, color=INK2)
            ax.set_yticks(range(len(order)), order); ax.grid(axis="y", visible=False); ax.invert_yaxis()
            ax.set_xlabel("Macro-F1 (%), mean ± SD across ten splits")
            fig.suptitle("Component ablation of the hybrid pipeline", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "09_component_ablation.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 09 component ablation ----------------': {ex}")

    # 14 feature ablation --------------------------------------------------------
    try:
        if exists("feature_ablation.csv"):
            FA = pd.read_csv(os.path.join(out_dir, "feature_ablation.csv"))
            if "split" not in FA.columns:
                FA["split"] = "single"
            nsp = FA["split"].nunique()
            agg = FA.groupby(["model", "n_removed"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
            agg.to_csv(os.path.join(out_dir, "feature_ablation_summary.csv"), index=False)
            fig, ax = plt.subplots(figsize=(PAGE_W, 3.4))
            for i, m in enumerate(agg.model.unique()):
                s_ = agg[agg.model == m]
                ax.errorbar(s_.n_removed + (i - 0.5) * 0.12, 100 * s_["mean"],
                            yerr=100 * s_["std"].fillna(0) if nsp > 1 else None,
                            color=CAT[i], lw=1.3, marker=MARKERS[i], ms=4, capsize=2.5, label=_lab(m))
            ax.set_xlabel("Top features removed (mutual-information order)")
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title("Feature ablation, retrained from scratch at each step" +
                         (f" (mean ± SD, {nsp} splits)" if nsp > 1 else ""), fontsize=9)
            ax.legend(loc="lower left")
            save(fig, "14_feature_ablation.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 14 feature ablation ------------------': {ex}")

    # 15-17 SHAP ----------------------------------------------------------------
    try:
        if exists("shap_values_hybrid.npy") and art is not None:
            sv = np.load(os.path.join(out_dir, "shap_values_hybrid.npy"))    # (n, F, C)
            xs = np.load(os.path.join(out_dir, "shap_X_sample.npy")) if exists("shap_X_sample.npy") else None
            feats = art["feats"]; imp = np.abs(sv).mean(0)                   # (F, C)
            top = np.argsort(imp.sum(1))[::-1][:15]
            fig, ax = plt.subplots(figsize=(PAGE_W, PAGE_W*0.72))
            left = np.zeros(len(top))
            for c in range(C):
                ax.barh([feats[j] for j in top][::-1], imp[top, c][::-1], left=left[::-1], color=CAT[c],
                        edgecolor="white", linewidth=1.5, height=0.65, label=names[c])
                left = left + imp[top, c]
            ax.grid(axis="y", visible=False); ax.set_xlabel("Mean |SHAP value| (stacked by class)")
            ax.legend(loc="lower right")
            fig.suptitle("SHAP importance of the full calibrated hybrid pipeline", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "15_shap_importance_by_class.png")
            if xs is not None:
                t12 = top[:12]
                ncol = 3 if C > 2 else C; nrow = int(np.ceil(C / ncol)); pw = GRID_W / ncol
                fig, axes = plt.subplots(nrow, ncol, figsize=(GRID_W, pw * nrow * 1.25), sharey=True, squeeze=False)
                axes = axes.ravel()
                for c in range(C):
                    ax = axes[c]
                    for r, j in enumerate(t12[::-1]):
                        v = xs[:, j]; vn = (v - v.min()) / (np.ptp(v) + 1e-12)
                        ax.scatter(sv[:, j, c], r + np.random.default_rng(r).uniform(-0.25, 0.25, len(v)),
                                   c=vn, cmap=feat_cmap, s=3, alpha=0.7, linewidths=0)
                    ax.axvline(0, color=INK2, lw=0.8); ax.set_title(names[c], fontsize=10.5 * FONT_SCALE); ax.set_xlabel("SHAP value")
                    ax.grid(axis="y", visible=False)
                for r in range(nrow):
                    axes[r * ncol].set_yticks(range(len(t12)), [feats[j] for j in t12[::-1]], fontsize=9 * FONT_SCALE)
                sm = plt.cm.ScalarMappable(cmap=feat_cmap); sm.set_array([0, 1])
                empty = list(axes[C:])
                for ax in empty:
                    ax.axis("off")
                if empty:                                   # colorbar sits in the spare grid cell, clear of the panels
                    cb = fig.colorbar(sm, ax=empty[0], fraction=0.32, pad=0.02, aspect=14)
                else:
                    cb = fig.colorbar(sm, ax=axes.tolist(), fraction=0.02, pad=0.01)
                cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.set_label("Feature value")
                fig.suptitle("SHAP beeswarm per class (each dot is one test flow)", fontsize=10 * FONT_SCALE)
                fig.tight_layout(h_pad=1.6, w_pad=1.2, rect=(0, 0, 1, 0.97)); save(fig, "16_shap_beeswarm_per_class.png")
                j = top[0]
                fig, ax = plt.subplots(figsize=(PAGE_W*0.8, 3.4))
                for c in range(C):
                    ax.scatter(xs[:, j], sv[:, j, c], s=5, color=CAT[c], marker=MARKERS[c % 4], alpha=0.55, linewidths=0, label=names[c])
                ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel(f"{feats[j]} (standardised)"); ax.set_ylabel("SHAP value")
                ax.set_title(f"SHAP dependence on the top feature: {feats[j]}"); ax.legend(fontsize=8)
                save(fig, "17_shap_dependence_top_feature.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 15-17 SHAP ---------------------------': {ex}")

    # 18 LIME -------------------------------------------------------------------
    try:
        if exists("lime_hybrid.json"):
            L = json.load(open(os.path.join(out_dir, "lime_hybrid.json")))
            from matplotlib.ticker import MaxNLocator
            cols = 2; rws = int(np.ceil(len(L) / cols))
            fig, axes = plt.subplots(rws, cols, figsize=(GRID_W, 1.75 * rws), squeeze=False)
            axes = axes.ravel()
            for ax, e in zip(axes, L):
                w = sorted(e["weights"], key=lambda kv: abs(kv[1]), reverse=True)[:6]   # 6 most influential
                w = sorted(w, key=lambda kv: kv[1])                                     # ascending for barh
                ax.barh([k for k, _ in w], [v for _, v in w], color=[CAT[0] if v > 0 else CAT[1] for _, v in w], height=0.6)
                ax.axvline(0, color=INK, lw=0.9); ax.grid(axis="y", visible=False)
                ax.tick_params(axis="y", labelsize=7 * FONT_SCALE); ax.tick_params(axis="x", labelsize=7.5 * FONT_SCALE)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.set_title(f"{e['class']}  #{e['test_row']} (p {e['prob']:.2f})", fontsize=9 * FONT_SCALE)
            for ax in axes[len(L):]:
                ax.axis("off")
            from matplotlib.patches import Patch
            fig.suptitle("LIME explanations of the calibrated hybrid (two correct flows per class)", fontsize=11 * FONT_SCALE)
            fig.tight_layout(rect=(0, 0.05, 1, 0.98), h_pad=1.6, w_pad=2.0)
            fig.legend(handles=[Patch(color=CAT[0], label="Supports the predicted class"),
                                Patch(color=CAT[1], label="Opposes the predicted class")],
                       loc="lower center", ncol=2, fontsize=9 * FONT_SCALE)
            save(fig, "18_lime_local_explanations.png")
    except Exception as ex:
        print(f"[visuals] skipped '# 18 LIME ------------------------------': {ex}")

    # 19 critical-difference diagram (Friedman + Nemenyi, Demsar 2006)
    try:
        if exists("cd_diagram.json"):
            cd = json.load(open(os.path.join(out_dir, "cd_diagram.json")))
            ranks = pd.Series(cd["avg_ranks"]).sort_values(); CD = cd["CD"]
            mods = [_lab(m) for m in ranks.index]; rv = ranks.values; k = len(rv)
            lo, hi = 1, k
            fig, ax = plt.subplots(figsize=(7.6, 0.42 * k + 2.2))
            ax.set_xlim(lo - 2.6, hi + 0.3); ax.set_ylim(0, k + 3.6); ax.axis("off")
            ax.plot([lo, hi], [k + 1, k + 1], color=INK, lw=1.5)
            for x in range(lo, hi + 1):
                ax.plot([x, x], [k + 1, k + 1.15], color=INK, lw=1.2)
                ax.text(x, k + 1.35, str(x), ha="center", va="bottom", fontsize=10 * FONT_SCALE)
            for i, (m, r) in enumerate(zip(mods, rv)):
                yv = k - i
                ax.plot([r, r], [k + 1, yv], color=CAT[0], lw=1.4)
                ax.plot([r, lo - 0.4], [yv, yv], color=CAT[0], lw=1.4)
                ax.text(lo - 0.5, yv, f"{m}  ({r:.2f})", ha="right", va="center", fontsize=10 * FONT_SCALE)
            ax.plot([lo, lo + CD], [k + 2.3, k + 2.3], color=INK, lw=3)
            ax.text(lo + CD / 2, k + 2.45, f"CD = {CD:.2f}", ha="center", va="bottom", fontsize=10 * FONT_SCALE)
            # connect groups whose rank gap < CD
            order = ranks.index.tolist(); yb2 = 0.4
            i = 0
            while i < k:
                j = i
                while j + 1 < k and (ranks.iloc[j + 1] - ranks.iloc[i]) < CD:
                    j += 1
                if j > i:
                    ax.plot([ranks.iloc[i] - 0.05, ranks.iloc[j] + 0.05], [yb2, yb2], color=INK2, lw=3)
                    yb2 += 0.35
                i = j + 1 if j > i else i + 1
            ax.set_title(f"Critical-difference diagram (Friedman p = {cd['friedman_p']:.1e}, N = {cd['N']} splits)",
                         fontsize=11 * FONT_SCALE)
            save(fig, "19_critical_difference.png")
    except Exception as ex:
        print(f"[visuals] skipped CD diagram: {ex}")

    # 20 ECE by model (calibration quality) -----------------------------------
    try:
        if df is not None and "ece" in df.columns:
            e = df.groupby("model")["ece"].agg(["mean", "std"]).sort_values("mean")
            fig, ax = plt.subplots(figsize=(PAGE_W, 0.42 * len(e) + 1.2))
            ax.barh([_lab(m) for m in e.index], e["mean"], xerr=e["std"], color=CAT[0],
                    error_kw=dict(elinewidth=1, capsize=2)); ax.invert_yaxis()
            ax.set_xlabel("Expected Calibration Error (lower is better)"); ax.grid(axis="y", visible=False)
            fig.suptitle("Calibration error by model", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "20_calibration_error_by_model.png")
    except Exception as ex:
        print(f"[visuals] skipped ECE figure: {ex}")

    # 21 obfuscation robustness (clean vs morphed) ----------------------------
    try:
        if exists("robustness_clean_vs_morphed.csv"):
            rr = pd.read_csv(os.path.join(out_dir, "robustness_clean_vs_morphed.csv"))
            cl = rr[rr["train_regime"] == "clean"].groupby("model")[["macro_f1_clean", "macro_f1_morphed"]].mean()
            cl = cl.sort_values("macro_f1_clean")
            has_aug = "augmented" in set(rr["train_regime"])
            ag = rr[rr["train_regime"] == "augmented"].groupby("model")["macro_f1_morphed"].mean() if has_aug else None
            fig, ax = plt.subplots(figsize=(PAGE_W, 0.6 * len(cl) + 1.2))
            yv = np.arange(len(cl)); h = 0.26 if has_aug else 0.38
            if has_aug:
                ax.barh(yv + h, 100 * cl["macro_f1_clean"], h, label="clean-trained, clean test", color=CAT[0])
                ax.barh(yv, 100 * cl["macro_f1_morphed"], h, label="clean-trained, obfuscated test", color=CAT[1])
                ax.barh(yv - h, 100 * ag.reindex(cl.index), h, label="obfuscation-aware, obfuscated test", color=CAT[2])
            else:
                ax.barh(yv + h / 2, 100 * cl["macro_f1_clean"], h, label="clean test", color=CAT[0])
                ax.barh(yv - h / 2, 100 * cl["macro_f1_morphed"], h, label="obfuscated test", color=CAT[1])
            ax.set_yticks(yv, [_lab(m) for m in cl.index]); ax.grid(axis="y", visible=False)
            ax.set_xlabel("Macro-F1 (%)"); ax.set_xlim(0, 100)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=7, frameon=False)
            ax.set_title("Robustness to obfuscation", fontsize=9, pad=48 if has_aug else 34)
            fig.tight_layout(); save(fig, "21_obfuscation_robustness.png")
    except Exception as ex:
        print(f"[visuals] skipped robustness figure: {ex}")

    # 22 benign-threshold sweep (FPR vs attack recall) ------------------------
    try:
        hyb_key = "Hybrid_calibrated"
        src = {sp: v for sp, v in split_proba.items() if hyb_key in v[1]}
        if not src and art is not None and art.get("proba", {}).get(hyb_key) is not None:
            src = {"representative": (art["y_test"], {hyb_key: art["proba"][hyb_key]})}
        if src:
            bi = names.index(label_benign(names))
            # Sweep the actual benign-aware temperature t used at decision time: scores[:,b] /= t.
            # t < 1 raises benign evidence (higher benign recall), t > 1 lowers it (more attacks caught).
            ts = np.geomspace(0.25, 4.0, 60); A, B, F = [], [], []
            for sp, (yy, pro) in src.items():
                P = pro[hyb_key]; atk = yy != bi; ben = yy == bi
                a_, b_, f_ = [], [], []
                for t in ts:
                    q = P.copy(); q[:, bi] = q[:, bi] / t; pred = q.argmax(1)
                    b_.append(float((pred[ben] == bi).mean()) if ben.any() else np.nan)   # benign recall
                    a_.append(float((pred[atk] != bi).mean()) if atk.any() else np.nan)   # attack recall
                    f_.append(float((pred[ben] != bi).mean()) if ben.any() else np.nan)   # benign flagged as attack
                A.append(a_); B.append(b_); F.append(f_)
            A, B, F = np.asarray(A), np.asarray(B), np.asarray(F)
            pd.DataFrame({"benign_temperature": ts,
                          "attack_recall_mean": A.mean(0), "attack_recall_std": A.std(0),
                          "benign_recall_mean": B.mean(0), "benign_recall_std": B.std(0),
                          "benign_false_positive_rate_mean": F.mean(0),
                          "benign_false_positive_rate_std": F.std(0),
                          "n_splits": len(src)}) \
                .to_csv(os.path.join(out_dir, "threshold_sweep.csv"), index=False)
            # plot only the admissible range t_b <= 1 (Section 3.3, Algorithm 1); CSV keeps the full sweep
            mk = ts <= 1.0 + 1e-9; tp = ts[mk]; Am, As_ = A.mean(0)[mk], A.std(0)[mk]; Bm, Bs_ = B.mean(0)[mk], B.std(0)[mk]
            fig, ax = plt.subplots(figsize=(PAGE_W, PAGE_W * 0.62))
            ax.plot(tp, Am, color=CAT[0], lw=1.6, label="attack recall")
            ax.fill_between(tp, np.clip(Am - As_, 0, 1), np.clip(Am + As_, 0, 1), color=CAT[0], alpha=0.15, linewidth=0)
            ax.plot(tp, Bm, color=CAT[1], lw=1.6, ls="--", label="benign recall")
            ax.fill_between(tp, np.clip(Bm - Bs_, 0, 1), np.clip(Bm + Bs_, 0, 1), color=CAT[1], alpha=0.15, linewidth=0)
            OP = 0.77
            ax.axvline(OP, color="0.5", lw=0.8, ls=":")
            ax.annotate(f"operating point (t_b = {OP:.2f})", xy=(OP, 0.84), fontsize=6 * FONT_SCALE, rotation=90,
                        va="center", ha="right", color="0.4")
            ax.set_xlim(tp.min(), 1.0); ax.set_xticks([0.25, 0.4, 0.6, 0.77, 0.9, 1.0])
            ax.set_xlabel("Benign temperature t_b"); ax.set_ylabel("Recall"); ax.legend(fontsize=7 * FONT_SCALE, loc="center", bbox_to_anchor=(0.5, 0.35))
            fig.suptitle(f"Benign-threshold trade-off (hybrid, mean ± SD over {len(src)} splits)", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "22_threshold_sweep.png")
    except Exception as ex:
        print(f"[visuals] skipped threshold sweep: {ex}")

    # A calibration before/after (ECE raw vs temperature vs isotonic) ----------
    try:
        cf = os.path.join(out_dir, "calibration_summary.csv")
        if os.path.exists(cf):
            cs = pd.read_csv(cf)
            cs = cs.sort_values("ece_raw_mean", ascending=False)
            labs = [_lab(m) for m in cs["model"]]
            x = np.arange(len(cs)); w = 0.26
            fig, ax = plt.subplots(figsize=(GRID_W, GRID_W * 0.42))
            ax.bar(x - w, cs["ece_raw_mean"], w, color=CAT[3], label="Raw")
            ax.bar(x, cs["ece_temperature_mean"], w, color=CAT[0], label="Temperature scaling")
            ax.bar(x + w, cs["ece_isotonic_mean"], w, color=CAT[2], label="Isotonic regression")
            ax.set_xticks(x, labs, rotation=40, ha="right", fontsize=7.5 * FONT_SCALE)
            ax.set_ylabel("Expected calibration error"); ax.legend(fontsize=7.5 * FONT_SCALE)
            ax.set_title("Post-hoc calibration: ECE before and after (lower is better)",
                         fontsize=10 * FONT_SCALE)
            fig.tight_layout(); save(fig, "A_calibration_beforeafter.png")
    except Exception as ex:
        print(f"[visuals] skipped A_calibration_beforeafter: {ex}")

    # B cross-defence leave-one-defence-out transfer --------------------------
    try:
        bf = os.path.join(out_dir, "cross_defense_robustness.csv")
        if os.path.exists(bf):
            cd = pd.read_csv(bf)
            defs = list(dict.fromkeys(cd["held_out_defence"]))
            cd = cd[~cd["model"].isin(["Hybrid_uncalibrated", "Hybrid_valprior"])]
            piv = cd.pivot_table(index="model", values="macro_f1", columns="held_out_defence")
            piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
            labs = [_lab(m) for m in piv.index]
            x = np.arange(len(piv)); w = 0.8 / max(len(defs), 1)
            fig, ax = plt.subplots(figsize=(GRID_W, GRID_W * 0.42))
            for i, d in enumerate(defs):
                ax.bar(x + (i - (len(defs) - 1) / 2) * w, piv[d], w, color=CAT[i % len(CAT)], label=d)
            ax.set_xticks(x, labs, rotation=40, ha="right", fontsize=7.5 * FONT_SCALE)
            ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
            ax.legend(title="Held-out\ndefence", fontsize=7.5 * FONT_SCALE, loc="upper left", bbox_to_anchor=(1.0, 1.0),
                      title_fontsize=7.5 * FONT_SCALE, frameon=False)
            ax.set_title("Cross-defence transfer (trained on two defences, tested on the unseen one)",
                         fontsize=8.5 * FONT_SCALE)
            fig.tight_layout(); save(fig, "B_cross_defense.png")
    except Exception as ex:
        print(f"[visuals] skipped B_cross_defense: {ex}")

    # C Tor<->I2P distribution shift ------------------------------------------
    try:
        cfl = os.path.join(out_dir, "distribution_shift.csv")
        if os.path.exists(cfl):
            ds = pd.read_csv(cfl)
            dirs = list(dict.fromkeys(ds["direction"]))
            ds = ds[~ds["model"].isin(["Hybrid_uncalibrated", "Hybrid_valprior"])]
            piv = ds.pivot_table(index="model", values="macro_f1", columns="direction")
            piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
            labs = [_lab(m) for m in piv.index]
            x = np.arange(len(piv)); w = 0.8 / max(len(dirs), 1)
            fig, ax = plt.subplots(figsize=(GRID_W, GRID_W * 0.42))
            for i, d in enumerate(dirs):
                ax.bar(x + (i - (len(dirs) - 1) / 2) * w, piv[d], w, color=CAT[i % len(CAT)], label=d)
            ax.set_xticks(x, labs, rotation=40, ha="right", fontsize=7.5 * FONT_SCALE)
            ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
            ax.legend(title="Transfer direction", fontsize=7.5 * FONT_SCALE, ncol=len(dirs), loc="upper right",
                      title_fontsize=7.5 * FONT_SCALE, frameon=False)
            ax.set_title("Cross-network transfer (trained on one overlay, tested on the other)",
                         fontsize=8.5 * FONT_SCALE)
            fig.tight_layout(); save(fig, "C_dist_shift.png")
    except Exception as ex:
        print(f"[visuals] skipped C_dist_shift: {ex}")

    print(f"[visuals] {len(made)} figures saved to ./{vis_dir}/: " + ", ".join(made))



# ----------------------------------------------------------------- significance suite
def significance_suite(df, out_dir, ref_model, test_ratio=0.15, rope=0.01):
    """Friedman + Nemenyi (Demsar 2006), McNemar (top-2), and the Bayesian correlated t-test
    (Benavoli et al. 2017). Blocks = splits (seeds and/or folds). Writes CSVs + cd_diagram.json."""
    from scipy import stats
    piv = df.pivot_table(index="split", columns="model", values="macro_f1")
    piv = piv.dropna(axis=1)                      # models present in every split
    models = list(piv.columns); k = len(models); N = len(piv)
    res = {"n_blocks": int(N), "models": models}
    if k >= 3 and N >= 2:
        chi, p = stats.friedmanchisquare(*[piv[m].values for m in models])
        ranks = piv.rank(axis=1, ascending=False).mean(0)     # rank 1 = best
        q = NEMENYI_Q05.get(k, 3.4)
        cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
        res["friedman_chi2"], res["friedman_p"] = float(chi), float(p)
        res["nemenyi_CD"] = float(cd)
        res["avg_ranks"] = {m: float(ranks[m]) for m in models}
        json.dump({"avg_ranks": res["avg_ranks"], "CD": float(cd), "friedman_p": float(p), "N": int(N)},
                  open(os.path.join(out_dir, "cd_diagram.json"), "w"), indent=2)
        print(f"[stats] Friedman chi2={chi:.2f}, p={p:.2e} | Nemenyi CD={cd:.3f} (k={k}, N={N})")

    # Bayesian correlated t-test of ref vs each other model (proposed - baseline)
    rows = []
    if ref_model in piv.columns:
        rho = test_ratio / (1 - test_ratio)
        for m in models:
            if m == ref_model:
                continue
            x = (piv[ref_model] - piv[m]).values
            n = len(x); mean = x.mean(); var = x.var(ddof=1)
            sd = np.sqrt(var * (1.0 / n + rho)) if var > 0 else 1e-9
            dof = n - 1
            left = stats.t.cdf((-rope - mean) / sd, dof)          # baseline better
            right = 1 - stats.t.cdf((rope - mean) / sd, dof)      # ref (proposed) better
            rope_p = max(0.0, 1 - left - right)
            # frequentist companions
            tp = stats.ttest_rel(piv[ref_model], piv[m]).pvalue if np.any(x != 0) else 1.0
            try:
                wp = stats.wilcoxon(piv[ref_model], piv[m]).pvalue
            except ValueError:
                wp = 1.0
            # R5.3: Nemenyi pairwise p for the same pair, so the rank test and the t-test sit side by side
            nem_p = np.nan; rank_gap = np.nan
            if "avg_ranks" in res:
                from scipy.stats import studentized_range
                rank_gap = abs(res["avg_ranks"][m] - res["avg_ranks"][ref_model])
                z = rank_gap / np.sqrt(k * (k + 1) / (6.0 * N))
                nem_p = float(studentized_range.sf(z * np.sqrt(2), k, np.inf))
            try:
                sw_p = float(stats.shapiro(x).pvalue) if n >= 3 and np.ptp(x) > 0 else np.nan
            except Exception:
                sw_p = np.nan
            n_cmp = k - 1
            rows.append({"reference": ref_model, "vs": m, "mean_diff_macroF1": mean,
                         "P(ref_better)": right, "P(rope)": rope_p, "P(baseline_better)": left,
                         "paired_t_p": tp, "paired_t_p_bonferroni": min(1.0, tp * n_cmp),
                         "wilcoxon_p": wp, "rank_gap": rank_gap, "nemenyi_CD": res.get("nemenyi_CD", np.nan),
                         "nemenyi_p": nem_p, "shapiro_p_differences": sw_p,
                         "t_sig_bonf": bool(tp * n_cmp < 0.05), "nemenyi_sig": bool(nem_p < 0.05),
                         "bayes_ref_better_gt_0.95": bool(right > 0.95)})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "bayesian_and_paired_tests.csv"), index=False)

    # McNemar on the top-2 models by mean macro-F1, first available split
    order = df.groupby("model")["macro_f1"].mean().sort_values(ascending=False)
    if len(order) >= 2:
        a, b = order.index[0], order.index[1]
        for sp in sorted(df["split"].unique()):
            fp = os.path.join(out_dir, f"predictions_{sp}.npz")
            if not os.path.exists(fp):
                continue
            d = np.load(fp, allow_pickle=True)
            if a in d.files and b in d.files:
                yt = d["y_test"]; ra = d[a] == yt; rb = d[b] == yt
                n01 = int(np.sum(~ra & rb)); n10 = int(np.sum(ra & ~rb))
                chi = (abs(n10 - n01) - 1) ** 2 / (n10 + n01) if (n10 + n01) else 0.0
                pmc = stats.chi2.sf(chi, 1)
                pd.DataFrame([{"model_A": a, "model_B": b, "split": sp,
                               "A_right_B_wrong": n10, "A_wrong_B_right": n01,
                               "mcnemar_chi2": chi, "mcnemar_p": pmc}]).to_csv(
                    os.path.join(out_dir, "mcnemar_top2.csv"), index=False)
                print(f"[stats] McNemar {a} vs {b} on {sp}: chi2={chi:.2f}, p={pmc:.2e}")
                break
    return res


# ----------------------------------------------------------------- statistics
def paired_tests(df, ref, out_dir):
    out = []
    others = [m for m in df.model.unique() if m != ref]
    for m in others:
        key = "split" if "split" in df.columns else "seed"
        a = df[df.model == ref].sort_values(key)
        b = df[df.model == m].sort_values(key)
        if len(a) < 2 or len(a) != len(b):
            continue
        for metric in ["accuracy", "macro_f1"]:
            d = a[metric].values - b[metric].values
            t_p = stats.ttest_rel(a[metric].values, b[metric].values).pvalue if np.any(d != 0) else 1.0
            try:
                w_p = stats.wilcoxon(a[metric].values, b[metric].values).pvalue
            except ValueError:
                w_p = 1.0
            try:   # R2.5: normality of the paired differences (assumption of the paired t-test)
                sw_p = float(stats.shapiro(d).pvalue) if len(d) >= 3 and np.ptp(d) > 0 else np.nan
            except Exception:
                sw_p = np.nan
            out.append({"reference": ref, "vs": m, "metric": metric, "mean_diff": d.mean(),
                        "sd_diff": d.std(ddof=1), "n_pairs": len(d),
                        "t_p": t_p, "t_p_bonferroni": min(1, t_p * len(others)),
                        "wilcoxon_p": w_p, "wilcoxon_p_bonferroni": min(1, w_p * len(others)),
                        "shapiro_p_differences": sw_p})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(out_dir, f"paired_tests_vs_{ref}.csv"), index=False)
    return res


def _prep_firstsplit(X_df, y, args, seed=42):
    """Minimal preprocessing of one stratified split, reused by the ablations (train/val/test)."""
    idx = np.arange(len(y))
    i_tmp, i_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    i_tr, i_va = train_test_split(i_tmp, test_size=0.15 / 0.85, stratify=y[i_tmp], random_state=seed)
    imp = SimpleImputer(strategy="median").fit(X_df.iloc[i_tr])
    Xtr, Xva, Xte = (imp.transform(X_df.iloc[i]) for i in (i_tr, i_va, i_te))
    Xtr, Xva, Xte = (np.sign(A) * np.log1p(np.abs(A)) for A in (Xtr, Xva, Xte))
    ytr, yva, yte = y[i_tr], y[i_va], y[i_te]
    sel = SelectKBest(lambda X, Y: mutual_info_classif(X, Y, random_state=seed), k=min(args.k, Xtr.shape[1]))
    sel.fit(Xtr, ytr)
    Xtr, Xva, Xte = sel.transform(Xtr), sel.transform(Xva), sel.transform(Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = (np.clip(sc.transform(A), -10, 10) for A in (Xtr, Xva, Xte))
    return Xtr, ytr, Xva, yva, Xte, yte


def imbalance_ablation(X_df, y, args, out_dir, C, names):
    """R3.1.5: isolate EVERY imbalance mechanism on one representative deep model (MLP-Mixer):
    SMOTE on/off x inverse-prior class weights on/off x focal loss vs plain cross-entropy.
    Tests whether SMOTE + focal loss + class weights double-correct; this grid
    shows whether each mechanism contributes alone and whether combining them distorts the
    boundary. Eight configurations, first split, fixed seed."""
    print("\n[ablation] imbalance handling (loss x SMOTE x class-weight) on MLP-Mixer, first split")
    Xtr, ytr, Xva, yva, Xte, yte = _prep_firstsplit(X_df, y, args)
    zoo = build_dl(); F = Xtr.shape[1]; rows = []
    for loss_type in ("focal", "ce"):
        for use_smote in (False, True):
            for use_cw in (False, True):
                set_seed(42)
                if use_smote:
                    Xb, yb = balance_train(Xtr, ytr, args.cap_per_class, 42)
                    Xb, yb = per_class_subset(Xb, yb, args.subset_per_class, 42)
                else:
                    Xb, yb = per_class_subset(Xtr, ytr, args.subset_per_class, 42)
                cw = (1.0 / np.power(priors(yb, C), 1.2)) if use_cw else np.ones(C)
                cw = cw / cw.mean()
                model = zoo["MLP-Mixer"](F, C)
                model = train_dl(model, Xb, yb, Xva, yva, cw, args, loss_type=loss_type)
                proba = softmax_np(dl_logits(model, Xte))
                m = evaluate(yte, proba.argmax(1), proba, C)
                rows.append({"loss": loss_type, "SMOTE": use_smote, "class_weight": use_cw,
                             "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                             **{f"R_{names[i]}": m[f"R_{i}"] for i in range(C)}})
                print(f"   loss={loss_type:5s} SMOTE={use_smote!s:5s} class_weight={use_cw!s:5s} "
                      f"-> macro-F1 {m['macro_f1']:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "imbalance_ablation.csv"), index=False)


def cic_sanity(args, out_dir, keep_set=None, train_X=None):
    """R5: independent Tor-vs-NonTor check on CIC-Darknet2020 (its OWN labelled task). Every model
    family is evaluated, including the proposed hybrid, under the identical training recipe. Any CIC
    rows that duplicate the training groundtruth (on the shared features) are removed first, so the
    check is independent of the data used to train the headline models."""
    path = getattr(args, "cic_file", "cic_tor_detection.csv")
    if not os.path.exists(path):
        print(f"[cic] {path} not found, skipping CIC sanity check"); return
    print(f"\n[cic] independent Tor-vs-NonTor check on {path} (all model families)")
    d = pd.read_csv(path, low_memory=False)
    if "Label" not in d.columns:
        print("[cic] no Label column, skipping"); return
    d["_y"] = (d["Label"].astype(str).str.strip().str.lower() == "tor").astype(int)
    Xc = d.drop(columns=[c for c in ["Label", "_y"] if c in d.columns])
    Xc = Xc.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    Xc = Xc.loc[:, Xc.notna().any()]
    # Independence guard: drop CIC rows whose feature vector duplicates a training-set row.
    if train_X is not None:
        common = [c for c in Xc.columns if c in train_X.columns]
        if common:
            key = lambda D: set(map(tuple, np.round(D[common].fillna(0).to_numpy(float), 3)))
            tr = key(train_X); mask = np.array([t not in tr for t in map(
                tuple, np.round(Xc[common].fillna(0).to_numpy(float), 3))])
            removed = int((~mask).sum())
            if removed:
                print(f"[cic] removed {removed} CIC rows that duplicate training flows on {len(common)} shared features")
            d, Xc = d.loc[mask].reset_index(drop=True), Xc.loc[mask].reset_index(drop=True)
    yb = d["_y"].to_numpy(int)
    if len(np.unique(yb)) < 2 or np.bincount(yb).min() < 10:
        print("[cic] not enough of both classes after dedup; skipping"); return
    names2 = ["NonTor", "Tor"]
    i_tmp, i_te = train_test_split(np.arange(len(yb)), test_size=0.3, stratify=yb, random_state=42)
    i_tr, i_va = train_test_split(i_tmp, test_size=0.1765, stratify=yb[i_tmp], random_state=42)
    r = _fit_eval_block(Xc.iloc[i_tr], yb[i_tr], Xc.iloc[i_va], yb[i_va], Xc.iloc[i_te], yb[i_te],
                        args, 2, names2, keep_set, return_preds=True)
    rows_d, preds = r if isinstance(r, tuple) else (r, {})
    yte = yb[i_te]; rows = []
    for name in rows_d:
        yp = preds.get(name)
        rec = {"model": name, "accuracy": rows_d[name]["accuracy"], "macro_f1": rows_d[name]["macro_f1"]}
        if yp is not None:
            rec["tor_recall"] = recall_score(yte, yp, pos_label=1, zero_division=0)
            rec["tor_precision"] = precision_score(yte, yp, pos_label=1, zero_division=0)
        rows.append(rec)
        print(f"   {name:18s} acc {rec['accuracy']:.4f}  macroF1 {rec['macro_f1']:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "cic_tor_detection_results.csv"), index=False)


# ----------------------------------------------------------------- shared single-split trainer
def _fit_eval_block(Xtr_df, ytr, Xva_df, yva, Xte_df, yte, args, C, names, keep,
                    extra_df=None, extra_y=None, seed=42, return_preds=False, balance="smote", info=None):
    """Preprocess, train the requested models on one split, and return macro-F1/accuracy on the
    test rows. Shared by the distribution-shift and cross-defence experiments so they use the
    exact same recipe as the headline run. No file writing, no XAI.
    balance (R2.2): "smote" = headline recipe; "smote_cap" = SMOTE that raises each minority class to
    at most args.smote_cap_multiplier x its real count; "none" = no resampling, inverse-prior class
    weights in the loss (deep) and sample weights (trees). info: optional dict that receives the
    selected features and the per-class real/synthetic counts of the training set."""
    set_seed(seed)
    imp = SimpleImputer(strategy="median").fit(Xtr_df)
    def slog(A): return np.sign(A) * np.log1p(np.abs(A))
    Xtr = slog(imp.transform(Xtr_df)); Xva = slog(imp.transform(Xva_df)); Xte = slog(imp.transform(Xte_df))
    rng = np.random.default_rng(seed); mi = rng.choice(len(ytr), min(len(ytr), 60000), replace=False)
    sel = SelectKBest(lambda X, Y: mutual_info_classif(X, Y, random_state=seed), k=min(args.k, Xtr.shape[1]))
    sel.fit(Xtr[mi], ytr[mi])
    Xtr, Xva, Xte = sel.transform(Xtr), sel.transform(Xva), sel.transform(Xte)
    sc = StandardScaler().fit(Xtr)
    clip = lambda A: np.clip(sc.transform(A), -10, 10)
    Xtr, Xva, Xte = clip(Xtr), clip(Xva), clip(Xte)
    if extra_df is not None and len(extra_df):
        Xtr = np.vstack([Xtr, clip(sel.transform(slog(imp.transform(extra_df))))])
        ytr = np.concatenate([ytr, np.asarray(extra_y)])
    ytr_nat = np.asarray(ytr).copy()          # natural (pre-SMOTE) training labels
    global NAT_PRIOR
    NAT_PRIOR = priors(ytr_nat, C)
    real = np.bincount(ytr_nat, minlength=C)
    if balance == "none":
        bal = np.bincount(ytr, minlength=C)
        Xb, yb = per_class_subset(Xtr, ytr, args.subset_per_class, seed)
    elif balance == "smote_cap":
        mult = getattr(args, "smote_cap_multiplier", 5)
        tgt = int(min(args.cap_per_class, real.max()))
        up = {c: int(min(tgt, mult * n)) for c, n in enumerate(real) if 0 < n < min(tgt, mult * n)}
        Xb, yb = Xtr, ytr
        if up:
            kk = max(1, min(5, real[real > 0].min() - 1))
            Xb, yb = SMOTE(sampling_strategy=up, k_neighbors=kk, random_state=seed).fit_resample(Xb, yb)
        bal = np.bincount(yb, minlength=C)
        Xb, yb = per_class_subset(Xb, yb, args.subset_per_class, seed)
    else:
        Xb, yb = balance_train(Xtr, ytr, args.cap_per_class, seed)
        bal = np.bincount(yb, minlength=C)
        Xb, yb = per_class_subset(Xb, yb, args.subset_per_class, seed)
    train_prior = priors(yb, C)
    after = np.bincount(yb, minlength=C)
    if info is not None:
        info["features"] = list(np.array(Xtr_df.columns)[sel.get_support()])
        info["real_train"] = real.tolist(); info["final_train"] = after.tolist()
        # synthetic share of each class: SMOTE rows / all rows of that class after balancing; the
        # per-class subset is a random draw, so the final training set keeps the same share on average
        info["balanced_train"] = bal.tolist()
        info["synthetic_share"] = [float(max(0, bal[c] - real[c]) / bal[c]) if bal[c] else 0.0 for c in range(C)]
    if balance == "none":
        cwv = 1.0 / priors(yb, C); cwv = cwv / cwv.mean()     # inverse-prior weights, mean 1
    else:
        cwv = np.ones(C)
    sw = cwv[yb]

    def _score(yp):
        p_, r_, f_, _ = precision_recall_fscore_support(yte, yp, labels=range(C), zero_division=0)
        return {"macro_f1": f1_score(yte, yp, average="macro"), "accuracy": accuracy_score(yte, yp),
                **{f"F1_{names[i]}": float(f_[i]) for i in range(C)},
                **{f"R_{names[i]}": float(r_[i]) for i in range(C)}}
    rows = {}; preds = {}
    for name, model in classical_models(seed, args.threads, keep).items():
        try:
            if balance == "none":
                model.fit(Xb, yb, sample_weight=sw)
            else:
                model.fit(Xb, yb)
            yp = np.asarray(model.predict(Xte)).ravel().astype(int)
            rows[name] = _score(yp)
            preds[name] = yp
        except Exception as ex:
            print(f"   [fit_eval] {name} skipped ({ex})")
    if not args.skip_dl:
        import torch; torch.set_num_threads(args.threads)
        zoo = build_dl(); F = Xb.shape[1]; cw = cwv
        want_hybrid = (keep is None) or ("Hybrid_calibrated" in keep)
        need = set(zoo) if keep is None else (set(keep) & set(zoo))
        if want_hybrid:
            need |= {"TabTransformer", "MLP-Mixer"}
        trained = {}
        for name, cls in zoo.items():
            if name not in need:
                continue
            set_seed(seed); m = train_dl(cls(F, C), Xb, yb, Xva, yva, cw, args)
            trained[name] = m
            if keep is None or name in keep:
                yp = dl_logits(m, Xte).argmax(1)
                rows[name] = _score(yp)
                preds[name] = yp
        if want_hybrid and "TabTransformer" in trained and "MLP-Mixer" in trained:
            bi = names.index(label_benign(names))
            hyb = HybridPipeline(trained["TabTransformer"], trained["MLP-Mixer"], bi, C)
            hyb.fit(Xva, yva, train_prior, args.min_benign_recall)
            yp = hyb.predict(Xte)
            rows["Hybrid_calibrated"] = _score(yp)
            preds["Hybrid_calibrated"] = yp
            if getattr(args, "hybrid_variants", False):
                # (a) fusion only: no prior shift, no benign threshold
                yp0, _ = hyb.predict_uncal(Xte)
                rows["Hybrid_uncalibrated"] = _score(yp0)
                preds["Hybrid_uncalibrated"] = yp0
                # (b) prior shift toward the natural TRAINING class mix (pre-SMOTE) instead of validation
                hyb2 = HybridPipeline(trained["TabTransformer"], trained["MLP-Mixer"], bi, C)
                other = "val" if PRIOR_TARGET == "train" else "train"
                hyb2.fit(Xva, yva, train_prior, args.min_benign_recall,
                         target_prior=priors(yva, C) if other == "val" else priors(ytr_nat, C))
                yp2 = hyb2.predict(Xte)
                key = f"Hybrid_{other}prior"
                rows[key] = _score(yp2)
                preds[key] = yp2
    return (rows, preds) if return_preds else rows


def distribution_shift(X_df, y, source, args, out_dir, C, names, keep_set):
    """Train on Tor, test on I2P (and the reverse): a cross-protocol generalisation table.
    This is the distribution-shift evaluation the limitations section refers to."""
    if source is None:
        print("[shift] no network_source column; skipping"); return
    s = source.astype(str).str.lower().values
    tor = np.where(np.isin(s, ["1", "1.0", "tor"]))[0]
    i2p = np.where(np.isin(s, ["2", "2.0", "i2p"]))[0]
    if len(tor) < 50 or len(i2p) < 50:
        print(f"[shift] need both protocols (Tor={len(tor)}, I2P={len(i2p)}); skipping"); return
    out = []
    for tag, tr, te in [("Tor->I2P", tor, i2p), ("I2P->Tor", i2p, tor)]:
        # a test protocol must contain every class for a meaningful macro-F1
        if len(np.unique(y[te])) < C or min(np.bincount(y[tr], minlength=C)) < 2:
            print(f"[shift] {tag}: a protocol is missing classes or too few samples; skipping this direction"); continue
        try:
            i_tr, i_va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42)
            print(f"[shift] {tag}: train {len(i_tr)}, val {len(i_va)}, test {len(te)}")
            rows = _fit_eval_block(X_df.iloc[i_tr], y[i_tr], X_df.iloc[i_va], y[i_va],
                                   X_df.iloc[te], y[te], args, C, names, keep_set)
            for m, r in rows.items():
                out.append({"direction": tag, "model": m, "macro_f1": r["macro_f1"], "accuracy": r["accuracy"]})
        except Exception as ex:
            print(f"[shift] {tag}: skipped ({ex})")
    if out:
        pd.DataFrame(out).to_csv(os.path.join(out_dir, "distribution_shift.csv"), index=False)
        print("[shift] wrote distribution_shift.csv")


def holdout_generalisation(X_df, y, args, out_dir, C, names, keep_set, groups, order):
    """R1, R3 1.4, R4: leakage-resistant generalisation tests that complement the random splits.
    temporal       : flows ordered by stream start time (row order only if no timestamp); earliest 70%
                     train, next 15% validation, latest 15% test.
    temporal_fc1-3 : forward-chaining origins (train on the first 55/65/75%, validate on the next 10%,
                     test on the next 15%), giving a mean +- SD for the time-based estimate.
    session_<key>  : GroupShuffleSplit on each session key (activity burst, pcap file); no group appears
                     in both train and test. Up to 3 valid draws per key.
    random         : one stratified 70/15/15 random split under the same recipe, as the reference.
    Also writes session_overlap.csv: how many random-split test flows share a group with training,
    i.e. how much session leakage the random protocol actually permits.
    Writes generalisation_splits.csv and generalisation_summary.csv."""
    out = []; overlap = []
    n = len(y); idx = np.arange(n)

    def run(tag, i_tr, i_va, i_te):
        if len(np.unique(y[i_tr])) < C or len(np.unique(y[i_te])) < 2:
            print(f"[generalisation] {tag}: a class is missing from train or test; skipped"); return False
        print(f"[generalisation] {tag}: train {len(i_tr)}, val {len(i_va)}, test {len(i_te)}")
        rows, preds = _fit_eval_block(X_df.iloc[i_tr], y[i_tr], X_df.iloc[i_va], y[i_va],
                                      X_df.iloc[i_te], y[i_te], args, C, names, keep_set, return_preds=True)
        present = np.unique(y[i_te])
        for m, r in rows.items():
            f1p = f1_score(y[i_te], preds[m], labels=present, average="macro") if m in preds else np.nan
            out.append({"split_type": tag, "model": m, "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                        "macro_f1_present_classes": f1p, "test_classes": int(len(present)),
                        "n_train": len(i_tr), "n_test": len(i_te),
                        **{f"n_test_{names[c]}": int(np.sum(y[i_te] == c)) for c in range(C)},
                        **{kk: vv for kk, vv in r.items() if kk.startswith(("F1_", "R_"))}})
        pd.DataFrame(out).to_csv(os.path.join(out_dir, "generalisation_splits.csv"), index=False)
        return True

    # --- random reference split (same recipe, so the drop is measured like-for-like) ---
    try:
        i_rest, i_te = train_test_split(idx, test_size=0.15, random_state=42, stratify=y)
        i_tr, i_va = train_test_split(i_rest, test_size=0.1765, random_state=42, stratify=y[i_rest])
        run("random", i_tr, i_va, i_te)
        for k, g in (groups or {}).items():
            share = float(np.isin(g[i_te], np.unique(g[i_tr])).mean())
            overlap.append({"group_key": k, "n_groups": int(len(pd.unique(g))),
                            "random_split_test_flows_sharing_a_group_with_train": round(share, 4)})
            print(f"[generalisation] random split: {100*share:.1f}% of test flows share a '{k}' group with train")
    except Exception as ex:
        print(f"[generalisation] random reference skipped ({ex})")

    # --- temporal split and forward-chaining origins ---
    try:
        if order is None or not np.isfinite(order).any():
            print("[generalisation] no timestamp column found; using row order as the temporal proxy")
            key = idx.astype(float)
        else:
            key = order
            print(f"[generalisation] temporal key spans {(np.nanmax(key) - np.nanmin(key)) / 86400:.1f} days")
        ok = np.isfinite(key)
        if (~ok).any():
            print(f"[generalisation] {int((~ok).sum()):,} flows without a timestamp are left out of the temporal splits")
        srt = idx[ok][np.argsort(key[ok], kind="stable")]; nt = len(srt)
        a, b = int(0.70 * nt), int(0.85 * nt)
        run("temporal", srt[:a], srt[a:b], srt[b:])
        for j, f in enumerate((0.55, 0.65, 0.75), 1):
            a, b, c = int(f * nt), int((f + 0.10) * nt), int((f + 0.25) * nt)
            run(f"temporal_fc{j}", srt[:a], srt[a:b], srt[b:c])
    except Exception as ex:
        print(f"[generalisation] temporal split skipped ({ex})")

    # --- session-disjoint splits, one experiment per group key ---
    from sklearn.model_selection import GroupShuffleSplit
    for k, g in (groups or {}).items():
        try:
            uniq = pd.unique(g)
            if len(uniq) < 4:
                print(f"[generalisation] '{k}': only {len(uniq)} groups; too few for a session split; skipped")
                continue
            gss = GroupShuffleSplit(n_splits=30, test_size=0.15, random_state=42)
            done = 0
            for rep, (i_rest, i_te) in enumerate(gss.split(idx, y, g)):
                if len(np.unique(y[i_rest])) < C or len(np.unique(y[i_te])) < C:
                    continue      # every class must be present on both sides; try the next draw
                # validation is also group-disjoint from training
                gv = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=rep)
                r_tr, r_va = next(gv.split(i_rest, y[i_rest], g[i_rest]))
                i_tr, i_va = i_rest[r_tr], i_rest[r_va]
                if len(np.unique(y[i_tr])) < C:
                    continue
                assert not set(g[i_tr]) & set(g[i_te]), "group overlap between train and test"
                if run(f"session_{k}_rep{done}", i_tr, i_va, i_te):
                    done += 1
                if done >= 3:
                    break
            if done == 0:
                print(f"[generalisation] '{k}': no draw kept every class on both sides; skipped")
        except Exception as ex:
            print(f"[generalisation] session split on '{k}' skipped ({ex})")

    if out:
        d = pd.DataFrame(out)
        d.to_csv(os.path.join(out_dir, "generalisation_splits.csv"), index=False)
        d["family"] = d["split_type"].str.replace(r"_rep\d+$", "", regex=True).str.replace(r"_fc\d+$", "_fc", regex=True)
        f1cols = [c for c in d.columns if c.startswith("F1_")]
        sm = d.groupby(["family", "model"])[["macro_f1", "macro_f1_present_classes", "accuracy"] + f1cols].agg(["mean", "std", "count"])
        sm.columns = [f"{a}_{b}" for a, b in sm.columns]
        sm.to_csv(os.path.join(out_dir, "generalisation_summary.csv"))
        print("[generalisation] wrote generalisation_splits.csv and generalisation_summary.csv")
        print(sm[["macro_f1_mean", "macro_f1_std", "macro_f1_count"]].round(4).to_string())
    if overlap:
        pd.DataFrame(overlap).to_csv(os.path.join(out_dir, "session_overlap.csv"), index=False)


def label_independence_audit(X_df, y, names, out_dir, args):
    """R1: quantify how far the content-derived labels are from being a restatement of the flow
    features. For each class (one-vs-rest) it reports the single most predictive flow feature, its
    AUC and its mutual information. A high single-feature AUC would mean one feature nearly encodes
    the label (circularity); low values support label-feature independence. Writes
    label_feature_audit.csv."""
    X = X_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    feats = list(X.columns); Xv = X.to_numpy(float)
    rng = np.random.default_rng(42)
    sub = rng.choice(len(y), min(len(y), 20000), replace=False)   # cap for the AUC sweep
    rows = []
    for c in range(len(names)):
        yc = (y[sub] == c).astype(int)
        if yc.sum() == 0 or yc.sum() == len(yc):
            continue
        best_auc, best_feat = 0.5, None
        for j, f in enumerate(feats):
            col = Xv[sub, j]
            try:
                a = roc_auc_score(yc, col)
                a = max(a, 1 - a)        # a monotone feature in either direction
            except Exception:
                continue
            if a > best_auc:
                best_auc, best_feat = a, f
        try:
            mi = mutual_info_classif(Xv[sub], yc, random_state=42)
            mi_feat = feats[int(np.argmax(mi))]; mi_val = float(np.max(mi))
        except Exception:
            mi_feat, mi_val = None, float("nan")
        lo = hi = float("nan")
        if best_feat is not None:
            col = Xv[sub, feats.index(best_feat)]; bs = []
            for _ in range(1000):
                r = rng.integers(0, len(yc), len(yc))
                if 0 < yc[r].sum() < len(r):
                    a = roc_auc_score(yc[r], col[r]); bs.append(max(a, 1 - a))
            if bs:
                lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        rows.append({"class": names[c], "best_single_feature": best_feat,
                     "best_single_feature_auc": round(float(best_auc), 4),
                     "auc_ci95_low": round(lo, 4), "auc_ci95_high": round(hi, 4),
                     "top_mutual_info_feature": mi_feat, "top_mutual_info": round(mi_val, 4)})
        print(f"[audit] {names[c]:18s} best single-feature AUC {best_auc:.3f} [{lo:.3f}, {hi:.3f}] ({best_feat})")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "label_feature_audit.csv"), index=False)
        mx = max(r["best_single_feature_auc"] for r in rows)
        print(f"[audit] wrote label_feature_audit.csv; highest single-feature AUC across classes = {mx:.3f}")


def throughput_study(X_df, y, args, out_dir, C, names):
    """R2 (operational impact): batch-size scaling of the calibrated hybrid. Single-flow latency
    (ms/flow) and steady-state throughput (flows/sec) are different quantities: the neural
    branches amortise per-batch overhead, so capacity at volume is much higher than 1/latency
    suggests. Trains the two encoders once on the first seed split and times predict_proba at
    several batch sizes after a warm-up pass. Writes throughput_study.csv."""
    if args.skip_dl:
        return
    print("\n[throughput] batch-size scaling of the calibrated hybrid (first split)...")
    Xtr, ytr, Xva, yva, Xte, yte = _prep_firstsplit(X_df, y, args)
    zoo = build_dl(); F = Xtr.shape[1]
    set_seed(42)
    tt = train_dl(zoo["TabTransformer"](F, C), Xtr, ytr, Xva, yva, np.ones(C), args)
    set_seed(42)
    mx = train_dl(zoo["MLP-Mixer"](F, C), Xtr, ytr, Xva, yva, np.ones(C), args)
    global NAT_PRIOR
    NAT_PRIOR = priors(ytr, C)
    hyb = HybridPipeline(tt, mx, names.index(label_benign(names)), C).fit(
        Xva, yva, priors(ytr, C), args.min_benign_recall)
    reps = max(1, min(20, int(2e5 // max(1, len(Xte)))))     # ~200k scored flows per batch size
    rows = []
    for B in (1, 8, 64, 512, 4096, 16384):
        Xq = np.tile(Xte, (int(np.ceil(B / len(Xte))), 1))[:B]
        hyb.predict_proba(Xq)                                   # warm-up (excluded from timing)
        t0 = time.time()
        for _ in range(reps):
            hyb.predict_proba(Xq)
        dt = (time.time() - t0) / reps
        rows.append({"batch_size": B, "seconds_per_batch": dt,
                     "ms_per_flow": 1000 * dt / B, "flows_per_sec": B / dt})
        print(f"   batch {B:6d}: {1000 * dt / B:8.3f} ms/flow, {B / dt:12,.0f} flows/sec")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "throughput_study.csv"), index=False)
    best = max(rows, key=lambda r: r["flows_per_sec"])
    print(f"[throughput] peak: {best['flows_per_sec']:,.0f} flows/sec at batch {best['batch_size']} "
          f"(single-flow latency {rows[0]['ms_per_flow']:.2f} ms)")


def cross_defense(X_df, y, args, out_dir, C, names, keep_set):
    """Leave-one-defence-out obfuscation robustness: train on clean + two obfuscation defences,
    test on the held-out defence. This measures transfer across defences (true robustness),
    not in-distribution augmentation."""
    files = getattr(args, "defense_files", None) or {"torcell": "flows_morph_torcell.csv",
                                                     "obfs4": "flows_morph_obfs4.csv",
                                                     "wtfpad": "flows_morph_wtfpad.csv"}
    loaded = {}
    for d, path in files.items():
        if os.path.exists(path):
            m = pd.read_csv(path, low_memory=False)
            m["Label"] = m["Label"].astype(str).str.strip()
            m = m[~m["Label"].isin(args.exclude_labels or EXCLUDE_LABELS_DEFAULT)].reset_index(drop=True)
            if all(c in m.columns for c in X_df.columns) and len(m) == len(X_df):
                loaded[d] = m[X_df.columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            else:
                print(f"[cross-def] {path} misaligned with the clean flows; skipping it")
    if len(loaded) < 2:
        print(f"[cross-def] need >=2 per-defence morph files ({sorted(loaded)}); run prepare_augmentation.py; skipping")
        return
    idx = np.arange(len(y))
    i_tr, i_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=42)
    out = []
    defs = sorted(loaded)
    for held in defs:
        others = [d for d in defs if d != held]
        extra = pd.concat([loaded[d].iloc[i_tr] for d in others], ignore_index=True)
        extra_y = np.concatenate([y[i_tr] for _ in others])
        Xte_df = loaded[held].iloc[i_te]; yte = y[i_te]
        i_tr2, i_va = train_test_split(i_tr, test_size=0.1765, stratify=y[i_tr], random_state=42)
        print(f"[cross-def] hold out {held}; train clean+{'+'.join(others)}")
        rows = _fit_eval_block(X_df.iloc[i_tr2], y[i_tr2], X_df.iloc[i_va], y[i_va],
                               Xte_df, yte, args, C, names, keep_set,
                               extra_df=extra, extra_y=extra_y)
        for m, r in rows.items():
            out.append({"held_out_defence": held, "model": m, "macro_f1": r["macro_f1"], "accuracy": r["accuracy"]})
    if out:
        pd.DataFrame(out).to_csv(os.path.join(out_dir, "cross_defense_robustness.csv"), index=False)
        print("[cross-def] wrote cross_defense_robustness.csv")


# ----------------------------------------------------------------- round-5 revision studies
# Response-size features. RESPONSE_SIZE are the two reply-size features; SIZE_ALL is every
# byte- or packet-size-derived input, so "timing_and_counts_only" keeps only timing and packet counts.
RESPONSE_SIZE = ["bytes_rev", "pkt_size_max"]
SIZE_ALL = ["bytes_total", "bytes_fwd", "bytes_rev", "bps", "pkt_size_mean", "pkt_size_std", "pkt_size_min",
            "pkt_size_max", "fwd_byte_ratio", "rev_byte_ratio", "rev_over_fwd", "fwd_over_rev"]


def _study_args(args, **over):
    """Copy of args for the extra studies: no diagnostic hybrid variants, optional overrides."""
    import copy
    a = copy.copy(args); a.hybrid_variants = False
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _seed_split(y, sd):
    """The same stratified 70/15/15 split the headline run uses for seed sd."""
    idx = np.arange(len(y))
    i_tmp, i_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=sd)
    i_tr, i_va = train_test_split(i_tmp, test_size=0.15 / 0.85, stratify=y[i_tmp], random_state=sd)
    return i_tr, i_va, i_te


def _study_keep(args):
    return set(getattr(args, "study_models", None) or ["Hybrid_calibrated", "RandomForest", "XGBoost"])


def _study_seeds(args):
    return list(getattr(args, "study_seeds", None) or args.seeds)


def response_size_study(X_df, y, args, out_dir, C, names):
    """R5.2: does the model learn a server-specific response size instead of behaviour?
    (a) fingerprint: per class, how concentrated pkt_size_max and bytes_rev are (share of flows at the
        modal value, number of distinct values, one-vs-rest AUC of the single feature);
    (b) retrain with the response-size features removed, then with every size-derived feature removed
        (timing and packet counts only), on the five seed splits. Writes response_fingerprint.csv,
        response_size_study.csv and response_size_summary.csv."""
    print("\n[response-size] fingerprint + retraining without response-size features (R5.2)")
    fp = []
    for f in [c for c in RESPONSE_SIZE + ["bytes_total", "pkt_size_mean"] if c in X_df.columns]:
        col = pd.to_numeric(X_df[f], errors="coerce")
        for c in range(C):
            v = col[y == c].dropna()
            if not len(v):
                continue
            vc = v.round(0).value_counts()
            try:
                auc = roc_auc_score((y == c).astype(int), col.fillna(col.median()))
                auc = max(auc, 1 - auc)
            except Exception:
                auc = np.nan
            fp.append({"feature": f, "class": names[c], "n_flows": int(len(v)), "n_distinct": int(vc.size),
                       "modal_value": float(vc.index[0]), "share_at_mode": float(vc.iloc[0] / len(v)),
                       "share_top5_values": float(vc.iloc[:5].sum() / len(v)),
                       "median": float(v.median()), "iqr": float(v.quantile(0.75) - v.quantile(0.25)),
                       "one_vs_rest_auc": float(auc)})
    if fp:
        pd.DataFrame(fp).to_csv(os.path.join(out_dir, "response_fingerprint.csv"), index=False)
    sets = {"all_features": [],
            "no_bytes_rev_pkt_size_max": RESPONSE_SIZE,
            "timing_and_counts_only": SIZE_ALL}
    a = _study_args(args); keep = _study_keep(args); rows = []
    for sname, drop in sets.items():
        cols = [c for c in X_df.columns if c not in drop]
        for sd in _study_seeds(args):
            i_tr, i_va, i_te = _seed_split(y, sd); info = {}
            r = _fit_eval_block(X_df.iloc[i_tr][cols], y[i_tr], X_df.iloc[i_va][cols], y[i_va],
                                X_df.iloc[i_te][cols], y[i_te], a, C, names, keep, seed=sd, info=info)
            for m, v in r.items():
                rows.append({"feature_set": sname, "seed": sd, "model": m, "n_inputs": len(cols),
                             "n_selected": len(info.get("features", [])), **v})
            print(f"   {sname:28s} seed {sd}: " + ", ".join(f"{m} {v['macro_f1']:.4f}" for m, v in r.items()))
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "response_size_study.csv"), index=False)
    d = pd.DataFrame(rows)
    met = ["macro_f1", "accuracy"] + [c for c in d.columns if c.startswith("F1_")]
    sm = d.groupby(["feature_set", "model"])[met].agg(["mean", "std"])
    sm.columns = [f"{x}_{s}" for x, s in sm.columns]
    sm.to_csv(os.path.join(out_dir, "response_size_summary.csv"))
    print(sm[["macro_f1_mean", "macro_f1_std"]].round(4).to_string())


def smote_study(X_df, y, args, out_dir, C, names):
    """R2.2: impact of the synthetic share. Full SMOTE (headline) vs capped SMOTE (minority raised to at
    most smote_cap_multiplier x its real count) vs no SMOTE (inverse-prior class weights), five seed
    splits, per-class F1 and recall, plus the synthetic share of each class in the training subset.
    Writes smote_study.csv and smote_study_summary.csv."""
    print("\n[smote] synthetic-share study: full SMOTE vs capped SMOTE vs class weights only (R2.2)")
    a = _study_args(args); keep = _study_keep(args); rows = []
    for regime in ("smote", "smote_cap", "none"):
        for sd in _study_seeds(args):
            i_tr, i_va, i_te = _seed_split(y, sd); info = {}
            r = _fit_eval_block(X_df.iloc[i_tr], y[i_tr], X_df.iloc[i_va], y[i_va], X_df.iloc[i_te], y[i_te],
                                a, C, names, keep, seed=sd, balance=regime, info=info)
            share = {f"synthetic_share_{names[c]}": info["synthetic_share"][c] for c in range(C)}
            cnt = {f"train_n_{names[c]}": info["final_train"][c] for c in range(C)}
            for m, v in r.items():
                rows.append({"regime": regime, "seed": sd, "model": m, **share, **cnt, **v})
            print(f"   {regime:10s} seed {sd}: " + ", ".join(f"{m} {v['macro_f1']:.4f}" for m, v in r.items()))
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "smote_study.csv"), index=False)
    d = pd.DataFrame(rows)
    met = ["macro_f1"] + [c for c in d.columns if c.startswith(("F1_", "R_", "synthetic_share_"))]
    sm = d.groupby(["regime", "model"])[met].agg(["mean", "std"])
    sm.columns = [f"{x}_{s}" for x, s in sm.columns]
    sm.to_csv(os.path.join(out_dir, "smote_study_summary.csv"))
    show = ["macro_f1_mean"] + [c for c in sm.columns if c.startswith("F1_Exfil") and c.endswith("mean")]
    print(sm[show].round(4).to_string())


def k_sensitivity(X_df, y, args, out_dir, C, names):
    """R2.3: sensitivity of the result to the number of features kept by SelectKBest (k), five seed
    splits. Also logs which features each k keeps and how often. Writes k_sensitivity.csv,
    k_sensitivity_summary.csv and k_feature_frequency.csv."""
    grid = [int(k) for k in (getattr(args, "k_grid", None) or [5, 10, 15, 20, 21])]
    print(f"\n[k-sensitivity] SelectKBest k in {grid} (R2.3); {X_df.shape[1]} candidate features")
    keep = _study_keep(args); rows = []; freq = []
    for k in grid:
        a = _study_args(args, k=k)
        for sd in _study_seeds(args):
            i_tr, i_va, i_te = _seed_split(y, sd); info = {}
            r = _fit_eval_block(X_df.iloc[i_tr], y[i_tr], X_df.iloc[i_va], y[i_va], X_df.iloc[i_te], y[i_te],
                                a, C, names, keep, seed=sd, info=info)
            for f in info.get("features", []):
                freq.append({"k": k, "seed": sd, "feature": f})
            for m, v in r.items():
                rows.append({"k": k, "k_effective": len(info.get("features", [])), "seed": sd, "model": m,
                             "dropped": ";".join(sorted(set(X_df.columns) - set(info.get("features", [])))), **v})
            print(f"   k={k:2d} seed {sd}: " + ", ".join(f"{m} {v['macro_f1']:.4f}" for m, v in r.items()))
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "k_sensitivity.csv"), index=False)
    d = pd.DataFrame(rows)
    sm = d.groupby(["k", "model"])[["macro_f1", "accuracy"]].agg(["mean", "std"])
    sm.columns = [f"{x}_{s}" for x, s in sm.columns]
    sm.to_csv(os.path.join(out_dir, "k_sensitivity_summary.csv"))
    if freq:
        fq = pd.DataFrame(freq).groupby(["k", "feature"]).size().unstack(0).fillna(0).astype(int)
        fq.to_csv(os.path.join(out_dir, "k_feature_frequency.csv"))
    print(sm.round(4).to_string())


def protocol_shift_features(X_df, y, source, args, out_dir, C, names):
    """R2.6: why cross-protocol transfer collapses. (a) class counts per protocol; (b) per-feature
    Tor vs I2P shift on the signed-log scale: overall two-sample KS statistic (label-free) and the
    mean class-conditional KS (the same class measured on both networks), plus medians; (c) retrain
    in both directions after removing the n most shifted features (ranked by the label-free KS, so no
    target labels are used to choose them). Writes protocol_class_counts.csv,
    protocol_feature_shift.csv and protocol_shift_retrain.csv."""
    if source is None:
        print("[protocol-shift] no network_source column; skipping"); return
    s = source.astype(str).str.lower().values
    tor = np.where(np.isin(s, ["1", "1.0", "tor"]))[0]; i2p = np.where(np.isin(s, ["2", "2.0", "i2p"]))[0]
    if len(tor) < 50 or len(i2p) < 50:
        print("[protocol-shift] need both protocols; skipping"); return
    print(f"\n[protocol-shift] per-feature Tor ({len(tor):,}) vs I2P ({len(i2p):,}) shift (R2.6)")
    cc = pd.DataFrame({"Tor": np.bincount(y[tor], minlength=C), "I2P": np.bincount(y[i2p], minlength=C)},
                      index=names)
    cc["Tor_share_pct"] = 100 * cc.Tor / cc.Tor.sum(); cc["I2P_share_pct"] = 100 * cc.I2P / cc.I2P.sum()
    cc.to_csv(os.path.join(out_dir, "protocol_class_counts.csv"))
    X = X_df.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()); A = np.sign(X.values) * np.log1p(np.abs(X.values))
    rows = []
    for j, f in enumerate(X.columns):
        a_, b_ = A[tor, j], A[i2p, j]
        ks = stats.ks_2samp(a_, b_)
        pooled = np.std(A[:, j]) or 1.0
        wd = stats.wasserstein_distance(a_, b_) / pooled
        cks = []; wts = []
        for c in range(C):
            ta, ib = A[tor[y[tor] == c], j], A[i2p[y[i2p] == c], j]
            if len(ta) >= 5 and len(ib) >= 5:
                cks.append(stats.ks_2samp(ta, ib).statistic); wts.append(len(ib))
        rows.append({"feature": f, "ks_overall": float(ks.statistic), "ks_p": float(ks.pvalue),
                     "wasserstein_std_units": float(wd),
                     "ks_class_conditional_mean": float(np.average(cks, weights=wts)) if cks else np.nan,
                     "median_Tor": float(np.median(X.values[tor, j])), "median_I2P": float(np.median(X.values[i2p, j]))})
    sh = pd.DataFrame(rows).sort_values("ks_overall", ascending=False)
    sh.to_csv(os.path.join(out_dir, "protocol_feature_shift.csv"), index=False)
    print(sh.head(8).round(4).to_string(index=False))
    ranked = sh.feature.tolist(); a = _study_args(args); keep = _study_keep(args); out = []
    for n_drop in [int(v) for v in (getattr(args, "shift_drop_n", None) or [0, 3, 5])]:
        cols = [c for c in X_df.columns if c not in ranked[:n_drop]]
        for tag, tr, te in [("Tor->I2P", tor, i2p), ("I2P->Tor", i2p, tor)]:
            if min(np.bincount(y[tr], minlength=C)) < 2:
                print(f"   {tag}: a class has <2 training flows; skipped"); continue
            i_tr, i_va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42)
            r = _fit_eval_block(X_df.iloc[i_tr][cols], y[i_tr], X_df.iloc[i_va][cols], y[i_va],
                                X_df.iloc[te][cols], y[te], a, C, names, keep)
            maj = f1_score(y[te], np.full(len(te), np.bincount(y[tr]).argmax()), average="macro")
            for m, v in r.items():
                out.append({"direction": tag, "n_dropped": n_drop, "dropped": ";".join(ranked[:n_drop]),
                            "model": m, "majority_class_macro_f1": maj, **v})
            print(f"   drop {n_drop} {tag}: " + ", ".join(f"{m} {v['macro_f1']:.4f}" for m, v in r.items()))
            pd.DataFrame(out).to_csv(os.path.join(out_dir, "protocol_shift_retrain.csv"), index=False)


def write_round5_outputs(out_dir, extra, df, calib_rows, names):
    """Summaries for the round-5 practical items that come from the headline run."""
    # R2.7 early stopping
    if extra.get("es"):
        es = pd.DataFrame(extra["es"]); es.to_csv(os.path.join(out_dir, "early_stopping.csv"), index=False)
        sm = es.groupby("model").agg(best_epoch_median=("best_epoch", "median"), best_epoch_min=("best_epoch", "min"),
                                     best_epoch_max=("best_epoch", "max"), epochs_run_median=("epochs_run", "median"),
                                     epochs_run_max=("epochs_run", "max"), stopped_early_share=("stopped_early", "mean"),
                                     n=("best_epoch", "size"))
        sm.to_csv(os.path.join(out_dir, "early_stopping_summary.csv"))
        print("\n===== EARLY STOPPING (epoch restored / epochs run, over splits) =====")
        print(sm.to_string())
    # R2.8 surrogate fidelity
    if extra.get("sur"):
        su = pd.DataFrame(extra["sur"]); su.to_csv(os.path.join(out_dir, "surrogate_fidelity.csv"), index=False)
        cols = [c for c in su.columns if c not in ("split", "cv", "depth")]
        sm = su.groupby("depth")[cols].agg(["mean", "std"]); sm.columns = [f"{a}_{b}" for a, b in sm.columns]
        sm.to_csv(os.path.join(out_dir, "surrogate_fidelity_summary.csv"))
        print("\n===== SURROGATE FIDELITY (agreement with the hybrid on test) =====")
        print(sm[["fidelity_test_mean", "fidelity_test_std", "surrogate_macro_f1_mean", "n_leaves_mean"]].round(4).to_string())
    # R5.5 feature ablation over all splits
    if extra.get("fa"):
        pd.DataFrame(extra["fa"]).to_csv(os.path.join(out_dir, "feature_ablation.csv"), index=False)
    # R5.7 bootstrap 95% CIs for ECE (over the per-split values, as for Table 5)
    rng = np.random.default_rng(42); ci = []
    srcs = []
    if calib_rows:
        srcs.append(pd.DataFrame(calib_rows)[["model", "split", "ece_raw", "ece_temperature", "ece_isotonic"]])
    for m, g in (pd.concat(srcs).groupby("model") if srcs else []):
        row = {"model": m, "n_splits": int(len(g))}
        for met in ("ece_raw", "ece_temperature", "ece_isotonic"):
            v = g[met].dropna().values
            if len(v):
                bs = [rng.choice(v, len(v), replace=True).mean() for _ in range(2000)]
                row[f"{met}_mean"] = float(v.mean()); row[f"{met}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
                row[f"{met}_ci_low"] = float(np.percentile(bs, 2.5)); row[f"{met}_ci_high"] = float(np.percentile(bs, 97.5))
        ci.append(row)
    if ci:
        pd.DataFrame(ci).sort_values("ece_raw_mean").to_csv(os.path.join(out_dir, "calibration_ci.csv"), index=False)
        print("[stats] wrote calibration_ci.csv (bootstrap 95% CIs for ECE)")
    # R3.3 seeds and K-fold reported separately as well as pooled
    if df is not None and "cv" in df.columns and df["cv"].nunique() > 1:
        met = ["accuracy", "macro_f1", "ece"]
        sp = df.groupby(["cv", "model"])[met].agg(["mean", "std", "count"]); sp.columns = [f"{a}_{b}" for a, b in sp.columns]
        sp.to_csv(os.path.join(out_dir, "summary_by_protocol.csv"))
        ref = "Hybrid_calibrated"
        rows = []
        for cv, g in df.groupby("cv"):
            if ref not in g.model.values:
                continue
            a = g[g.model == ref].set_index("split")["macro_f1"]
            for m in g.model.unique():
                if m == ref:
                    continue
                b = g[g.model == m].set_index("split")["macro_f1"].reindex(a.index)
                dd = (a - b).dropna()
                tp = stats.ttest_rel(a.loc[dd.index], b.loc[dd.index]).pvalue if len(dd) > 1 and np.any(dd != 0) else 1.0
                rows.append({"protocol": cv, "vs": m, "n": len(dd), "mean_diff": dd.mean(), "t_p": tp})
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "paired_tests_by_protocol.csv"), index=False)
        print("[stats] wrote summary_by_protocol.csv and paired_tests_by_protocol.csv (seeds vs K-fold)")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="labeled_darknet_dataset.csv")
    ap.add_argument("--out", default="results_clean")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242, 342, 442])
    ap.add_argument("--k", type=int, default=20, help="features kept by mutual information")
    ap.add_argument("--cap_per_class", type=int, default=50000, help="SMOTE target per class (train only)")
    ap.add_argument("--subset_per_class", type=int, default=10000, help="rows per class used to train every model; 0 = all")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--min_benign_recall", type=float, default=0.6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip_dl", action="store_true", help="classical models only (fast)")
    ap.add_argument("--drop_label_features", action="store_true", help="remove features used to assign labels")
    ap.add_argument("--models", nargs="*", default=None,
                    help="restrict to these model names (e.g. Hybrid_calibrated MLP-Mixer TabTransformer RandomForest XGBoost DecisionTree_depth6)")
    ap.add_argument("--cv", choices=["seeds", "kfold", "both", "tor_i2p"], default="both", help="validation protocol")
    ap.add_argument("--morphed_file", default="flows_morphed.csv", help="obfuscation-morphed flows for robustness")
    ap.add_argument("--robustness", action="store_true", help="evaluate every model on clean vs morphed test")
    ap.add_argument("--augment_train", action="store_true", help="train on clean+morphed (obfuscation-aware)")
    ap.add_argument("--robustness_augmented", action="store_true", help="add an obfuscation-aware training pass for robustness")
    ap.add_argument("--imbalance_ablation", action="store_true", help="SMOTE/class-weight ablation, first split")
    ap.add_argument("--threshold_sweep", action="store_true", help="benign-threshold FPR/recall curve")
    ap.add_argument("--cic_file", default="cic_tor_detection.csv", help="CIC Tor-vs-NonTor sanity-check data")
    ap.add_argument("--cic_sanity", action="store_true", help="run the CIC Tor-detection sanity check")
    ap.add_argument("--calibration", action="store_true", help="post-hoc temperature + isotonic calibration, ECE before/after")
    ap.add_argument("--distribution_shift", action="store_true", help="extra Tor<->I2P cross-protocol table")
    ap.add_argument("--cross_defense", action="store_true", help="leave-one-defence-out obfuscation robustness")
    ap.add_argument("--generalisation_split", action="store_true",
                    help="temporal (ordered) and session (pcap_file group) hold-out splits")
    ap.add_argument("--label_audit", action="store_true",
                    help="label-independence audit: best single-feature AUC and MI per class")
    ap.add_argument("--throughput", action="store_true",
                    help="batch-size scaling of hybrid inference (flows/sec)")
    ap.add_argument("--session_col", default="pcap_file", help="column holding the capture-session key for the session split")
    ap.add_argument("--time_col", default="", help="timestamp column for the temporal split (auto-detected if blank)")
    ap.add_argument("--session_cols", nargs="*", default=None,
                    help="group keys for session-disjoint splits (default: [--session_col])")
    ap.add_argument("--only", nargs="*", default=[],
                    choices=["generalisation", "label_audit", "response_size", "smote", "k_sensitivity",
                             "protocol_shift"],
                    help="run only these experiments and skip the 10-split headline run")
    ap.add_argument("--prior_target", choices=["train", "val"], default="train",
                    help="target class prior of the hybrid's log-prior shift: natural training mix (default) "
                         "or the validation mix (the original submission's choice)")
    ap.add_argument("--hybrid_variants", action="store_true",
                    help="in hold-out experiments also report the hybrid without calibration and with a "
                         "training-prior shift (diagnostic)")
    ap.add_argument("--kfold", type=int, default=5, help="folds for stratified K-fold")
    ap.add_argument("--dpi", type=int, default=400, help="figure resolution (pixels per inch)")
    ap.add_argument("--fontscale", type=float, default=1.0, help="global font multiplier for figures")
    ap.add_argument("--page_width_in", type=float, default=5.1, help="max figure width in inches (Springer A4 portrait text ~5.1)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="compute device for the deep models and XGBoost (auto uses the GPU if present)")
    ap.add_argument("--rope", type=float, default=0.01, help="Bayesian region of practical equivalence (macro-F1)")
    ap.add_argument("--reference_class", default=None,
                    help="class protected by the benign-aware threshold (default: Benign, else the largest class)")
    ap.add_argument("--exclude_labels", nargs="*", default=EXCLUDE_LABELS_DEFAULT, help="labels removed before training")
    ap.add_argument("--drop_http", action="store_true", help="force removal of HTTP/TLS columns from the inputs")
    ap.add_argument("--strict_independent", action="store_true",
                    help="drop EVERY feature used by label_flows.py (rules and clustering)")
    ap.add_argument("--keep_shortcuts", action="store_true", help="keep ports / network_source / proto as inputs")
    ap.add_argument("--behavioural_names", action="store_true", help="report classes by behavioural names")
    ap.add_argument("--shap", action="store_true", help="SHAP on the full hybrid pipeline, first seed only")
    ap.add_argument("--lime", action="store_true", help="LIME on the full hybrid pipeline, first seed only")
    ap.add_argument("--feature_ablation", action="store_true", help="retrain the hybrid with top-MI features removed")
    ap.add_argument("--full_xai", action="store_true", help="shortcut for --shap --lime --feature_ablation")
    ap.add_argument("--shap_n", type=int, default=500, help="test flows explained by SHAP")
    ap.add_argument("--visuals", default="visuals", help="folder for all figures")
    ap.add_argument("--visuals_only", action="store_true", help="redraw figures from an existing results folder")
    # ---- round 5 (Discover AI major revision)
    ap.add_argument("--feature_ablation_all_splits", action="store_true", help="R5.5: feature ablation on every split")
    ap.add_argument("--response_size_study", action="store_true", help="R5.2: retrain without response-size features")
    ap.add_argument("--smote_study", action="store_true", help="R2.2: full vs capped vs no SMOTE")
    ap.add_argument("--smote_cap_multiplier", type=int, default=5)
    ap.add_argument("--k_sensitivity", action="store_true", help="R2.3: SelectKBest k sweep")
    ap.add_argument("--k_grid", type=int, nargs="+", default=[5, 10, 15, 20, 21])
    ap.add_argument("--protocol_shift_features", action="store_true", help="R2.6: per-feature Tor vs I2P shift")
    ap.add_argument("--shift_drop_n", type=int, nargs="+", default=[0, 3, 5])
    ap.add_argument("--study_models", nargs="*", default=["Hybrid_calibrated", "RandomForest", "XGBoost"])
    ap.add_argument("--study_seeds", type=int, nargs="+", default=[42, 142, 242, 342, 442])
    args = ap.parse_args()
    if len(sys.argv) == 1:                 # launched from PyCharm with no arguments -> use CONFIG
        for k, v in CONFIG.items():
            setattr(args, k, v)
        print("[config] no command-line arguments given; using in-file CONFIG.")
    if args.full_xai:
        args.shap = args.lime = args.feature_ablation = True

    tag = ("_strict" if args.strict_independent else "_nolabelfeats" if args.drop_label_features else "") + ("_shortcuts" if args.keep_shortcuts else "")
    out_dir = args.out + tag; os.makedirs(out_dir, exist_ok=True)
    vis_dir = args.visuals + tag
    if args.visuals_only:
        make_visuals(out_dir, vis_dir); return

    global REF_NAME, SAVE_DPI, FONT_SCALE, MODELS_KEEP
    global PAGE_W, DL_DEVICE, PRIOR_TARGET
    PRIOR_TARGET = getattr(args, "prior_target", "train")
    print(f"[hybrid] log-prior shift target: {PRIOR_TARGET} class mix")
    SAVE_DPI = args.dpi; FONT_SCALE = args.fontscale; PAGE_W = args.page_width_in
    DL_DEVICE = resolve_device(getattr(args, "device", "auto"))
    if DL_DEVICE == "cuda":
        import torch
        print(f"[device] using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[device] using CPU")
    MODELS_KEEP = set(args.models) if args.models else None
    keep_set = MODELS_KEEP
    X_df, y_str, source, dropped, groups, order = load(
        args.data, args.drop_label_features, args.keep_shortcuts,
        args.strict_independent, args.exclude_labels, args.drop_http,
        getattr(args, "session_col", "pcap_file"), getattr(args, "time_col", ""),
        getattr(args, "session_cols", None))
    print("Candidate input features:", list(X_df.columns))
    classes = sorted(str(c) for c in pd.unique(y_str))
    le = LabelEncoder().fit(classes); y = le.transform(y_str)   # alphabetical indices
    names = [BEHAVIOURAL.get(c, c) if args.behavioural_names else c for c in le.classes_]
    if args.reference_class:
        ref = args.reference_class
    elif "Benign" in classes:
        ref = "Benign"
    elif "Listing browse" in classes:            # content labels: ordinary storefront use is the 'benign' profile
        ref = "Listing browse"
    else:
        ref = pd.Series(y_str).value_counts().index[0]      # largest class
    REF_NAME = names[list(le.classes_).index(ref)] if ref in le.classes_ else ref
    print(f"Classes: {list(le.classes_)} | reference class for the threshold: {REF_NAME}")
    C = len(names)

    # ---- dataset report (the numbers Chapter 3/5 currently lack)
    dist = pd.Series(y_str).value_counts().reindex(classes).fillna(0).astype(int)
    report = {"n_flows": int(len(y)), "class_counts": dist.to_dict(),
              "class_share_pct": (100 * dist / dist.sum()).round(2).to_dict(),
              "dropped_columns": dropped, "candidate_features": list(X_df.columns), "config": vars(args)}
    if source is not None:
        report["class_by_network_source"] = pd.crosstab(source, y_str).to_dict()
    print(json.dumps({k: report[k] for k in ["n_flows", "class_counts", "class_share_pct"]}, indent=2))

    if keep_set:
        print("Models kept:", sorted(keep_set))

    # ---- run-only mode: the revision experiments without repeating the 10-split headline run
    only = list(getattr(args, "only", []) or [])
    if only:
        print(f"[only] running {only}; headline results in {out_dir}/ are left untouched")
        if "generalisation" in only:
            holdout_generalisation(X_df, y, args, out_dir, C, names, keep_set, groups, order)
        if "label_audit" in only:
            label_independence_audit(X_df, y, names, out_dir, args)
        if "response_size" in only:
            response_size_study(X_df, y, args, out_dir, C, names)
        if "smote" in only:
            smote_study(X_df, y, args, out_dir, C, names)
        if "k_sensitivity" in only:
            k_sensitivity(X_df, y, args, out_dir, C, names)
        if "protocol_shift" in only:
            protocol_shift_features(X_df, y, source, args, out_dir, C, names)
        print(f"[only] done. New files are in ./{out_dir}/ ; then run once with --visuals_only to redraw figures.")
        return

    # obfuscation-morphed copy of the flows (for robustness), aligned to the loaded rows
    X_morph = None
    if getattr(args, "robustness", False) or getattr(args, "augment_train", False):
        mf = getattr(args, "morphed_file", "flows_morphed.csv")
        if os.path.exists(mf):
            mdf = pd.read_csv(mf, low_memory=False)
            mdf["Label"] = mdf["Label"].astype(str).str.strip()
            mdf = mdf[~mdf["Label"].isin(args.exclude_labels or EXCLUDE_LABELS_DEFAULT)].reset_index(drop=True)
            missing = [c for c in X_df.columns if c not in mdf.columns]
            if missing or len(mdf) != len(X_df):
                print(f"[robustness] morphed file misaligned (missing={missing[:3]}, len {len(mdf)} vs {len(X_df)}); skipping")
            else:
                X_morph = mdf[X_df.columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                print(f"[robustness] morphed flows loaded from {mf} ({len(X_morph):,} rows)")
        else:
            print(f"[robustness] {mf} not found; run prepare_augmentation.py first. Skipping robustness.")

    splits = make_splits(y, args, source); first_id = splits[0]["split_id"]
    print(f"Validation: {args.cv} -> {len(splits)} splits ({[sp['split_id'] for sp in splits]})")
    all_rows, ablation_rows, robust_rows, calib_rows = [], [], [], []
    extra = {"es": [], "sur": [], "fa": []}      # round 5: early stopping, surrogate fidelity, feature ablation
    do_calib = getattr(args, "calibration", False)
    for sp in splits:
        print(f"\n=== split {sp['split_id']} ({sp['kind']}) ===")
        rows, feats, sizes, train_counts = run_split(sp, X_df, y, source, args, out_dir, C, names,
                                                     ablation_rows, keep_set, first_id,
                                                     X_morph=X_morph, robust_rows=robust_rows,
                                                     calib_rows=(calib_rows if do_calib else None),
                                                     extra=extra)
        all_rows += rows
        report.setdefault("selected_features", {})[sp["split_id"]] = feats
        report.setdefault("split_sizes_train_val_test", {})[sp["split_id"]] = sizes
        report.setdefault("train_counts_after_smote_subset", {})[sp["split_id"]] = train_counts.tolist()
        pd.DataFrame(all_rows).to_csv(os.path.join(out_dir, "per_seed_metrics.csv"), index=False)

    # obfuscation-aware training pass (same run): retrain on clean+morphed, log morphed robustness
    if getattr(args, "robustness_augmented", False) and X_morph is not None and not getattr(args, "augment_train", False):
        aug_splits = [sp for sp in splits if sp["kind"] == "seed"] or splits
        print(f"\n[robustness] obfuscation-aware (augmented) training pass on {len(aug_splits)} split(s)...")
        for sp in aug_splits:
            print(f"=== augmented split {sp['split_id']} (train on clean+morphed) ===")
            run_split(sp, X_df, y, source, args, out_dir, C, names, [], keep_set, first_id,
                      X_morph=X_morph, robust_rows=robust_rows, robust_only=True, force_augment=True)

    df = pd.DataFrame(all_rows)
    rename = {f"{s}_{i}": f"{s}_{names[i]}" for i in range(C) for s in ("P", "R", "F1")}
    df = df.rename(columns=rename)
    df.to_csv(os.path.join(out_dir, "per_seed_metrics.csv"), index=False)
    metric_cols = [c for c in df.columns if c not in ("model", "seed", "split", "cv")]
    summary = df.groupby("model")[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.sort_values("macro_f1_mean", ascending=False)
    summary.to_csv(os.path.join(out_dir, "summary_mean_std.csv"))

    for ref in ["Hybrid_uncalibrated", "Hybrid_calibrated"]:
        if ref in df.model.values:
            paired_tests(df, ref, out_dir)
    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(os.path.join(out_dir, "component_ablation.csv"), index=False)
    if robust_rows:
        rdf = pd.DataFrame(robust_rows)
        rdf.to_csv(os.path.join(out_dir, "robustness_clean_vs_morphed.csv"), index=False)
        agg = rdf.groupby(["model", "train_regime"])[["macro_f1_clean", "macro_f1_morphed", "drop"]].mean()
        print("\n===== OBFUSCATION ROBUSTNESS (macro-F1, clean vs morphed test) =====")
        for (m, reg), r in agg.iterrows():
            print(f"{m:22s} [{reg:9s}] clean {100*r.macro_f1_clean:6.2f}  morphed {100*r.macro_f1_morphed:6.2f}  "
                  f"drop {100*r['drop']:5.2f}")
    # ---- post-hoc calibration summary (ECE before/after temperature + isotonic)
    if calib_rows:
        cdf = pd.DataFrame(calib_rows)
        cs = cdf.groupby("model")[["ece_raw", "ece_temperature", "ece_isotonic", "temperature"]].agg(["mean", "std"])
        cs.columns = [f"{a}_{b}" for a, b in cs.columns]
        cs = cs.reindex(summary.index)
        cs.to_csv(os.path.join(out_dir, "calibration_summary.csv"))
        print("\n===== CALIBRATION (ECE: raw -> temperature -> isotonic; lower is better) =====")
        for m, r in cs.iterrows():
            if pd.notna(r.get("ece_raw_mean")):
                print(f"{m:28s} raw {r['ece_raw_mean']:.4f}  temp {r['ece_temperature_mean']:.4f}  "
                      f"iso {r['ece_isotonic_mean']:.4f}  (T={r['temperature_mean']:.2f})")

    # ---- bootstrap 95% CIs on the headline metrics, from the per-split values
    try:
        boot = []
        rng = np.random.default_rng(42)
        for m, g in df.groupby("model"):
            row = {"model": m}
            for met in ("accuracy", "macro_f1"):
                v = g[met].dropna().values
                if len(v):
                    bs = [rng.choice(v, len(v), replace=True).mean() for _ in range(2000)]
                    row[f"{met}_mean"] = float(np.mean(v))
                    row[f"{met}_ci_low"] = float(np.percentile(bs, 2.5))
                    row[f"{met}_ci_high"] = float(np.percentile(bs, 97.5))
            boot.append(row)
        pd.DataFrame(boot).set_index("model").reindex(summary.index).to_csv(os.path.join(out_dir, "ci_summary.csv"))
    except Exception as ex:
        print("[stats] bootstrap CIs skipped:", ex)

    try:
        write_round5_outputs(out_dir, extra, df, calib_rows if do_calib else None, names)
    except Exception as ex:
        print("[round5] summaries skipped:", ex)
    ref_model = "Hybrid_calibrated" if "Hybrid_calibrated" in df.model.values else summary.index[0]
    try:
        significance_suite(df, out_dir, ref_model, test_ratio=0.15, rope=args.rope)
    except Exception as ex:
        print("[stats] significance suite skipped:", ex)
    # ---- extra experiments
    if getattr(args, "imbalance_ablation", False) and not args.skip_dl:
        try:
            imbalance_ablation(X_df, y, args, out_dir, C, names)
        except Exception as ex:
            print("[ablation] imbalance ablation skipped:", ex)
    if getattr(args, "cic_sanity", False):
        try:
            cic_sanity(args, out_dir, keep_set=keep_set, train_X=X_df)
        except Exception as ex:
            print("[cic] sanity check skipped:", ex)
    if getattr(args, "generalisation_split", False):
        try:
            holdout_generalisation(X_df, y, args, out_dir, C, names, keep_set, groups, order)
        except Exception as ex:
            print("[generalisation] session/temporal split skipped:", ex)
    if getattr(args, "label_audit", False):
        try:
            label_independence_audit(X_df, y, names, out_dir, args)
        except Exception as ex:
            print("[audit] label-independence audit skipped:", ex)
    if getattr(args, "throughput", False):
        try:
            throughput_study(X_df, y, args, out_dir, C, names)
        except Exception as ex:
            print("[throughput] study skipped:", ex)
    if getattr(args, "distribution_shift", False) and args.cv != "tor_i2p":
        try:
            distribution_shift(X_df, y, source, args, out_dir, C, names, keep_set)
        except Exception as ex:
            print("[shift] distribution-shift experiment skipped:", ex)
    if getattr(args, "cross_defense", False):
        try:
            cross_defense(X_df, y, args, out_dir, C, names, keep_set)
        except Exception as ex:
            print("[cross-def] cross-defence experiment skipped:", ex)
    # ---- round 5 studies (retrain from scratch; each writes its own CSVs)
    for flag, fn in [("response_size_study", lambda: response_size_study(X_df, y, args, out_dir, C, names)),
                     ("smote_study", lambda: smote_study(X_df, y, args, out_dir, C, names)),
                     ("k_sensitivity", lambda: k_sensitivity(X_df, y, args, out_dir, C, names)),
                     ("protocol_shift_features", lambda: protocol_shift_features(X_df, y, source, args, out_dir, C, names))]:
        if getattr(args, flag, False):
            try:
                fn()
            except Exception as ex:
                print(f"[{flag}] skipped:", ex)

    report["class_names_by_index"] = names
    report["selectkbest_k"] = int(args.k)
    report["feature_list"] = list(X_df.columns)
    with open(os.path.join(out_dir, "dataset_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    if "train_s" in df.columns:
        tim = df.groupby("model")[["train_s", "infer_ms_per_flow"]].agg(["mean", "std", "min", "max", "count"])
        tim.columns = [f"{a}_{b}" for a, b in tim.columns]
        tim["n_runs"] = tim["train_s_count"]        # R5.6: number of timed runs behind each mean
        tim = tim.reindex(summary.index)
        tim.to_csv(os.path.join(out_dir, "timing_summary.csv"))
        dev_note = "GPU" if DL_DEVICE == "cuda" else "CPU"
        print(f"\n===== TIMING on {dev_note} (mean across splits; models trained from scratch every split) =====")
        for m, r in tim.iterrows():
            print(f"{m:28s} train {r.train_s_mean:8.1f} ± {r.train_s_std:6.1f} s   inference "
                  f"{r.infer_ms_per_flow_mean:7.3f} ± {r.infer_ms_per_flow_std:6.3f} ms/flow  (n={int(r.n_runs)})")
        if DL_DEVICE == "cuda":
            print("Note: deep models and XGBoost ran on GPU; RandomForest and DecisionTree are CPU-only (sklearn).")

    print("\n===== SUMMARY (mean ± SD across seeds, natural-distribution test set) =====")
    for m, r in summary.iterrows():
        print(f"{m:28s} acc {100*r.accuracy_mean:6.2f} ± {100*r.accuracy_std:4.2f}   "
              f"macro-F1 {100*r.macro_f1_mean:6.2f} ± {100*r.macro_f1_std:4.2f}")
    make_visuals(out_dir, vis_dir)
    print(f"\nAll outputs in ./{out_dir}/  |  figures in ./{vis_dir}/")
    if len(args.seeds) == 5:
        print("Note: with 5 paired seeds the smallest possible two-sided Wilcoxon p is 0.0625; "
              "report the paired t-test alongside it.")


if __name__ == "__main__":
    main()
