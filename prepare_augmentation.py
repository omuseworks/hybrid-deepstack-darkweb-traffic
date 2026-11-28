#!/usr/bin/env python3
"""
prepare_augmentation.py  -  build the augmentation and robustness datasets for the revision.

Produces three things, all honest and clearly separated:

  1) cic_tor_detection.csv   CIC-Darknet2020 mapped to the 21 flow features + a binary
                             Tor / Non-Tor label. Self-contained sanity check against the
                             literature on CIC's own Tor/Non-Tor task.

  2) flows_morphed.csv       Obfuscation-morphed copies of the real flows (all classes),
                             using feature-space transforms grounded in Tor fixed-cell padding,
                             obfs4 random padding/injection, and WTF-PAD dummy insertion. The
                             class label is PRESERVED (obfuscation changes the wire shape, not
                             the behaviour). Use ONLY for train-clean / test-morphed robustness.
                             This is a documented feature-space simulation.

  3) cic_tor_benign.csv      CIC Tor-only flows mapped to the schema, labelled Browse, for
                             OPTIONAL benign enrichment. The script prints a distribution
                             comparison against the real Browse flows to judge unit compatibility
                             BEFORE folding it in. Do not use it if the distributions diverge.

Run with no arguments after editing the paths in CONFIG.
"""
import os, io, sys
import numpy as np
import pandas as pd

# -------------------------------------------------------------------- CONFIG
CONFIG = {
    "flows": "labeled_flows_groundtruth.csv",   # the content-labelled flows (5 classes)
    "cic": "darknet.csv",                        # CIC-Darknet2020
    "benign_class": "Browse",                    # the benign class name in the labels
    "net_col": "network_source",                 # Tor/I2P column in the flows
    "morph_intensity": 0.6,                       # 0..1 obfuscation strength for flows_morphed
    "morph_seed": 42,
    "out_dir": ".",
}
FEATURES = ["pkt_count", "bytes_total", "fwd_pkts", "rev_pkts", "bytes_fwd", "bytes_rev",
            "duration_s", "pps", "bps", "iat_count", "iat_mean", "iat_std", "iat_max",
            "pkt_size_mean", "pkt_size_std", "pkt_size_min", "pkt_size_max",
            "fwd_byte_ratio", "rev_byte_ratio", "rev_over_fwd", "fwd_over_rev"]
CELL = 514.0   # Tor sends data in fixed 512-byte cells (+2B circuit header); used for padding

OUT = io.StringIO()
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n")


# ------------------------------------------------------------- CIC -> the schema
def map_cic(df):
    """Map CICFlowMeter columns to the 21 features. CIC durations/IATs are microseconds."""
    df = df.copy(); df.columns = [c.strip() for c in df.columns]
    g = {c.lower(): c for c in df.columns}
    def col(name): return df[g[name.lower()]] if name.lower() in g else pd.Series(0.0, index=df.index)
    dur = pd.to_numeric(col("Flow Duration"), errors="coerce") / 1e6            # us -> s
    fwd_pkts = pd.to_numeric(col("Total Fwd Packet"), errors="coerce")
    rev_pkts = pd.to_numeric(col("Total Bwd packets"), errors="coerce")
    bytes_fwd = pd.to_numeric(col("Total Length of Fwd Packet"), errors="coerce")
    bytes_rev = pd.to_numeric(col("Total Length of Bwd Packet"), errors="coerce")
    pkt_count = fwd_pkts + rev_pkts
    bytes_total = bytes_fwd + bytes_rev
    out = pd.DataFrame(index=df.index)
    out["pkt_count"] = pkt_count
    out["bytes_total"] = bytes_total
    out["fwd_pkts"] = fwd_pkts
    out["rev_pkts"] = rev_pkts
    out["bytes_fwd"] = bytes_fwd
    out["bytes_rev"] = bytes_rev
    out["duration_s"] = dur
    out["pps"] = pkt_count / dur.replace(0, np.nan)
    out["bps"] = bytes_total / dur.replace(0, np.nan)
    out["iat_count"] = (pkt_count - 1).clip(lower=0)
    out["iat_mean"] = pd.to_numeric(col("Flow IAT Mean"), errors="coerce") / 1e6
    out["iat_std"] = pd.to_numeric(col("Flow IAT Std"), errors="coerce") / 1e6
    out["iat_max"] = pd.to_numeric(col("Flow IAT Max"), errors="coerce") / 1e6
    out["pkt_size_mean"] = pd.to_numeric(col("Packet Length Mean"), errors="coerce")
    out["pkt_size_std"] = pd.to_numeric(col("Packet Length Std"), errors="coerce")
    out["pkt_size_min"] = pd.to_numeric(col("Packet Length Min"), errors="coerce")
    out["pkt_size_max"] = pd.to_numeric(col("Packet Length Max"), errors="coerce")
    out["fwd_byte_ratio"] = bytes_fwd / bytes_total.replace(0, np.nan)
    out["rev_byte_ratio"] = bytes_rev / bytes_total.replace(0, np.nan)
    out["rev_over_fwd"] = bytes_rev / bytes_fwd.replace(0, np.nan)
    out["fwd_over_rev"] = bytes_fwd / bytes_rev.replace(0, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # channel label (normalise case/spelling)
    lab = col("Label").astype(str).str.strip().str.lower()
    out["channel"] = np.where(lab.str.contains("tor") & ~lab.str.contains("non"), "Tor", "Non-Tor")
    return out


# ------------------------------------------------------------- obfuscation morph
def morph_flows(df, intensity, seed, defences=("torcell", "obfs4", "wtfpad")):
    """Feature-space obfuscation of real flows. Each defence can be applied on its own, so the
    pipeline can measure cross-defence transfer (train on some defences, test on a held-out one):
       - torcell : Tor fixed 512B cells, pad each packet up to a cell multiple;
       - obfs4   : random padding + dummy-packet injection;
       - wtfpad  : adaptive dummy insertion that regularises IAT and packet size.
       Label is preserved. This is a documented simulation over flow statistics, not a re-capture."""
    rng = np.random.default_rng(seed)
    d = df.copy(); n = len(d)
    defences = set(defences)
    f = {c: d[c].astype(float).values for c in FEATURES if c in d}
    fwd_p = f["fwd_pkts"].copy(); rev_p = f["rev_pkts"].copy()
    b_fwd = f["bytes_fwd"].copy(); b_rev = f["bytes_rev"].copy()
    dur = f["duration_s"].copy()
    iat_mean = f.get("iat_mean"); iat_std = f.get("iat_std"); iat_max = f.get("iat_max")
    psz_std = f.get("pkt_size_std"); psz_max = f.get("pkt_size_max"); psz_min = f.get("pkt_size_min")

    jitter = rng.uniform(1.0, 1.0 + 0.30 * intensity, n)      # obfuscation adds latency
    dummy = rng.uniform(0.05, 0.05 + 0.20 * intensity, n)     # fraction of dummy packets

    fwd_ppkt = np.where(fwd_p > 0, b_fwd / np.maximum(fwd_p, 1), 0.0)
    rev_ppkt = np.where(rev_p > 0, b_rev / np.maximum(rev_p, 1), 0.0)

    if "torcell" in defences:                                  # pad each packet up to a Tor cell
        fwd_ppkt = np.ceil(np.maximum(fwd_ppkt, 1) / CELL) * CELL
        rev_ppkt = np.ceil(np.maximum(rev_ppkt, 1) / CELL) * CELL
        if psz_max is not None: psz_max = np.maximum(psz_max, CELL)
        if psz_min is not None: psz_min = np.where(psz_min > 0, np.minimum(psz_min, CELL), psz_min)
    if "obfs4" in defences:                                    # dummy packets + random padding
        fwd_p = fwd_p + np.round(fwd_p * dummy)
        rev_p = rev_p + np.round(rev_p * dummy)
        fwd_ppkt = fwd_ppkt * (1 + rng.uniform(0, 0.20 * intensity, n))
        rev_ppkt = rev_ppkt * (1 + rng.uniform(0, 0.20 * intensity, n))
    if "wtfpad" in defences:                                   # regularise timing and sizes
        dur = np.maximum(dur * jitter, 1e-6)
        if iat_mean is not None: iat_mean = iat_mean * jitter
        if iat_std is not None: iat_std = iat_std * (1 - 0.4 * intensity)
        if iat_max is not None: iat_max = iat_max * jitter
        if psz_std is not None: psz_std = psz_std * (1 - 0.5 * intensity)
        fwd_p = fwd_p + np.round(fwd_p * dummy * 0.5)
        rev_p = rev_p + np.round(rev_p * dummy * 0.5)

    new_b_fwd = fwd_ppkt * fwd_p; new_b_rev = rev_ppkt * rev_p
    new_cnt = fwd_p + rev_p; new_tot = new_b_fwd + new_b_rev
    new_dur = np.maximum(dur, 1e-6)

    def setc(name, val):
        if name in d: d[name] = val
    setc("fwd_pkts", fwd_p); setc("rev_pkts", rev_p); setc("pkt_count", new_cnt)
    setc("bytes_fwd", new_b_fwd); setc("bytes_rev", new_b_rev); setc("bytes_total", new_tot)
    setc("duration_s", new_dur)
    setc("pps", new_cnt / new_dur); setc("bps", new_tot / new_dur)
    setc("iat_count", np.maximum(new_cnt - 1, 0))
    if iat_mean is not None: setc("iat_mean", iat_mean)
    if iat_std is not None: setc("iat_std", iat_std)
    if iat_max is not None: setc("iat_max", iat_max)
    setc("pkt_size_mean", np.where(new_cnt > 0, new_tot / np.maximum(new_cnt, 1), 0.0))
    if psz_std is not None: setc("pkt_size_std", psz_std)
    if psz_max is not None: setc("pkt_size_max", psz_max)
    if psz_min is not None: setc("pkt_size_min", psz_min)
    setc("fwd_byte_ratio", new_b_fwd / np.maximum(new_tot, 1))
    setc("rev_byte_ratio", new_b_rev / np.maximum(new_tot, 1))
    setc("rev_over_fwd", new_b_rev / np.maximum(new_b_fwd, 1))
    setc("fwd_over_rev", new_b_fwd / np.maximum(new_b_rev, 1))
    return d


def main():
    c = CONFIG
    if not os.path.exists(c["flows"]):
        say(f"[error] {c['flows']} not found. Set CONFIG['flows']."); sys.exit(1)
    flows = pd.read_csv(c["flows"], low_memory=False)
    flows.columns = [x.strip() for x in flows.columns]
    say("=" * 68)
    say(f"YOUR FLOWS: {flows.shape[0]:,} rows x {flows.shape[1]} cols")
    if "Label" in flows:
        say("Label counts:");
        for k, v in flows["Label"].value_counts().items():
            say(f"   {str(k):20s} {v:>8,}")
    net = c["net_col"]
    if net in flows:
        say(f"{net} counts:")
        for k, v in flows[net].astype(str).value_counts().items():
            say(f"   {str(k):20s} {v:>8,}")
    miss = [f for f in FEATURES if f not in flows.columns]
    if miss:
        say(f"[warn] the flows are missing features (will skip morph on them): {miss}")

    # ---------------- 2) obfuscation-morphed copy of the own flows (all classes)
    say("\n" + "=" * 68); say("BUILD flows_morphed.csv (obfuscation robustness, labels preserved)")
    morph_cols = [f for f in FEATURES if f in flows.columns]
    morphed = morph_flows(flows, c["morph_intensity"], c["morph_seed"])
    morphed["morph"] = 1
    mpath = os.path.join(c["out_dir"], "flows_morphed.csv")
    morphed.to_csv(mpath, index=False)
    say(f"wrote {mpath}  (all defences combined, {len(morphed):,} flows, intensity={c['morph_intensity']})")
    # per-defence copies, for the leave-one-defence-out cross-defence robustness test
    for d, fn in [("torcell", "flows_morph_torcell.csv"),
                  ("obfs4", "flows_morph_obfs4.csv"),
                  ("wtfpad", "flows_morph_wtfpad.csv")]:
        md = morph_flows(flows, c["morph_intensity"], c["morph_seed"], defences=(d,))
        md["morph"] = 1
        md.to_csv(os.path.join(c["out_dir"], fn), index=False)
        say(f"wrote {os.path.join(c['out_dir'], fn)}  (single defence: {d})")
    # show the mean shift on a few features so you can sanity-check the morph
    say("mean feature shift (clean -> morphed):")
    for f in ["pkt_count", "bytes_total", "duration_s", "pkt_size_mean", "pkt_size_std", "iat_std"]:
        if f in flows and f in morphed:
            say(f"   {f:14s} {flows[f].mean():12.3f} -> {morphed[f].mean():12.3f}")

    # ---------------- CIC
    if not os.path.exists(c["cic"]):
        say(f"\n[warn] {c['cic']} not found, skipping CIC parts.");
        _dump(); return
    cic = pd.read_csv(c["cic"], low_memory=False)
    cic_m = map_cic(cic)
    say("\n" + "=" * 68); say("CIC mapped to the 21 features")
    say("channel counts:")
    for k, v in cic_m["channel"].value_counts().items():
        say(f"   {str(k):20s} {v:>8,}")

    # 1) CIC Tor-detection sanity-check set (binary, CIC's own task)
    det = cic_m.copy()
    det["Label"] = det["channel"]
    det = det.drop(columns=["channel"])
    dpath = os.path.join(c["out_dir"], "cic_tor_detection.csv")
    det.to_csv(dpath, index=False)
    say(f"\nwrote {dpath}  (binary Tor vs Non-Tor, {len(det):,} flows) for the literature sanity check")

    # 3) CIC Tor-only benign, mapped to the schema, labelled benign (OPTIONAL enrichment)
    tor = cic_m[cic_m["channel"] == "Tor"].drop(columns=["channel"]).copy()
    tor["Label"] = c["benign_class"]; tor[net] = "tor"; tor["source"] = "CIC"
    bpath = os.path.join(c["out_dir"], "cic_tor_benign.csv")
    tor.to_csv(bpath, index=False)
    say(f"wrote {bpath}  ({len(tor):,} CIC Tor benign flows labelled {c['benign_class']})")

    # distribution comparison vs the real Browse, so you can judge unit compatibility
    if "Label" in flows:
        mine = flows[flows["Label"] == c["benign_class"]]
        say(f"\n--- COMPATIBILITY CHECK: the {c['benign_class']} (n={len(mine):,}) vs CIC Tor benign (n={len(tor):,}) ---")
        say(f"{'feature':16s} {'the median':>14s} {'CIC median':>14s} {'ratio':>8s}")
        for f in ["duration_s", "pkt_count", "bytes_total", "pps", "bps", "pkt_size_mean", "iat_mean"]:
            if f in mine and f in tor:
                a = float(np.median(mine[f])); b = float(np.median(tor[f]))
                r = (b / a) if a else float("nan")
                say(f"{f:16s} {a:14.4f} {b:14.4f} {r:8.2f}")
        say("If the ratios are near 1, units are compatible and you can fold cic_tor_benign into Browse.")
        say("If they are orders of magnitude off, DO NOT fold it in; keep CIC only for the sanity check.")
    _dump()


def _dump():
    with open(os.path.join(CONFIG["out_dir"], "augmentation_report.txt"), "w", encoding="utf-8") as f:
        f.write(OUT.getvalue())
    say("\n[done] report written to augmentation_report.txt")


if __name__ == "__main__":
    main()
