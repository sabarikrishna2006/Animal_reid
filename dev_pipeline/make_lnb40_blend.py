"""Reproduce the final Rank-1 tied (Public LB 0.88734) team probability blend:
  - 56% Pipeline B (dev_pipeline): 14% each of dev_bg_swproto_lgb_lprop,
    dev_bg_swproto_mlp_lprop, dev_v10_swproto_lgb_lprop, dev_v10_swproto_mlp_lprop
  - 44% Pipeline A (src/reid): v26-weighted 5-model monotone LightGBM ensemble
    (30% v26_sw2152_proto, 25% v25_sw2152_lda512, 20% v24_sw2152, 15% v19_bgclean_v2, 10% v17_bgclean_conn)

All probabilities are combined in calibrated linear probability space (validated on 8-split Honest CV).
"""
import argparse
import glob
import os
import pickle
import numpy as np
import pandas as pd

NEW = "new_individual"


def load_latest_probs(directory: str, slug: str):
    matches = [
        p for p in sorted(glob.glob(os.path.join(directory, f"*{slug}*.probs.pkl")))
        if not p.endswith(".cv.probs.pkl")
    ]
    if not matches:
        raise FileNotFoundError(f"No .probs.pkl matching '{slug}' in {directory}")
    with open(matches[-1], "rb") as f:
        return pickle.load(f)


def build_lnb40(data_dir: str, dev_probs_dir: str, sab_probs_dir: str, out_csv: str):
    tr = pd.read_csv(os.path.join(data_dir, "train.csv"), dtype=str)
    te = pd.read_csv(os.path.join(data_dir, "test.csv"), dtype=str)
    allowed = {
        sp: set(tr.loc[tr["species"] == sp, "identity"]) | {NEW}
        for sp in ("hyena", "leopard")
    }

    with open(os.path.join(dev_probs_dir, "test_probs_dev_bg_swproto_lgb_lprop.pkl"), "rb") as f:
        bg_lgb = pickle.load(f)
    with open(os.path.join(dev_probs_dir, "test_probs_dev_bg_swproto_mlp_lprop.pkl"), "rb") as f:
        bg_mlp = pickle.load(f)
    with open(os.path.join(dev_probs_dir, "test_probs_dev_v10_swproto_lgb_lprop.pkl"), "rb") as f:
        v10_lgb = pickle.load(f)
    with open(os.path.join(dev_probs_dir, "test_probs_dev_v10_swproto_mlp_lprop.pkl"), "rb") as f:
        v10_mlp = pickle.load(f)

    s17 = load_latest_probs(sab_probs_dir, "v17_bgclean_conn")
    s19 = load_latest_probs(sab_probs_dir, "v19_bgclean_v2")
    s24 = load_latest_probs(sab_probs_dir, "v24_fullbg_sw2152")
    s25 = load_latest_probs(sab_probs_dir, "v25_fullbg_sw2152_lda512")
    s26 = load_latest_probs(sab_probs_dir, "v26_fullbg_sw2152_proto")

    parts = [
        (bg_lgb, 0.14), (bg_mlp, 0.14), (v10_lgb, 0.14), (v10_mlp, 0.14),
        (s26, 0.132), (s25, 0.110), (s24, 0.088), (s19, 0.066), (s17, 0.044),
    ]
    assert abs(sum(w for _, w in parts) - 1.0) < 1e-9

    preds = []
    for qid, sp in zip(te["id"], te["species"]):
        scores = {}
        for probs, w in parts:
            for lbl, val in probs[qid].items():
                scores[lbl] = scores.get(lbl, 0.0) + w * float(val)
        ranked = sorted(scores, key=lambda l: (-scores[l], l))
        labs = [l for l in ranked if l in allowed[sp]][:5]
        for l in [NEW] + sorted(allowed[sp]):
            if len(labs) == 5:
                break
            if l not in labs:
                labs.append(l)
        assert len(labs) == 5 and len(set(labs)) == 5 and set(labs) <= allowed[sp], qid
        preds.append(" ".join(labs))

    sub = pd.DataFrame({"id": te["id"], "predictions": preds})
    assert len(sub) == 2791 and sub["id"].is_unique and int(sub.isna().sum().sum()) == 0
    sub.to_csv(out_csv, index=False)
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/reid_student_data_main")
    ap.add_argument("--dev-probs-dir", default="solution")
    ap.add_argument("--sab-probs-dir", default="submissions")
    ap.add_argument("--out", default="submissions/sub_team_blend_lnb40_dev56_v26w.csv")
    args = ap.parse_args()
    sub = build_lnb40(args.data_dir, args.dev_probs_dir, args.sab_probs_dir, args.out)
    top1 = sub["predictions"].str.split().str[0].values
    print(f"Saved {args.out}: {len(sub)} rows, new@1={float(np.mean(top1 == NEW)):.4f}")
