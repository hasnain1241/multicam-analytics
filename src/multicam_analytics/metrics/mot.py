"""Multi-object tracking metrics for one sequence.

* HOTA (Luiten et al., IJCV 2021): HOTA, DetA, AssA, LocA, DetRe/DetPr, AssRe/AssPr, averaged over IoU 0.05 ... 0.95
* CLEAR MOT (Bernardin & Stiefelhagen, 2008): MOTA, MOTP, ID switches, fragmentations, mostly tracked / partly tracked /
  mostly lost
* Identity (Ristani et al., 2016): IDF1, IDP, IDR

The definitions follow TrackEval, the reference implementation used by MOTChallenge. This module needs only numpy,
scipy and pandas, so it keeps working when TrackEval does not install on a new numpy.

Both inputs are tables with the columns ``frame, id, x1, y1, x2, y2`` (pixels). Ids can be any integers; frames are
compared by number.

    from multicam_analytics.metrics import evaluate, read_mot
    scores = evaluate(read_mot("gt/gt.txt"), read_mot("tracker.txt"))
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

EPS = 1e-9
ALPHAS = np.arange(0.05, 0.99, 0.05)  # HOTA IoU thresholds 0.05 ... 0.95
COLUMNS = ["frame", "id", "x1", "y1", "x2", "y2"]


def read_mot(path, keep_ignored: bool = False) -> pd.DataFrame:
    """Read a MOTChallenge / MOT 1.1 text file (``frame,id,left,top,width,height,conf,...``).

    In ground-truth files a 7th column of 0 marks boxes to ignore; they are dropped unless ``keep_ignored``.
    """
    raw = pd.read_csv(path, header=None)
    df = pd.DataFrame({"frame": raw[0].astype(int), "id": raw[1].astype(int),
                       "x1": raw[2].astype(float), "y1": raw[3].astype(float)})
    df["x2"] = df["x1"] + raw[4].astype(float)
    df["y2"] = df["y1"] + raw[5].astype(float)
    if not keep_ignored and raw.shape[1] > 6:
        df = df[raw[6].values != 0]
    return df.reset_index(drop=True)


def iou(a, b) -> np.ndarray:
    """IoU matrix between boxes ``a`` (N, 4) and ``b`` (M, 4) in x1, y1, x2, y2."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, EPS)


def _frames(gt: pd.DataFrame, trk: pd.DataFrame):
    """Per frame: gt ids (0..G-1), tracker ids (0..T-1) and their IoU matrix."""
    g_ids = {v: i for i, v in enumerate(sorted(gt["id"].unique()))}
    t_ids = {v: i for i, v in enumerate(sorted(trk["id"].unique()))}
    gg, tg = dict(tuple(gt.groupby("frame"))), dict(tuple(trk.groupby("frame")))
    out = []
    for f in sorted(set(gt["frame"]) | set(trk["frame"])):
        g, t = gg.get(f), tg.get(f)
        gi = np.array([g_ids[v] for v in g["id"]], int) if g is not None else np.zeros(0, int)
        ti = np.array([t_ids[v] for v in t["id"]], int) if t is not None else np.zeros(0, int)
        gb = g[COLUMNS[2:]].values if g is not None else np.zeros((0, 4))
        tb = t[COLUMNS[2:]].values if t is not None else np.zeros((0, 4))
        out.append((gi, ti, iou(gb, tb)))
    return out, len(g_ids), len(t_ids)


def hota(fr, n_g: int, n_t: int) -> dict:
    """HOTA and its parts, averaged over the IoU thresholds ``ALPHAS``."""
    pmc = np.zeros((n_g, n_t))
    g_cnt, t_cnt = np.zeros(n_g), np.zeros(n_t)
    for gi, ti, sim in fr:
        if len(gi) and len(ti):
            den = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            pmc[gi[:, None], ti[None, :]] += np.where(den > EPS, sim / np.maximum(den, EPS), 0.0)
        g_cnt[gi] += 1
        t_cnt[ti] += 1
    gas = pmc / np.maximum(g_cnt[:, None] + t_cnt[None, :] - pmc, EPS)  # global alignment score

    A = len(ALPHAS)
    TP, FN, FP, LOC = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)
    mc = [np.zeros((n_g, n_t)) for _ in range(A)]
    for gi, ti, sim in fr:
        if len(gi) == 0:
            FP += len(ti)
            continue
        if len(ti) == 0:
            FN += len(gi)
            continue
        r, c = linear_sum_assignment(-(gas[gi[:, None], ti[None, :]] * sim))
        for a, al in enumerate(ALPHAS):
            ok = sim[r, c] >= al - EPS
            rr, cc = r[ok], c[ok]
            TP[a] += len(rr)
            FN[a] += len(gi) - len(rr)
            FP[a] += len(ti) - len(rr)
            if len(rr):
                LOC[a] += sim[rr, cc].sum()
                mc[a][gi[rr], ti[cc]] += 1

    AssA, AssRe, AssPr = np.zeros(A), np.zeros(A), np.zeros(A)
    for a in range(A):
        m = mc[a]
        AssA[a] = (m * (m / np.maximum(g_cnt[:, None] + t_cnt[None, :] - m, 1))).sum() / max(1.0, TP[a])
        AssRe[a] = (m * (m / np.maximum(g_cnt[:, None], 1))).sum() / max(1.0, TP[a])
        AssPr[a] = (m * (m / np.maximum(t_cnt[None, :], 1))).sum() / max(1.0, TP[a])
    DetA = TP / np.maximum(1.0, TP + FN + FP)
    H = np.sqrt(DetA * AssA)
    return dict(HOTA=H.mean(), DetA=DetA.mean(), AssA=AssA.mean(),
                DetRe=(TP / np.maximum(1.0, TP + FN)).mean(), DetPr=(TP / np.maximum(1.0, TP + FP)).mean(),
                AssRe=AssRe.mean(), AssPr=AssPr.mean(),
                LocA=(np.maximum(1e-10, LOC) / np.maximum(1e-10, TP)).mean(),
                HOTA_at_0_5=H[np.argmin(abs(ALPHAS - 0.5))])


def clear(fr, n_g: int, n_t: int, thr: float = 0.5) -> dict:
    """CLEAR MOT at IoU >= ``thr``; a gt object keeps its previous tracker id whenever it still matches."""
    TP = FN = FP = IDSW = 0
    motp = 0.0
    g_cnt, g_match, frag = np.zeros(n_g), np.zeros(n_g), np.zeros(n_g)
    prev = np.full(n_g, np.nan)    # last tracker id each gt object had
    prev_t = np.full(n_g, np.nan)  # tracker id in the previous frame (nan = not tracked then)
    for gi, ti, sim in fr:
        g_cnt[gi] += 1
        if len(gi) == 0:
            FP += len(ti)
            continue
        if len(ti) == 0:
            FN += len(gi)
            prev_t[:] = np.nan
            continue
        score = 1000.0 * (ti[None, :] == prev_t[gi][:, None]) + sim
        score[sim < thr - EPS] = 0
        r, c = linear_sum_assignment(-score)
        ok = score[r, c] > 0
        mg, mt = gi[r[ok]], ti[c[ok]]
        pm = prev[mg]
        IDSW += int(np.sum(~np.isnan(pm) & (mt != pm)))
        g_match[mg] += 1
        was = ~np.isnan(prev_t)
        prev[mg] = mt
        prev_t[:] = np.nan
        prev_t[mg] = mt
        frag += (~was) & (~np.isnan(prev_t))
        n = int(ok.sum())
        TP += n
        FN += len(gi) - n
        FP += len(ti) - n
        motp += sim[r[ok], c[ok]].sum()
    seen = g_cnt > 0
    ratio = g_match[seen] / g_cnt[seen]
    return dict(MOTA=(TP - FP - IDSW) / max(1, TP + FN), MOTP=motp / max(1, TP),
                CLR_TP=TP, CLR_FN=FN, CLR_FP=FP, IDSW=IDSW,
                Frag=int(np.sum(np.maximum(frag[frag > 0] - 1, 0))),
                MT=int(np.sum(ratio > 0.8)), PT=int(np.sum((ratio >= 0.2) & (ratio <= 0.8))),
                ML=int(np.sum(ratio < 0.2)),
                CLR_Re=TP / max(1, TP + FN), CLR_Pr=TP / max(1, TP + FP))


def identity(fr, n_g: int, n_t: int, thr: float = 0.5) -> dict:
    """IDF1 / IDP / IDR: the best one-to-one pairing of gt and tracker ids over the whole sequence."""
    match = np.zeros((n_g, n_t))
    g_cnt, t_cnt = np.zeros(n_g), np.zeros(n_t)
    for gi, ti, sim in fr:
        g_cnt[gi] += 1
        t_cnt[ti] += 1
        if len(gi) and len(ti):
            r, c = np.nonzero(sim >= thr - EPS)
            match[gi[r], ti[c]] += 1
    G, T = n_g, n_t
    fp_mat = np.zeros((G + T, G + T))
    fn_mat = np.zeros((G + T, G + T))
    fp_mat[G:, :T] = 1e10
    fn_mat[:G, T:] = 1e10
    for i in range(G):
        fn_mat[i, :T] = g_cnt[i]
        fn_mat[i, T + i] = g_cnt[i]
    for j in range(T):
        fp_mat[:G, j] = t_cnt[j]
        fp_mat[G + j, j] = t_cnt[j]
    fn_mat[:G, :T] -= match
    fp_mat[:G, :T] -= match
    r, c = linear_sum_assignment(fn_mat + fp_mat)
    IDFN, IDFP = fn_mat[r, c].sum(), fp_mat[r, c].sum()
    IDTP = g_cnt.sum() - IDFN
    return dict(IDF1=IDTP / max(1.0, IDTP + 0.5 * IDFP + 0.5 * IDFN), IDR=IDTP / max(1.0, IDTP + IDFN),
                IDP=IDTP / max(1.0, IDTP + IDFP), IDTP=int(IDTP), IDFN=int(IDFN), IDFP=int(IDFP))


def evaluate(gt: pd.DataFrame, trk: pd.DataFrame, iou_thr: float = 0.5) -> dict:
    """All metrics for one sequence. ``gt`` and ``trk`` have the columns frame, id, x1, y1, x2, y2."""
    fr, n_g, n_t = _frames(gt, trk)
    out = dict(gt_ids=n_g, tracker_ids=n_t, gt_boxes=int(len(gt)), tracker_boxes=int(len(trk)))
    if n_g == 0:
        return out
    out.update(hota(fr, n_g, max(n_t, 1)) if n_t else dict(HOTA=0.0, DetA=0.0, AssA=0.0))
    out.update(clear(fr, n_g, max(n_t, 1), iou_thr))
    out.update(identity(fr, n_g, n_t, iou_thr))
    return out
