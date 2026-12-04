"""Estimates of the paper on the sample of data/processed.

Six cells and subcells by the zero lower bound, small-cluster correction, Holm families,
differences between subcells, raw benchmark, paired difference between extension and
baseline, diagnostics, detection thresholds, covariance matrices.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import core as C
from . import two_year as AB
from . import shares as N
from . import truncation
from . import paths

SEED, B = C.SEED, C.B
CELLS = C.CELLS
COLS5 = AB.COLS5
MIN_N, MIN_G = 6, 3
FS = {"A": [2, 3], "B": [2, 3, 4]}
ET = "America/New_York"


GROUPS = [(t, r, None) for t, r in CELLS] + [("NFP", "neg", True), ("NFP", "neg", False)]


def _lab(t, r, zl):
    return f"{t}/{r}" + ("" if zl is None else ("|ZLB" if zl else "|other"))


def load_sample():
    """
    Event and control windows with z = -r_ZT, the two-year future with the opposite sign.

    Returns:
        DataFrame with eid, type, regime, center, event, r_e, r_b, df2, df, zt_ret, z
    """
    p = pd.read_csv(paths.PROCESSED / "panel.csv")
    p["center"] = pd.to_datetime(p["center"], utc=True)
    z = pd.read_csv(paths.PROCESSED / "zt_windows.csv")
    z["center"] = pd.to_datetime(z["center_utc"], utc=True)
    assert z.center.is_unique
    p = p.merge(z[["center", "zt_ret"]], on="center", how="left", validate="m:1")
    p["z"] = -p["zt_ret"]
    return p


def fc(G):
    """Factor sqrt(G/(G-1)) applied to the standard error of the year-block bootstrap."""
    return float(np.sqrt(G / (G - 1)))


def tp(t, G):
    """Two-sided p value from the t reference with G - 1 degrees of freedom."""
    return float(2 * stats.t.sf(abs(t), G - 1))


def estimable(ids, X, yrs):
    """A subcell is estimated if N >= 6, G >= 3 and the second contract is not constant."""
    if len(ids) < MIN_N or len(set(yrs.values())) < MIN_G:
        return False
    return bool(np.ptp(np.vstack([X[i] for i in ids])[:, 2]) > 0)


def summ(ids, X, yrs):
    """
    Estimates of one cell with the small-cluster correction.

    Args:
        ids, X, yrs: output of two_year.cell

    Returns:
        dict with the keys of two_year.summarize and, in addition, t and p with the
        correction (tc_, pc_), the symmetrised eta, intervals with corrected standard
        errors (cic_) and the corrected Wald statistic (Wc)
    """
    rec = AB.summarize(ids, X, yrs)
    bs, G = AB.boot_ab(ids, X, yrs)          # same seed: same draws as summarize
    f = fc(G)
    S = C.cov(np.vstack([X[i] for i in ids]))
    for tag, F in FS.items():
        m = AB.mom(S, F)
        kb = bs[f"k_{tag}"]
        rec[f"nonfinite_{tag}"] = int((~np.isfinite(kb)).sum())
        rec[f"se_{tag}"] = float(kb.dropna().std(ddof=1))
        rec[f"tc_{tag}"] = rec[f"t_{tag}"] / f
        rec[f"pc_{tag}"] = tp(rec[f"tc_{tag}"], G)
        rec[f"tc_rob_{tag}"] = rec[f"t_rob_{tag}"] / f
        rec[f"pc_rob_{tag}"] = tp(rec[f"tc_rob_{tag}"], G)
        rec[f"pc_norm_{tag}"] = float(2 * stats.norm.sf(abs(rec[f"tc_{tag}"])))
        rec[f"eta_unc_{tag}"] = m["eta_unc"]
        rec[f"sig_eb"] = float(S[0, 1])
        if m["ok"]:
            sl, sh = bs[f"loglo_{tag}"].std(ddof=1), bs[f"loghi_{tag}"].std(ddof=1)
            if np.isfinite(sl) and np.isfinite(sh) and sl > 0 and sh > 0:
                sg = np.sign(m["k_con"])
                a_, b_ = C.im_interval(m["lo"], m["hi"], sl * f, sh * f)
                rec[f"cic_{tag}"] = (min(sg * a_, sg * b_), max(sg * a_, sg * b_))
    rec["tc_d"] = rec["t_d"] / f
    rec["pc_d"] = tp(rec["tc_d"], G)
    rec["Wc"] = rec["W"] / f ** 2
    rec["pc_W_F"] = float(stats.f.sf((G - 2) / (2 * (G - 1)) * rec["Wc"], 2, G - 2)) if G >= 3 else np.nan
    return rec


def cells_table(p):
    """Six cells, with Holm on the corrected p values (primary) and on the uncorrected ones."""
    rows = [dict(cell=f"{t}/{r}", **summ(*AB.cell(p, t, r))) for t, r in CELLS]
    cel = pd.DataFrame(rows)
    for tag in FS:
        cel[f"holm_c_{tag}"] = AB.holm(cel[f"pc_{tag}"])
        cel[f"holm_c_rob_{tag}"] = AB.holm(cel[f"pc_rob_{tag}"])
        cel[f"holm_nc_{tag}"] = AB.holm(cel[f"p_tG1_{tag}"])
    cel["holm_c_d"] = AB.holm(cel["pc_d"])
    cel["holm_W_F"] = AB.holm(cel["p_W_F"])
    cel["holm_c_W_F"] = AB.holm(cel["pc_W_F"])
    return cel


def zlb_table(p):
    """Subcells by the zero lower bound, with Holm over the subcells that can be estimated."""
    rows = []
    for t, r in CELLS:
        for zl in [True, False]:
            ids, X, yrs = AB.cell(p, t, r, zl)
            rec = dict(cell=f"{t}/{r}", zlb=zl, N=len(ids), G=len(set(yrs.values())),
                       estimable=estimable(ids, X, yrs))
            if rec["estimable"]:
                rec.update(summ(ids, X, yrs))
            rows.append(rec)
    z = pd.DataFrame(rows)
    m = z.estimable.values
    for tag in FS:
        for src, dst in ((f"pc_{tag}", f"holm_c_{tag}"), (f"pc_rob_{tag}", f"holm_c_rob_{tag}"),
                         (f"p_tG1_{tag}", f"holm_nc_{tag}")):
            z[dst] = np.nan
            z.loc[m, dst] = AB.holm(z.loc[m, src])
    nine = m & (z.G.values == 9)          # alternative family: the six subcells that span nine years
    z["holm_c_A_nine_years"] = np.nan
    z.loc[nine, "holm_c_A_nine_years"] = AB.holm(z.loc[nine, "pc_A"])
    return z


def holm_joint(cel, z):
    """Holm over the six cells and the estimable subcells taken together."""
    zz = z[z.estimable]
    lab = list(cel.cell) + [f"{c}|{'ZLB' if b else 'other'}" for c, b in zip(zz.cell, zz.zlb)]
    out = pd.DataFrame({"unit": lab})
    for tag in FS:
        out[f"holm_c_{tag}"] = AB.holm(np.r_[cel[f"pc_{tag}"].values, zz[f"pc_{tag}"].values])
    return out


def _eta(rows, F):
    m = AB.mom(C.cov(np.vstack(rows)), F)
    return m["eta_unc"], m["k"]


def delta_joint(p, g1, g2, seed=SEED):
    """
    Difference of the symmetrised eta between two groups, years resampled over their union.

    Args:
        p: sample
        g1, g2: (class, regime, zlb)
        seed: seed of the bootstrap

    Returns:
        dict for baseline and extension with the difference, standard error, corrected t
        and p, percentile interval; draws with fewer than six events in a group are discarded
    """
    c1, c2 = AB.cell(p, *g1), AB.cell(p, *g2)
    years = np.array(sorted(set(c1[2].values()) | set(c2[2].values())))
    by = [{y: [X[i] for i in ids if yrs[i] == y] for y in years} for ids, X, yrs in (c1, c2)]
    G, f = len(years), fc(len(years))

    def stat(draw, F):
        e = []
        for b in by:
            rows = [x for y in draw for x in b[y]]
            if len(rows) < MIN_N:
                return np.nan
            e.append(_eta(rows, F)[0])
        return e[0] - e[1]

    rng = np.random.default_rng(seed)
    draws = [rng.choice(years, G, replace=True) for _ in range(B)]
    out = dict(G=G, N1=len(c1[0]), N2=len(c2[0]), common_years=sorted(set(c1[2].values()) & set(c2[2].values())))
    for tag, F in FS.items():
        e1, e2 = _eta([X for X in c1[1].values()], F)[0], _eta([X for X in c2[1].values()], F)[0]
        d = np.array([stat(dr, F) for dr in draws])
        ok = np.isfinite(d)
        sd = d[ok].std(ddof=1)
        iqr = (np.quantile(d[ok], 0.75) - np.quantile(d[ok], 0.25)) / 1.349
        out[tag] = dict(eta1=e1, eta2=e2, delta=e1 - e2, se=sd * f, tc=(e1 - e2) / (sd * f),
                        pc=tp((e1 - e2) / (sd * f), G), tc_rob=(e1 - e2) / (iqr * f),
                        pc_rob=tp((e1 - e2) / (iqr * f), G),
                        ci_perc=tuple(np.quantile(d[ok], [0.025, 0.975])), discarded=int((~ok).sum()))
    return out


def delta_strat(p, g1, g2):
    """Check: years resampled separately in the two groups, variances added."""
    out = {}
    parts = []
    for j, g in enumerate((g1, g2)):
        ids, X, yrs = AB.cell(p, *g)
        yy = np.array([yrs[i] for i in ids])
        uy = np.unique(yy)
        by = {y: ids[yy == y] for y in uy}
        rng = np.random.default_rng(SEED + j)
        draws = [np.concatenate([by[y] for y in rng.choice(uy, len(uy), replace=True)]) for _ in range(B)]
        parts.append((ids, X, len(uy), draws))
    for tag, F in FS.items():
        var, pt, Gs = 0.0, [], []
        for ids, X, G, draws in parts:
            e = np.array([_eta([X[i] for i in s], F)[0] for s in draws])
            var += np.nanvar(e, ddof=1) * G / (G - 1)
            pt.append(_eta([X[i] for i in ids], F)[0])
            Gs.append(G)
        d = pt[0] - pt[1]
        out[tag] = dict(delta=d, se=float(np.sqrt(var)), tc=d / np.sqrt(var),
                        pc=tp(d / np.sqrt(var), min(Gs)), G=Gs)
    return out


def raw_benchmark(p, t, r, zlb=None, seed=SEED):
    """
    Raw correlation and covariance of (r_e, r_b) in the event windows and in their controls.

    Args:
        p: sample
        t, r, zlb: cell or subcell

    Returns:
        dict with the two correlations, the two covariances, the difference event minus
        control and percentile intervals from the year-block bootstrap (events resampled
        with their controls)
    """
    ids, X, yrs = AB.cell(p, t, r, zlb)
    sub = p[(p.type == t) & ~p.event & p[["r_e", "r_b"]].notna().all(axis=1)]
    ev = {i: X[i][:, :2] for i in ids}
    ct = {i: sub.loc[sub.eid == i, ["r_e", "r_b"]].values for i in ids}

    def st(s):
        E = np.vstack([ev[i] for i in s])
        K = np.vstack([ct[i] for i in s if len(ct[i])])
        SE_, SK = np.cov(E, rowvar=False), np.cov(K, rowvar=False)
        ce = SE_[0, 1] / np.sqrt(SE_[0, 0] * SE_[1, 1])
        ck = SK[0, 1] / np.sqrt(SK[0, 0] * SK[1, 1])
        return np.array([ce, ck, ce - ck, SE_[0, 1], SK[0, 1]])

    pt = st(ids)
    yy = np.array([yrs[i] for i in ids])
    uy = np.unique(yy)
    by = {y: ids[yy == y] for y in uy}
    rng = np.random.default_rng(seed)
    bs = np.array([st(np.concatenate([by[y] for y in rng.choice(uy, len(uy), replace=True)]))
                   for _ in range(B)])
    q = lambda j: tuple(np.nanquantile(bs[:, j], [0.025, 0.975]))
    return dict(N=len(ids), N_controls=int(sum(len(ct[i]) for i in ids)), G=len(uy),
                corr_ev=pt[0], corr_ev_ci=q(0), corr_ct=pt[1], corr_ct_ci=q(1),
                diff=pt[2], diff_ci=q(2), cov_ev=pt[3], cov_ct=pt[4])


def diag_cell(ids, X):
    """Correlation of the two contracts and share of windows in which each contract does not move."""
    M = np.vstack([X[i] for i in ids])
    out = dict(N=len(ids))
    out["corr_ff2_ff3"] = float(np.corrcoef(M[:, 2], M[:, 3])[0, 1]) if np.ptp(M[:, 2]) > 0 else np.nan
    for name, j in (("ff2", 2), ("ff3", 3), ("zt", 4)):
        out[f"unmoved_{name}"] = float(np.mean(M[:, j] == 0))
        out[f"sd_bp_{name}"] = float(M[:, j].std(ddof=1) * 100)
    return out


def loo_years(ids, X, yrs):
    """Subcell estimated leaving out one calendar year at a time."""
    rows = []
    for y in sorted(set(yrs.values())):
        keep = [X[i] for i in ids if yrs[i] != y]
        rec = dict(year_left_out=y, N=len(keep))
        for tag, F in FS.items():
            e, k = _eta(keep, F)
            rec[f"eta_unc_{tag}"], rec[f"k_{tag}"] = e, k
        rows.append(rec)
    return pd.DataFrame(rows)


def sample_table(p):
    """Sample with the two-year future and its composition by class."""
    four = p[p.event & p[AB.COLS4].notna().all(axis=1)]
    five = four[four.z.notna()].copy()
    five["zlb"] = five.center.map(C.is_zlb)
    lost = four[four.z.isna()]
    out = {"four_series": int(len(four)), "five_series": int(len(five)),
           "lost_without_ZT": [dict(type=r.type, center=str(r.center), regime=r.regime) for r in lost.itertuples()]}
    for t in ["FOMC", "CPI", "NFP"]:
        e = five[five.type == t]
        out[t] = dict(N=len(e), neg=int((e.regime == "neg").sum()), pos=int((e.regime == "pos").sum()),
                      zlb=int(e.zlb.sum()), years=int(e.center.dt.year.nunique()),
                      controls=int(((p.type == t) & ~p.event & p.eid.isin(e.eid)).sum()))
    return out


def shares_tetrad(p):
    """Shares, tetrad and scale by cell and for the two NFP/neg subcells (announcements resampled)."""
    rows = []
    for t, r, zl in GROUPS:
        ids, X, _ = AB.cell(p, t, r, zl)
        X4 = np.vstack([X[i] for i in ids])[:, :4]
        rec = dict(cell=_lab(t, r, zl), N=len(ids))
        rec.update(N.shares(X4))
        rec.update(N.tetrad_test(X4))
        m = C.moments(C.cov(X4), "con")
        rec.update(scale=m["scale"], eta_con=m["eta_s"], lo=m["lo"], hi=m["hi"], admissible=m["ok"])
        Z = X4 - X4.mean(axis=0)
        contrib = Z[:, 2] * Z[:, 3]
        j = int(np.argmax(contrib))
        rec["max_event_share_f2f3"] = float(contrib[j] / contrib.sum())
        rec["max_event"] = int(ids[j])
        rows.append(rec)
    return pd.DataFrame(rows)


def threshold_table(cel, zl):
    """
    Detection threshold: the smallest |k| (and |eta|) that would reject k = 0 given the
    estimated standard error, at the unadjusted 5% level and at the first step of Holm.

    Args:
        cel: table of the six cells (cells_table)
        zl: table of the subcells (zlb_table)

    Returns:
        DataFrame with thresholds in units of k and of the purged correlation
    """
    rows = []
    fams = [(r_, 6) for r_ in cel.itertuples()] + [(r_, int(zl.estimable.sum())) for r_ in zl[zl.estimable].itertuples()]
    for r_, m in fams:
        G = int(r_.G)
        se = r_.se_A * fc(G)
        t05, th = stats.t.ppf(0.975, G - 1), stats.t.ppf(1 - 0.05 / (2 * m), G - 1)
        scale = abs(r_.eta_unc_A / r_.k_A)           # 1 / sqrt(R_e R_b)
        rows.append(dict(cell=r_.cell + ("" if not hasattr(r_, "zlb") else ("|ZLB" if r_.zlb else "|other")),
                         G=G, m=m, k=r_.k_A, se_corr=se, eta=r_.eta_unc_A, t_crit_05=t05, t_crit_holm=th,
                         threshold_k_05=t05 * se, threshold_k_holm=th * se,
                         threshold_eta_05=t05 * se * scale, threshold_eta_holm=th * se * scale))
    return pd.DataFrame(rows)


def cov_table(p):
    """Covariance matrix of the event windows by cell: returns in per cent, contracts in basis points."""
    rows = []
    for t, r, zl in GROUPS:
        ids, X, _ = AB.cell(p, t, r, zl)
        M = np.vstack([X[i] for i in ids])[:, :4] * np.array([1.0, 1.0, 100.0, 100.0])
        S = C.cov(M)
        rows.append(dict(cell=_lab(t, r, zl), N=len(ids), s_ee=S[0, 0], s_bb=S[1, 1], s_eb=S[0, 1],
                         s_ef2=S[0, 2], s_ef3=S[0, 3], s_bf2=S[1, 2], s_bf3=S[1, 3],
                         s_f2f2=S[2, 2], s_f3f3=S[3, 3], s_f2f3=S[2, 3]))
    return pd.DataFrame(rows)


def shares_tetrad_years(p, seed=SEED):
    """
    Shares, cross moments and tetrad with the year-block bootstrap and the sqrt(G/(G-1)) correction.

    Returns:
        DataFrame with shares and percentile intervals, t of the cross moments, t and p of
        the tetrad (t reference with G - 1 degrees of freedom), p of the recentred rank-one test
    """
    rows = []
    for t, r, zl in GROUPS:
        ids, X, yrs = AB.cell(p, t, r, zl)
        yy = np.array([yrs[i] for i in ids])
        uy = np.unique(yy)
        G, f = len(uy), fc(len(uy))
        by = {y: np.vstack([X[i] for i in ids[yy == y]])[:, :4] for y in uy}

        def st(M):
            S = C.cov(M)
            pe2 = S[0, 2] * S[0, 3] / S[2, 3]
            pb2 = S[1, 2] * S[1, 3] / S[2, 3]
            tau = S[0, 2] * S[1, 3] - S[0, 3] * S[1, 2]
            return np.array([pe2 / S[0, 0], pb2 / S[1, 1], S[0, 2], S[0, 3], S[1, 2], S[1, 3], tau, pe2]), S

        pt, S = st(np.vstack([X[i] for i in ids])[:, :4])
        Myf = S[np.ix_([0, 1], [2, 3])]
        u, sv, vt = np.linalg.svd(Myf)
        M1, stat = sv[0] * np.outer(u[:, 0], vt[0]), sv[1] ** 2
        rng = np.random.default_rng(seed)
        bs, rec = [], []
        for _ in range(B):
            v, Sb = st(np.vstack([by[y] for y in rng.choice(uy, G, replace=True)]))
            bs.append(v)
            rec.append(np.linalg.svd(Sb[np.ix_([0, 1], [2, 3])] - Myf + M1, compute_uv=False)[1] ** 2)
        bs = np.array(bs)
        fin = np.isfinite(bs).all(axis=1)
        sd = bs[fin].std(axis=0, ddof=1) * f
        ci = lambda j: tuple(np.percentile(bs[fin][:, j], [2.5, 97.5]))
        t_tau = pt[6] / (np.std(bs[:, 6], ddof=1) * f)
        rows.append(dict(cell=_lab(t, r, zl), N=len(ids), G=G, share_e=pt[0], share_e_ci=ci(0),
                         share_b=pt[1], share_b_ci=ci(1), t_ef2=pt[2] / sd[2], t_ef3=pt[3] / sd[3],
                         t_bf2=pt[4] / sd[4], t_bf3=pt[5] / sd[5], t_tau=t_tau, p_tau=tp(t_tau, G),
                         p_rank=float(np.mean(np.array(rec) >= stat)),
                         draws_pe2_nonpos=float(np.mean(bs[fin][:, 7] <= 0)), nonfinite=int((~fin).sum())))
    return pd.DataFrame(rows)


def fomc_concentration(p, top=4):
    """
    Weight of single FOMC statements in the covariance of the two contracts, negative regime.

    Args:
        p: sample
        top: number of events listed

    Returns:
        dict with the events that contribute most to cov(f2, f3) and the estimates of the
        cell without the first of them and without all the windows of its day
    """
    ids, X, yrs = AB.cell(p, "FOMC", "neg")
    X4 = np.vstack([X[i] for i in ids])[:, :4]
    Z = X4 - X4.mean(axis=0)
    share = Z[:, 2] * Z[:, 3] / (Z[:, 2] * Z[:, 3]).sum()
    centre = p[p.event].set_index("eid").center.dt.tz_convert(ET)
    order = np.argsort(-share)[:top]
    first = int(ids[order[0]])
    same_day = [i for i in ids if centre[i].date() == centre[first].date()]
    keys = ["N", "G", "k_A", "tc_A", "pc_A", "eta_unc_A", "admissible_A", "set_A", "discarded_A", "rho23",
            "k_B", "tc_B", "pc_B", "eta_unc_B", "set_B", "d", "tc_d", "pc_d"]

    def without(drop):
        rec = summ(np.array([i for i in ids if i not in drop]), X, yrs)
        return {k: rec.get(k) for k in keys}

    return dict(top=[dict(eid=int(ids[j]), centre_ET=centre[ids[j]].strftime("%Y-%m-%d %H:%M"),
                          share=float(share[j])) for j in order],
                without_first_event=without([first]), without_its_day=without(same_day))


def run_all():
    """
    Every table of the paper from the sample in data/processed.

    Returns:
        (dict of DataFrames, dict of nested results), in the layout written by save_results
    """
    p = load_sample()
    cel, zl = cells_table(p), zlb_table(p)
    sub = [(t, r, z) for t, r in CELLS for z in (True, False)]
    diag = [dict(group=_lab(*g), **diag_cell(*AB.cell(p, *g)[:2]))
            for g in [(t, r, None) for t, r in CELLS] + sub if len(AB.cell(p, *g)[0])]
    nz = AB.cell(p, "NFP", "neg", True)
    tables = dict(
        cells=cel, zlb_subcells=zl, holm_joint=holm_joint(cel, zl),
        raw_benchmark=pd.DataFrame([dict(group=_lab(*g), **raw_benchmark(p, *g)) for g in GROUPS]),
        diagnostics=pd.DataFrame(diag), loo_nfpneg_zlb=loo_years(*nz),
        shares_tetrad=shares_tetrad(p), shares_tetrad_years=shares_tetrad_years(p),
        thresholds=threshold_table(cel, zl), covariances=cov_table(p), truncation=truncation.table(p))
    g_zlb, g_oth, g_pos = ("NFP", "neg", True), ("NFP", "neg", False), ("NFP", "pos", False)
    extras = dict(
        sample=sample_table(p),
        differences=dict(Delta1=dict(joint=delta_joint(p, g_zlb, g_oth), stratified=delta_strat(p, g_zlb, g_oth)),
                         Delta2=dict(joint=delta_joint(p, g_oth, g_pos), stratified=delta_strat(p, g_oth, g_pos))),
        events_per_year_nfpneg_zlb={int(y): int(sum(v == y for v in nz[2].values())) for y in sorted(set(nz[2].values()))},
        fomc_neg=fomc_concentration(p))
    return tables, extras


def _flat(df):
    """Split interval-valued columns into two columns, <name>_lo and <name>_hi."""
    out = {}
    for c in df.columns:
        v = df[c]
        if v.map(lambda x: isinstance(x, (tuple, list))).any():
            out[c + "_lo"] = v.map(lambda x: float(x[0]) if isinstance(x, (tuple, list)) else np.nan)
            out[c + "_hi"] = v.map(lambda x: float(x[1]) if isinstance(x, (tuple, list)) else np.nan)
        else:
            out[c] = v
    return pd.DataFrame(out)


def summary(tables, extras):
    """
    Main numbers of the paper, rounded for display.

    Args:
        tables, extras: output of run_all

    Returns:
        dict with the six cells (Table 1), the subcells by the zero lower bound (Table B3)
        and the two differences of Section 5.3, baseline version
    """
    c = _flat(tables["cells"]).merge(tables["thresholds"][["cell", "threshold_eta_holm"]], on="cell")
    cells = c[["cell", "N", "G", "eta_unc_A", "set_A_lo", "set_A_hi", "tc_A", "pc_A", "holm_c_A", "threshold_eta_holm"]]
    sub = tables["zlb_subcells"][["cell", "zlb", "N", "G", "eta_unc_A", "tc_A", "pc_A", "holm_c_A"]]
    diff = pd.DataFrame({k: {x: float(v["joint"]["A"][x]) for x in ("delta", "se", "tc", "pc")}
                         for k, v in extras["differences"].items()}).T
    return dict(cells=cells.round(3), subcells=sub.round(3), differences=diff.round(3))


def _plain(x):
    """Nested results as plain Python objects for JSON."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def save_results(tables, extras):
    """
    Write the tables as CSV and the nested results as JSON in results/.

    Args:
        tables: dict of DataFrames from run_all
        extras: dict of nested results from run_all

    Returns:
        list of the files written
    """
    import json
    paths.RESULTS.mkdir(exist_ok=True)
    written = []
    for name, df in tables.items():
        _flat(df).to_csv(paths.RESULTS / f"{name}.csv", index=False)
        written.append(f"{name}.csv")
    for name, obj in extras.items():
        (paths.RESULTS / f"{name}.json").write_text(json.dumps(_plain(obj), indent=2))
        written.append(f"{name}.json")
    return written
