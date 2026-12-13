# -*- coding: utf-8 -*-
"""
stats.py v3 -- تنها پیاده‌سازی آمار پروژه (FDR، effect size، stability، OLS، selection-aware).

قرارداد علامت (یکسان در همه‌ی مراحل):
    rank_biserial = 1 - 2*U1/(n1*n2)  ،  U1 برای گروه mutated
    > 0 : AUC در mutated پایین‌تر  (mutated حساس‌تر)
    < 0 : AUC در mutated بالاتر    (mutated مقاوم‌تر)
توجه: ضریب OLS روی AUC علامت مخالف دارد (beta>0 یعنی mutated مقاوم‌تر).

مرجع آزمون: Mann-Whitney asymptotic + tie correction + continuity correction.
test_pair (scipy، method="asymptotic") و mwu_columns (برداری) باید یکی باشند؛ تست: tests/test_stats_equivalence.py
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, norm, t as t_dist
from statsmodels.stats.multitest import multipletests


def _finite(x):
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def _pos_int(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x <= 0:
        raise ValueError(f"{name} باید عدد صحیح مثبت باشد (گرفت: {x!r})")
    return int(x)


# ------------------------------------------------------------------ FDR
def fdr(p, method="fdr_bh"):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method=method)[1]
    return out


# ------------------------------------------------------------------ تست دو گروه
def rank_biserial(mut, wt):
    mut, wt = _finite(mut), _finite(wt)
    n1, n2 = len(mut), len(wt)
    if n1 == 0 or n2 == 0:
        return np.nan
    r = rankdata(np.concatenate([mut, wt]))
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2
    return float(1 - 2 * u1 / (n1 * n2))


def test_pair(mut, wt):
    """method="asymptotic" صریح است تا با mwu_columns یکی بماند (در n>=10 هر گروه، 'auto' هم asymptotic است)."""
    mut, wt = _finite(mut), _finite(wt)
    if len(mut) == 0 or len(wt) == 0:
        return {"median_AUC_mutated": np.nan, "median_AUC_wt": np.nan, "delta_median_AUC": np.nan,
                "rank_biserial_effect": np.nan, "p_value": np.nan}
    _, p = mannwhitneyu(mut, wt, alternative="two-sided", method="asymptotic", use_continuity=True)
    return {"median_AUC_mutated": np.median(mut), "median_AUC_wt": np.median(wt),
            "delta_median_AUC": np.median(mut) - np.median(wt),
            "rank_biserial_effect": rank_biserial(mut, wt), "p_value": p}


def mwu_columns(values, G):
    """
    Mann-Whitney برداری: یک بردار values (n) در برابر چند ستون 0/1 در G (n x g).
    معادل mannwhitneyu(method='asymptotic', use_continuity=True, tie-corrected).
    خروجی: n1, n2, U1, p, rank_biserial
    گروه خالی (n1=0 یا n2=0) یا n<2 => rank_biserial و p = NaN (نه تقسیم بر صفر).
    sd=0 (همه‌ی مقادیر برابر) => p=1.
    """
    v = np.asarray(values, float)
    G = np.asarray(G, float)
    n = len(v)
    r = rankdata(v)
    n1 = G.sum(0)
    n2 = n - n1
    U1 = r @ G - n1 * (n1 + 1) / 2
    _, cnt = np.unique(v, return_counts=True)
    tie = float((cnt ** 3 - cnt).sum())
    valid = (n1 > 0) & (n2 > 0) & (n >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = n1 * n2 / 2
        var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1) if n > 1 else np.nan))
        sd = np.sqrt(var)
        U = np.maximum(U1, n1 * n2 - U1)
        z = (U - mu - 0.5) / sd
        p_raw = np.clip(2 * norm.sf(z), 0, 1)
        rb_raw = 1 - 2 * U1 / (n1 * n2)
    p = np.where(valid, np.where(np.isfinite(sd) & (sd > 0), p_raw, 1.0), np.nan)
    rb = np.where(valid, rb_raw, np.nan)
    return n1, n2, U1, p, rb


def rb_p(mut, wt):
    mut, wt = _finite(mut), _finite(wt)
    if len(mut) < 2 or len(wt) < 2:
        return np.nan, np.nan
    v = np.concatenate([mut, wt])
    g = np.r_[np.ones(len(mut)), np.zeros(len(wt))][:, None]
    _, _, _, p, rb = mwu_columns(v, g)
    return float(rb[0]), float(p[0])


# ------------------------------------------------------------------ Bootstrap
def bootstrap_distribution(mut, wt, B, seed=None):
    """
    percentile-bootstrap ناپارامتریک (هر گروه مستقل، با replacement) برای rank-biserial.
    محدودیت‌ها: (1) CI صدکی در n کوچک/توزیع نامتقارن پوشش بهینه ندارد.
    (2) این CI انتخاب زوج بر اساس p اسمی را اصلاح نمی‌کند: selection-adjusted CI نیست و winner's curse را رفع نمی‌کند.
    """
    B = _pos_int(B, "B")
    mut, wt = _finite(mut), _finite(wt)
    if len(mut) < 3 or len(wt) < 3:
        return np.array([])
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(B):
        out[i] = rank_biserial(rng.choice(mut, len(mut)), rng.choice(wt, len(wt)))
    return out


def bootstrap_ci(mut, wt, B, seed=None):
    d = bootstrap_distribution(mut, wt, B, seed)
    if len(d) == 0:
        return (np.nan, np.nan)
    return tuple(np.percentile(d, [2.5, 97.5]))


# ------------------------------------------------------------------ Split-half
def split_half_stability(mut, wt, n_splits=1000, min_group_n=5, alpha=0.05, seed=None):
    """
    پایداری جهت‌دار درونی با نیمه‌های مجزا (بدون replacement).
    هر split: هر گروه به دو نیمه‌ی غیرهمپوشان تقسیم می‌شود؛ اثر هر نیمه جداگانه برآورد می‌شود.
      same_direction : هر دو نیمه علامت یکسان و غیرصفر
      match_full     : هر دو نیمه هم‌علامت با اثر نمونه‌ی کامل  (معیار gating)
      nominal_p      : match_full و p<alpha در هر دو نیمه
    مخرج همه‌ی درصدها = n_splits (کل splitهای تلاش‌شده)؛ split نامعتبر «شکست» حساب می‌شود، نه حذف.
    split_status:
      insufficient_group_size : حجم نمونه اجازه‌ی split نداد (n_splits_attempted = 0)
      full_effect_zero_or_invalid : اثر نمونه‌ی کامل صفر/نامعتبر است (n_splits_attempted = 0)
      no_valid_split : split انجام شد ولی همه نامعتبر بودند (n_splits_attempted = n_splits)
      completed : حداقل یک split معتبر
    این یک تحلیل پایداری داخلی است، نه replication مستقل و نه اصلاح selection bias.
    splitها وابسته‌اند (از همان مشاهدات استفاده می‌کنند).
    """
    n_splits = _pos_int(n_splits, "n_splits")
    min_group_n = _pos_int(min_group_n, "min_group_n")
    mut, wt = _finite(mut), _finite(wt)

    def _empty(status, attempted=0):
        return {"split_status": status, "n_splits_attempted": attempted, "n_splits_valid": 0,
                "pct_valid_splits": np.nan, "pct_both_halves_same_direction": np.nan,
                "pct_both_halves_match_full": np.nan, "pct_both_halves_match_full_among_valid": np.nan,
                "pct_both_halves_nominal_p": np.nan}

    n1, n2 = len(mut), len(wt)
    if n1 < 2 * min_group_n or n2 < 2 * min_group_n:
        return _empty("insufficient_group_size")
    full = rank_biserial(mut, wt)
    s = np.sign(full)
    if not np.isfinite(full) or s == 0:
        return _empty("full_effect_zero_or_invalid")
    rng = np.random.default_rng(seed)
    h1, h2 = n1 // 2, n2 // 2
    valid = same = match = nom = 0
    for _ in range(n_splits):
        i, j = rng.permutation(n1), rng.permutation(n2)
        ea, pa = rb_p(mut[i[:h1]], wt[j[:h2]])
        eb, pb = rb_p(mut[i[h1:2 * h1]], wt[j[h2:2 * h2]])
        if not (np.isfinite(ea) and np.isfinite(eb) and np.isfinite(pa) and np.isfinite(pb)):
            continue
        valid += 1
        sa, sb = np.sign(ea), np.sign(eb)
        if sa != 0 and sa == sb:
            same += 1
            if sa == s:
                match += 1
                if pa < alpha and pb < alpha:
                    nom += 1
    if valid == 0:
        return _empty("no_valid_split", attempted=n_splits)
    return {"split_status": "completed", "n_splits_attempted": n_splits, "n_splits_valid": valid,
            "pct_valid_splits": 100 * valid / n_splits,
            "pct_both_halves_same_direction": 100 * same / n_splits,
            "pct_both_halves_match_full": 100 * match / n_splits,
            "pct_both_halves_match_full_among_valid": 100 * match / valid,
            "pct_both_halves_nominal_p": 100 * nom / n_splits}


# ------------------------------------------------------------------ Outlier / robust
def winsorize(arr, limits=(0.05, 0.05)):
    arr = _finite(arr)
    if len(arr) < 3:
        return arr.copy()
    lo, hi = np.percentile(arr, [limits[0] * 100, (1 - limits[1]) * 100])
    return np.clip(arr, lo, hi)


def trim(arr, proportion=0.05):
    arr = np.sort(_finite(arr))
    k = int(np.floor(len(arr) * proportion))
    if len(arr) < 5 or k == 0 or len(arr) - 2 * k < 1:
        return arr
    return arr[k:-k]


def remove_outliers_iqr(mut, wt, k=1.5):
    def _rm(a):
        a = _finite(a)
        if len(a) < 4:
            return a, 0
        q1, q3 = np.percentile(a, [25, 75])
        c = a[(a >= q1 - k * (q3 - q1)) & (a <= q3 + k * (q3 - q1))]
        return c, len(a) - len(c)
    cm, rm = _rm(mut)
    cw, rw = _rm(wt)
    return cm, cw, rm + rw


# ------------------------------------------------------------------ Permutation (دو گروه)
def permutation_test(mut, wt, n_perm=2000, seed=None):
    n_perm = _pos_int(n_perm, "n_perm")
    mut, wt = _finite(mut), _finite(wt)
    if len(mut) < 3 or len(wt) < 3:
        return np.nan, np.nan
    obs = rank_biserial(mut, wt)
    pooled = np.concatenate([mut, wt])
    r = rankdata(pooled)
    n1, n = len(mut), len(pooled)
    n2 = n - n1
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n_perm, n)), axis=1)[:, :n1]
    u1 = r[idx].sum(1) - n1 * (n1 + 1) / 2
    perm = 1 - 2 * u1 / (n1 * n2)
    return float(obs), float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))


# ------------------------------------------------------------------ OLS
OLS_MAX_COND = 1e10          # condition number ماتریس طراحی؛ بیشتر => None (بدشرط)
OLS_MAX_LEVERAGE = 1 - 1e-8  # leverage بیشتر => HC3 ناپایدار => None


def ols(y, X):
    """
    OLS با intercept. y: Series هم‌ایندکس با X (DataFrame).
    p_value: SE کلاسیک ؛ p_value_HC3: SE robust (HC3). HC3 فقط SE مقاوم است، نه مقاوم‌سازی مدل در برابر confounding/misspecification.
    None وقتی: ورودی نامعتبر، n کم، rank-deficient، condition number > OLS_MAX_COND، leverage ~ 1،
    یا ضرایب/SEها غیرمتناهی.
    خروجی: n، n_input، n_dropped (حذف‌شده برای NaN/inf)، condition_number، max_leverage، df_resid، table.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or X.columns.duplicated().any():
        return None
    y = pd.Series(y, dtype=float)
    d0 = pd.concat([y.rename("__y"), X.astype(float)], axis=1).replace([np.inf, -np.inf], np.nan)
    n_input = len(d0)
    d = d0.dropna()
    n = len(d)
    cols = list(X.columns)
    if n < len(cols) + 2:
        return None
    Xm = np.column_stack([np.ones(n), d[cols].to_numpy()])
    yv = d["__y"].to_numpy()
    k = Xm.shape[1]
    beta, _, rank, _ = np.linalg.lstsq(Xm, yv, rcond=None)
    if rank < k:
        return None
    cond = float(np.linalg.cond(Xm))
    if not np.isfinite(cond) or cond > OLS_MAX_COND:
        return None
    dfr = n - k
    res = yv - Xm @ beta
    try:
        XtXi = np.linalg.inv(Xm.T @ Xm)
    except np.linalg.LinAlgError:
        return None
    se = np.sqrt(np.diag(XtXi) * (res @ res) / dfr)
    h = np.einsum("ij,jk,ik->i", Xm, XtXi, Xm)
    if not np.all(np.isfinite(h)) or h.max() > OLS_MAX_LEVERAGE:
        return None
    meat = Xm.T @ (Xm * ((res / (1 - h)) ** 2)[:, None])
    se3 = np.sqrt(np.diag(XtXi @ meat @ XtXi))
    if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(se)) and np.all(np.isfinite(se3))):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t3 = beta / se, beta / se3
    p1, p3 = 2 * t_dist.sf(np.abs(t1), dfr), 2 * t_dist.sf(np.abs(t3), dfr)
    if len(cols) == 1:
        vif = np.array([1.0])
    else:
        try:
            vif = np.diag(np.linalg.inv(np.corrcoef(d[cols].to_numpy().T)))
        except np.linalg.LinAlgError:
            vif = np.full(len(cols), np.inf)
    tab = pd.DataFrame({"term": ["Intercept"] + cols, "coef": beta, "std_err": se, "t_value": t1,
                        "p_value": p1, "p_value_HC3": p3, "VIF": np.r_[np.nan, vif]})
    return {"n": int(n), "n_input": int(n_input), "n_dropped": int(n_input - n), "df_resid": int(dfr),
            "condition_number": cond, "max_leverage": float(h.max()), "table": tab}


# ------------------------------------------------------------------ Selection-aware tools
def signed_z(effect, p):
    """z علامت‌دار از p دوطرفه. مشروط بر اینکه effect و p از یک آزمون/یک قرارداد علامت باشند. p خارج [0,1] یا NaN => NaN."""
    effect = np.asarray(effect, float)
    p = np.asarray(p, float)
    if effect.shape != p.shape:
        raise ValueError("effect و p باید هم‌شکل باشند")
    p = np.where((p >= 0) & (p <= 1), p, np.nan)
    p = np.clip(p, 1e-300, 1)
    return np.sign(effect) * norm.isf(p / 2)


def eb_shrink(z, n_iter=300, tol=1e-10, min_n=10):
    """
    shrinkage اکتشافی (effect_EB): mixture نرمال (null نقطه‌ای + N(0,tau2)) روی z-scoreهای کل screen (EM)،
    میانگین posterior (Tweedie). خروجی: factor = E[mu|z]/z، local_fdr = P(null|z)، info.
    «selection-adjusted effect» نیست؛ در مقاله: shrinkage-based exploratory estimate. وارد G1/G2/G3 نمی‌شود.
    ورودی خالی یا کمتر از min_n مقدار متناهی، یا نبود همگرایی/جواب نامعتبر => خروجی NaN و info["converged"]=False.
    """
    z = np.asarray(z, float)
    ok = np.isfinite(z)
    zz = z[ok]
    factor = np.full(len(z), np.nan)
    lfdr = np.full(len(z), np.nan)
    bad = {"pi0": np.nan, "tau2": np.nan, "converged": False, "n_iter": 0, "n_finite": int(ok.sum())}
    if len(zz) < min_n:
        return factor, lfdr, bad
    pi0, tau2 = 0.9, 1.0
    converged, it = False, 0
    for it in range(1, n_iter + 1):
        f0 = norm.pdf(zz, 0, 1)
        f1 = norm.pdf(zz, 0, np.sqrt(1 + tau2))
        w1 = (1 - pi0) * f1 / (pi0 * f0 + (1 - pi0) * f1 + 1e-300)
        pi0_new = float(np.clip(1 - w1.mean(), 0.01, 0.999))
        tau2_new = max((w1 * zz ** 2).sum() / max(w1.sum(), 1e-12) - 1, 1e-6)
        delta = abs(pi0_new - pi0) + abs(tau2_new - tau2)
        pi0, tau2 = pi0_new, tau2_new
        if delta < tol:
            converged = True
            break
    if not (np.isfinite(pi0) and np.isfinite(tau2)):
        return factor, lfdr, bad
    f0 = norm.pdf(zz, 0, 1)
    f1 = norm.pdf(zz, 0, np.sqrt(1 + tau2))
    w1 = (1 - pi0) * f1 / (pi0 * f0 + (1 - pi0) * f1 + 1e-300)
    post = w1 * zz * tau2 / (1 + tau2)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor[ok] = np.where(np.abs(zz) > 1e-9, post / zz, 0.0)
    lfdr[ok] = 1 - w1
    return factor, lfdr, {"pi0": pi0, "tau2": tau2, "converged": converged, "n_iter": it, "n_finite": int(ok.sum())}


def mde_rank_biserial(n1, n2, power=0.8, alpha=0.05):
    """
    کوچک‌ترین |rank-biserial| با توان مشخص؛ تقریب نرمال برای Mann-Whitney با واریانس U تحت H0 بدون tie
    (var(U)=n1*n2*(n1+n2+1)/12 ، rb = 1-2U/(n1 n2)). فرض‌ها: نمونه‌های مستقل، تقریب نرمال، توان با همان SE تحت H0 (تقریبی)؛
    tie و شکل توزیع لحاظ نشده است.
    """
    if n1 < 2 or n2 < 2 or not (0 < power < 1) or not (0 < alpha < 1):
        return np.nan
    z = norm.isf(alpha / 2) + norm.ppf(power)
    se = np.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2))
    return float(min(1.0, 2 * z * se))


def power_resample(mut_ref, wt_ref, n1, n2, w=1.0, B=2000, alpha=0.05, seed=None):
    """
    توان تشخیص هم‌جهت و p<alpha در نمونه‌ای با اندازه‌ی (n1,n2) -- تحلیل توان اکتشافی، نه توان واقعی مطالعه.
    mutated ها: با احتمال w از توزیع mutated مرجع، وگرنه از WT مرجع (w<1 اثر را تقریباً w برابر کوچک می‌کند).
    NaN اگر اثر مرجع صفر/نامعتبر باشد (معیار هم‌جهتی بی‌معنی است).
    """
    B = _pos_int(B, "B")
    n1, n2 = _pos_int(n1, "n1"), _pos_int(n2, "n2")
    if not (0 <= w <= 1):
        raise ValueError("w باید در [0,1] باشد")
    if not (0 < alpha < 1):
        raise ValueError("alpha باید در (0,1) باشد")
    mut_ref, wt_ref = _finite(mut_ref), _finite(wt_ref)
    if len(mut_ref) < 2 or len(wt_ref) < 2:
        return np.nan
    e0 = rank_biserial(mut_ref, wt_ref)
    s0 = np.sign(e0)
    if not np.isfinite(e0) or s0 == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(B):
        use_mut = rng.random(n1) < w
        a = np.where(use_mut, rng.choice(mut_ref, n1), rng.choice(wt_ref, n1))
        e, p = rb_p(a, rng.choice(wt_ref, n2))
        hit += int(np.isfinite(p) and p < alpha and np.sign(e) == s0)
    return hit / B