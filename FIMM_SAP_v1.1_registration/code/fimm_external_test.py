# -*- coding: utf-8 -*-
"""
fimm_external_test.py -- one-shot external test of the FROZEN BeatAML main list in the FIMM AML cohort
(Malani et al., Cancer Discov 2022; Zenodo 10.5281/zenodo.7370747).

Read-only with respect to the frozen pipeline: it imports common/stats.py (statistics) and never edits it.

Version 1.1 (see SAP amendments). Stages
  prepare : builds cohort, drug map, SAP and an evaluability table. Looks at group sizes and drug availability only.
            NO association statistic is computed.
  run     : ONE-SHOT. Refuses unless SAP hash, SAP_REGISTERED.txt, code/stats/drug-map/frozen-list/FIMM-file hashes all match.
            Writes RUN_STARTED BEFORE computing; ends with RUN_COMPLETED or RUN_FAILED. A completed run can never be repeated;
            a failed run can be retried only with --deviation (failed evidence is archived, never deleted).
  mark-failed : writes RUN_FAILED for a run that was killed without a terminal marker.
            All parameters come from sap.json (load_and_validate_sap); analysis functions have no defaults.

Sign convention (identical to BeatAML): effect > 0  =>  mutated group MORE SENSITIVE.
  sDSS/DSS: higher = more sensitive, so values are multiplied by -1 before the rank-biserial is computed.
"""
import argparse, hashlib, json, sys, shutil, subprocess, traceback, logging, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, binomtest

HERE = Path(__file__).resolve().parent
DATA_TAGS = ("0", "1.1", "2", "3.2", "6")          # the FIMM files that actually enter the analysis

# SAP_TEMPLATE is read ONLY by `prepare` to write sap.json. No analysis function reads it or has it as a default:
# every function that computes or classifies takes `sap` (the dict from load_and_validate_sap) as a required argument.
SAP_TEMPLATE = {
    "sap_version": "1.1",
    "amendments": [
        "v1.1 (pre-run, dated before any FIMM association statistic was computed): (1) all parameters are read from sap.json "
        "only (no hard-coded defaults in analysis functions); (2) fdr_method, flt3_unknown_policy made explicit (unchanged); contradiction criterion changed from unadjusted p<0.05 to "
        "BH q<0.10 (same family and threshold as validation) to control multiplicity symmetrically - decided before any FIMM statistic was computed; (3) data_manifest added (name, size, sha256 of the FIMM files used); "
        "(4) harmonisation correction: 'Nutlin 3a' is NOT mapped to 'Nutlin-3' (racemate; 3a is the active enantiomer) - "
        "the 139-pair frozen list is unchanged, the number of evaluable pairs falls 87 -> 86 as a consequence; "
        "(5) one-shot protocol: RUN_STARTED/RUN_COMPLETED/RUN_FAILED markers, retry only with a dated deviation file."
    ],
    "frozen_candidate_list_sha256_expected": "80a4fff8eaff11155b2b606ccca1239d1915506bf801c2a43fbc3ae34ee0fc24",
    "cohort": "FIMM AML (Zenodo 10.5281/zenodo.7370747, File_0..File_6)",
    "unit": "patient (Patient id = Sample_ID prefix, e.g. AML_001_01 -> AML_001)",
    "sample_rule": "one sample per patient; must have exome (File_6) AND DSRT (File_3.2, non-healthy); "
                   "priority Diagnosis > Refractory > Relapse; ties -> lowest Sample_ID",
    "genotype": "File_6 binary matrix (genes mutated in >=5/225 samples). FLT3 composite = WES mutation OR clinical FLT3_ITD==1 "
                "(File_1.1); WES-negative with missing ITD = UNKNOWN and EXCLUDED from FLT3 tests in the primary analysis",
    "flt3_unknown_policy": "exclude",
    "primary_outcome": "sDSS (File_3.2), duplicate compound names within a sample collapsed by median",
    "sign": "values multiplied by -1; effect>0 = mutated more sensitive (BeatAML convention)",
    "test": "two-sided Mann-Whitney U (asymptotic, tie+continuity), rank-biserial effect, percentile bootstrap CI",
    "min_group_n": 10, "validation_fdr": 0.10, "fdr_method": "fdr_bh", "contradiction_q": 0.10,
    "bh_family": "all evaluated pairs of the primary analysis",
    "alpha_power": 0.05, "power_target": 0.80,
    "power_method": "normal approximation at |effect_EB| (frozen shrunken effect) and at the frozen discovery effect: "
                    "power = Phi(|r|/(2*se) - z_{1-alpha/2}), se = sqrt((n1+n2+1)/(12 n1 n2)). "
                    "Departure from the BeatAML resampling power (no discovery AUC distributions available for the FIMM scale). "
                    "Both cohorts use the same effect scale (rank-biserial, range -1..1).",
    "bootstrap_B": 2000, "seed": 20261112,
    "classification": ["validated (concordant, q<validation_fdr)", "contradicted (discordant, q<contradiction_q)",
                       "concordant_ns / discordant_ns, each split into adequately powered (power at EB effect >= power_target) or underpowered",
                       "direction_not_assessable", "not_evaluable (gene absent / drug absent or unmapped / group n<min_group_n)"],
    "contradiction_rationale": "validated and contradicted use the same BH family (all evaluated primary pairs) and the same threshold q<0.10, so both claims are multiplicity-controlled symmetrically. Fixed before the run; not revisited.",
    "sensitivity_variants": ["dss", "flt3_unknown_as_negative", "diagnosis_only"],
    "decision_bearing": "primary only; sensitivity variants are reported, not used for classification",
    "concordance_test": "descriptive only: k/n with Wilson 95% CI and one-sided binomial p; pairs share genes/drugs (not independent)",
    "not_done": ["no selection-adjusted CIs", "no re-selection or re-ranking", "no pair dropped or added",
                 "no covariate (medium, blast %) adjustment in primary"],
}
REQUIRED = {"sap_version": str, "frozen_candidate_list_sha256_expected": str, "min_group_n": int, "validation_fdr": float,
            "fdr_method": str, "contradiction_q": float, "alpha_power": float, "power_target": float, "bootstrap_B": int,
            "seed": int, "flt3_unknown_policy": str, "sensitivity_variants": list, "drug_map_sha256": str,
            "code_sha256": str, "stats_sha256": str, "data_manifest": dict}
KNOWN_VARIANTS = {"dss": ("DSS", {}), "flt3_unknown_as_negative": ("sDSS", {"flt3_unknown_as_negative": True}),
                  "diagnosis_only": ("sDSS", {"diagnosis_only": True})}


def load_and_validate_sap(path):
    sap = json.loads(Path(path).read_text(encoding="utf-8"))
    for k, t in REQUIRED.items():
        if k not in sap:
            raise ValueError(f"sap.json: missing required key '{k}'")
        v = sap[k]
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) if t is float else isinstance(v, t) and not (t is int and isinstance(v, bool))
        if not ok:
            raise ValueError(f"sap.json: '{k}' must be {t.__name__}, got {type(v).__name__}")
    if sap["sap_version"] != "1.1":
        raise ValueError(f"sap.json: expected sap_version 1.1, got {sap['sap_version']}")
    if sap["min_group_n"] < 2 or sap["bootstrap_B"] < 100:
        raise ValueError("sap.json: min_group_n>=2 and bootstrap_B>=100 required")
    for k in ("validation_fdr", "contradiction_q", "alpha_power", "power_target"):
        if not 0 < sap[k] < 1:
            raise ValueError(f"sap.json: '{k}' must be in (0,1)")
    if sap["fdr_method"] != "fdr_bh":
        raise ValueError("sap.json: fdr_method must be fdr_bh")
    if sap["flt3_unknown_policy"] != "exclude":
        raise ValueError("sap.json: primary flt3_unknown_policy must be 'exclude'")
    bad = set(sap["sensitivity_variants"]) - set(KNOWN_VARIANTS)
    if bad:
        raise ValueError(f"sap.json: unknown sensitivity variants {bad}")
    return sap


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


MANUAL_MAP = {"Azacytidine": "Azacitidine", "Vargetef": "Nintedanib"}
# SAP v1.1 harmonisation correction: "Nutlin 3a" is deliberately left UNMAPPED (Nutlin-3 is the racemate, 3a the active enantiomer).
MANUAL_NOTE = {"Nutlin 3a": "unmapped by design (SAP v1.1): Nutlin-3 racemate is not Nutlin-3a"}
RANK = {"Diagnosis": 0, "Refractory": 1, "Relapse": 2}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def import_stats(repo):
    sys.path.insert(0, str(repo))
    from common import stats
    return stats


# ------------------------------------------------------------------ data
def _find(d, tag, ext=".xlsx"):
    """Find File_<tag>_* with either 1.1 or 1_1 style names (Zenodo uses dots)."""
    hits = sorted({p for t in (tag, tag.replace(".", "_")) for p in Path(d).glob(f"File_{t}_*{ext}")})
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one File_{tag}_*{ext} in {d}, found {len(hits)}")
    return hits[0]


def load_fimm(d):
    d = Path(d)
    ann = pd.read_excel(_find(d, "0"))
    ann["Disease status"] = ann["Disease status"].astype(str).str.strip()
    mut = pd.read_excel(_find(d, "6"), index_col=0)
    dss = pd.read_excel(_find(d, "3.2"), header=2)
    dss = dss[dss["Sample_ID"].astype(str).str.startswith("AML")]
    clin = pd.read_excel(_find(d, "1.1"))[["Patient_ID", "FLT3_ITD"]]
    lib = pd.read_excel(_find(d, "2"))
    return ann, mut, dss, clin, lib


def select_samples(ann, mut, dss, diagnosis_only=False):
    a = ann[ann["Sample_ID"].isin(set(mut.columns) & set(dss["Sample_ID"]))].copy()
    a["pt"] = a["Sample_ID"].str[:7]
    assert (("FPM_" + a["pt"]) == a["Patient_ID"]).all(), "patient id mismatch between File_0 and sample id"
    a["rank"] = a["Disease status"].map(RANK)
    assert a["rank"].notna().all(), "unmapped disease status"
    if diagnosis_only:
        a = a[a["rank"] == 0]
    return a.sort_values(["pt", "rank", "Sample_ID"]).drop_duplicates("pt").reset_index(drop=True)


def flt3_status(wes, itd, unknown_as_negative=False):
    """1 = mutated (WES==1 or ITD==1); 0 = WES-negative and ITD==0; NaN = WES-negative with missing ITD (UNKNOWN)."""
    wes, itd = np.asarray(wes, float), np.asarray(itd, float)
    assert np.isin(itd[~np.isnan(itd)], (0, 1)).all(), "FLT3_ITD must be 0/1/missing"
    st = np.where((wes == 1) | (itd == 1), 1.0, np.where(itd == 0, 0.0, np.nan))
    return np.where(np.isnan(st), 0.0, st) if unknown_as_negative else st


def build_matrices(ann, mut, dss, clin, genes, flt3_unknown_as_negative=False, diagnosis_only=False):
    sel = select_samples(ann, mut, dss, diagnosis_only)
    G = pd.DataFrame({g: mut.loc[g, sel["Sample_ID"]].astype(float).values for g in genes if g in mut.index and g != "FLT3"},
                     index=sel["pt"])
    if "FLT3" in genes:
        itd = sel[["pt"]].merge(clin, left_on="pt", right_on="Patient_ID", how="left")["FLT3_ITD"].values
        wes = mut.loc["FLT3", sel["Sample_ID"]].astype(float).values
        st = flt3_status(wes, itd, flt3_unknown_as_negative)
        G["FLT3"] = pd.Series(st, index=sel["pt"]).values
    Y = {}
    for m in ("sDSS", "DSS"):
        p = dss.pivot_table(index="Sample_ID", columns="Chemical_compound", values=m, aggfunc="median")
        Y[m] = p.reindex(sel["Sample_ID"]).set_axis(sel["pt"].values, axis=0)
    return sel, G, Y


def build_drug_map(frozen, lib):
    import re
    norm_ = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    idx = {}
    for _, r in lib.iterrows():
        for c in ["Preferred name", "Non-proprietary name", "Res. code", "Alias", "Trade names"]:
            if pd.isna(r[c]):
                continue
            for t in re.split(r"[,;/]", str(r[c])):
                t = norm_(t)
                if len(t) >= 3:
                    idx.setdefault(t, set()).add(r["Preferred name"])
    rows = []
    for x in sorted(frozen["drug"].unique()):
        cands = [x, re.sub(r"\(.*?\)", "", x)] + re.findall(r"\((.*?)\)", x)
        hit, how = None, "none"
        for c in cands:
            if norm_(c) in idx:
                hit = sorted(idx[norm_(c)]); how = "auto"; break
        if hit is None and x in MANUAL_MAP:
            hit, how = [MANUAL_MAP[x]], "manual"
        rows.append({"beataml_drug": x, "fimm_compound": hit[0] if hit else "", "n_candidates": len(hit) if hit else 0,
                     "method": how, "note": MANUAL_NOTE.get(x, "")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ statistics
def power_at(r, n1, n2, alpha=0.05):
    if not (np.isfinite(r) and n1 >= 2 and n2 >= 2):
        return np.nan
    se = np.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2))
    return float(norm.cdf(abs(r) / (2 * se) - norm.isf(alpha / 2)))


def evaluate_pairs(stats, frozen, dmap, G, Y, sap):
    cmap = dict(zip(dmap["beataml_drug"], dmap["fimm_compound"]))
    rows = []
    for i, r in frozen.reset_index(drop=True).iterrows():
        comp = cmap.get(r["drug"], "")
        o = {"gene": r["gene"], "drug": r["drug"], "fimm_compound": comp, "r_discovery": r["rank_biserial_effect"],
             "r_EB": r["effect_EB"], "status": None}
        if r["gene"] not in G.columns:
            o["status"] = "non_evaluable_gene_absent"
        elif not comp:
            o["status"] = "non_evaluable_drug_unmapped"
        elif comp not in Y.columns:
            o["status"] = "non_evaluable_drug_absent"
        else:
            y = -Y[comp]                       # sign flip: higher sensitivity = lower value
            g = G[r["gene"]]
            ok = y.notna() & g.notna()
            mut_, wt_ = y[ok & (g == 1)].values, y[ok & (g == 0)].values
            o["n_mut"], o["n_wt"] = len(mut_), len(wt_)
            if len(mut_) < sap["min_group_n"] or len(wt_) < sap["min_group_n"]:
                o["status"] = "non_evaluable_small_group"
            else:
                t = stats.test_pair(mut_, wt_)
                lo, hi = stats.bootstrap_ci(mut_, wt_, sap["bootstrap_B"], seed=sap["seed"] + i)
                o.update(r_fimm=t["rank_biserial_effect"], p=t["p_value"], ci_low=lo, ci_high=hi, status="evaluated",
                         power_at_EB=power_at(r["effect_EB"], len(mut_), len(wt_), sap["alpha_power"]),
                         power_at_discovery=power_at(r["rank_biserial_effect"], len(mut_), len(wt_), sap["alpha_power"]),
                         mde80=stats.mde_rank_biserial(len(mut_), len(wt_), sap["power_target"], sap["alpha_power"]))
        rows.append(o)
    df = pd.DataFrame(rows)
    ev = df["status"] == "evaluated"
    df["q"] = np.nan
    if ev.any():
        df.loc[ev, "q"] = stats.fdr(df.loc[ev, "p"].values, sap["fdr_method"])
    return classify(df, sap)


def classify(df, sap):
    cls, tier = [], []
    for _, r in df.iterrows():
        if r["status"] != "evaluated":
            cls.append(r["status"]); tier.append("not_evaluable"); continue
        a, b = np.sign(r["r_discovery"]), np.sign(r["r_fimm"])
        if not (np.isfinite(r["r_discovery"]) and np.isfinite(r["r_fimm"]) and a != 0 and b != 0):
            cls.append("direction_not_assessable"); tier.append("inconclusive_underpowered"); continue
        conc = a == b
        powered = np.isfinite(r["power_at_EB"]) and r["power_at_EB"] >= sap["power_target"]
        if conc and r["q"] < sap["validation_fdr"]:
            cls.append("validated"); tier.append("replicated")
        elif (not conc) and r["q"] < sap["contradiction_q"]:
            cls.append("contradicted"); tier.append("not_replicated_adequately_powered" if powered else "contradicted_underpowered")
        else:
            base = "concordant_ns" if conc else "discordant_ns"
            cls.append(base + ("_adequately_powered" if powered else "_underpowered"))
            tier.append("not_replicated_adequately_powered" if powered else "inconclusive_underpowered")
    df["classification"], df["tier"] = cls, tier
    return df


def gene_summary(df):
    ev = df[df["status"] == "evaluated"]
    t = df.groupby("gene").agg(frozen=("drug", "size"), mapped=("fimm_compound", lambda s: int((s != "").sum())))
    t["evaluated"] = ev.groupby("gene").size()
    t["concordant"] = ev[np.sign(ev.r_discovery) == np.sign(ev.r_fimm)].groupby("gene").size()
    for k in ("replicated", "not_replicated_adequately_powered", "inconclusive_underpowered"):
        t[k] = df[df.tier == k].groupby("gene").size()
    t = t.fillna(0).astype(int)
    t.loc["TOTAL"] = t.sum()
    return t


def concordance_test(df):
    ev = df[(df.status == "evaluated")]
    ev = ev[(np.sign(ev.r_discovery) != 0) & (np.sign(ev.r_fimm) != 0)]
    k, n = int((np.sign(ev.r_discovery) == np.sign(ev.r_fimm)).sum()), len(ev)
    out = {"concordant": k, "discordant": n - k, "assessable": n, "proportion": (k / n) if n else None,
           "one_sided_binomial_p": float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else None,
           "note": "descriptive/exploratory; pairs share genes and drugs and are not independent; not a confirmatory test"}
    if n:
        ci = binomtest(k, n, 0.5).proportion_ci(confidence_level=0.95, method="wilson")
        out["wilson95_low"], out["wilson95_high"] = float(ci.low), float(ci.high)
    return out


# ------------------------------------------------------------------ commands
def data_file_paths(d):
    return {t: _find(d, t) for t in DATA_TAGS}


def data_manifest(d):
    return {f"File_{t}": {"name": p.name, "size": p.stat().st_size, "sha256": sha256(p)} for t, p in data_file_paths(d).items()}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


def cmd_prepare(a):
    """Builds cohort, drug map, evaluability table and sap.json (v1.1). NO association statistic is computed."""
    stats = import_stats(a.repo)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frozen_p = Path(a.frozen)
    assert sha256(frozen_p) == SAP_TEMPLATE["frozen_candidate_list_sha256_expected"], "frozen list hash differs from the freeze manifest"
    frozen = pd.read_csv(frozen_p)
    ann, mut, dss, clin, lib = load_fimm(a.data)
    if (out / "drug_map.csv").exists():      # keep a reviewed/edited map; delete the file to rebuild it
        dmap = pd.read_csv(out / "drug_map.csv").fillna("")
        print("using existing", out / "drug_map.csv")
    else:
        dmap = build_drug_map(frozen, lib)
        dmap.to_csv(out / "drug_map.csv", index=False)
    assert not (dmap.loc[dmap.beataml_drug == "Nutlin 3a", "fimm_compound"] != "").any(), "SAP v1.1: Nutlin 3a must stay unmapped"
    genes = sorted(frozen["gene"].unique())
    rows = []
    for name, kw in {"primary": {}, "flt3_unknown_as_negative": {"flt3_unknown_as_negative": True},
                     "diagnosis_only": {"diagnosis_only": True}}.items():
        sel, G, Y = build_matrices(ann, mut, dss, clin, genes, **kw)
        cmap = dict(zip(dmap.beataml_drug, dmap.fimm_compound))
        n_ev = 0
        for _, r in frozen.iterrows():            # evaluability only: group sizes. No test is run.
            c = cmap.get(r["drug"], "")
            if not c or c not in Y["sDSS"].columns or r["gene"] not in G.columns:
                continue
            ok = Y["sDSS"][c].notna() & G[r["gene"]].notna()
            n1, n2 = int((ok & (G[r["gene"]] == 1)).sum()), int((ok & (G[r["gene"]] == 0)).sum())
            n_ev += (n1 >= SAP_TEMPLATE["min_group_n"]) and (n2 >= SAP_TEMPLATE["min_group_n"])
        rows.append({"variant": name, "patients": len(sel), "diagnosis": int((sel["Disease status"] == "Diagnosis").sum()),
                     "evaluable_pairs": int(n_ev)})
        if name == "primary":
            sel.to_csv(out / "selected_samples.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "evaluability_by_variant.csv", index=False)
    sap = dict(SAP_TEMPLATE, drug_map_sha256=sha256(out / "drug_map.csv"), code_sha256=sha256(Path(__file__)),
               stats_sha256=sha256(Path(a.repo) / "common" / "stats.py"), frozen_list_file=frozen_p.name,
               data_manifest=data_manifest(a.data))
    (out / "sap.json").write_text(json.dumps(sap, indent=2, sort_keys=True), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("mapped drugs:", int((dmap.fimm_compound != "").sum()), "/", len(dmap))
    print("SAP sha256:", sha256(out / "sap.json"))


def _refuse(msg):
    sys.exit("REFUSED: " + msg)


def cmd_mark_failed(a):
    out = Path(a.out)
    if (out / "RUN_COMPLETED.txt").exists() or not (out / "RUN_STARTED.txt").exists() or (out / "RUN_FAILED.txt").exists():
        _refuse("mark-failed only applies to a started run with no terminal marker")
    (out / "RUN_FAILED.txt").write_text(f"failed_utc={now()}\nreason={a.reason or 'process killed / no terminal marker'}\n", encoding="utf-8")
    print("RUN_FAILED.txt written; a retry needs --deviation")


def cmd_run(a):
    out = Path(a.out)
    sap_p = out / "sap.json"
    if not a.sap_sha256 or sha256(sap_p) != a.sap_sha256:
        _refuse("sap.json hash does not match --sap-sha256")
    sap = load_and_validate_sap(sap_p)
    reg = out / "SAP_REGISTERED.txt"
    if not reg.exists() or not reg.read_text().strip():
        _refuse("SAP_REGISTERED.txt (public commit/DOI of the SAP) is missing")
    started, failed, done = [(out / n).exists() for n in ("RUN_STARTED.txt", "RUN_FAILED.txt", "RUN_COMPLETED.txt")]
    if done:
        _refuse("a completed run exists; re-running is never allowed")
    if started and not failed:
        _refuse("a run was started and has no terminal marker; if it crashed run `mark-failed` first (evidence is kept)")
    attempt = None
    if failed:
        dev = Path(a.deviation) if a.deviation else None
        if not dev or not dev.exists() or not dev.read_text(encoding="utf-8").strip():
            _refuse("previous run FAILED; a technical retry needs --deviation <non-empty dated deviation file>")
        attempt = sorted((out / "failed_attempts").glob("attempt_*")) if (out / "failed_attempts").exists() else []
        adir = out / "failed_attempts" / f"attempt_{len(attempt) + 1:02d}"
        adir.mkdir(parents=True)
    # integrity checks - all BEFORE the start marker, none touches an outcome value
    frozen_p = Path(a.frozen)
    problems = []
    if sha256(out / "drug_map.csv") != sap["drug_map_sha256"]: problems.append("drug_map.csv changed after SAP")
    if sha256(Path(__file__)) != sap["code_sha256"]: problems.append("code changed after SAP")
    if sha256(Path(a.repo) / "common" / "stats.py") != sap["stats_sha256"]: problems.append("stats.py changed after SAP")
    if sha256(frozen_p) != sap["frozen_candidate_list_sha256_expected"]: problems.append("frozen list hash differs")
    if data_manifest(a.data) != sap["data_manifest"]: problems.append("FIMM input files differ from SAP data_manifest")
    if problems:
        if attempt is not None: adir.rmdir()
        _refuse("; ".join(problems))
    if attempt is not None:                    # archive the failed attempt: nothing is deleted
        for p in list(out.iterdir()):
            if p.name in ("sap.json", "SAP_REGISTERED.txt", "drug_map.csv", "selected_samples.csv", "evaluability_by_variant.csv", "failed_attempts"):
                continue
            shutil.move(str(p), str(adir / p.name))
        shutil.copy(dev, adir / ("DEVIATION_" + dev.name))
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / "RUN_STARTED.txt").write_text(f"run_id={run_id}\nstarted_utc={now()}\nsap_sha256={a.sap_sha256}\n"
                                         f"deviation={a.deviation or ''}\n", encoding="utf-8")   # lock BEFORE any computation
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"), logging.StreamHandler()], force=True)
    log = logging.getLogger("fimm")
    try:
        eff = {k: sap[k] for k in ("sap_version", "min_group_n", "validation_fdr", "fdr_method", "contradiction_q", "alpha_power",
                                   "power_target", "bootstrap_B", "seed", "flt3_unknown_policy", "sensitivity_variants")}
        eff.update(run_id=run_id, sap_sha256=a.sap_sha256, effective_sha256=hashlib.sha256(canon(eff).encode()).hexdigest())
        (out / "effective_config.json").write_text(json.dumps(eff, indent=2, sort_keys=True), encoding="utf-8")
        log.info("effective config: %s", canon(eff))
        files = {"code": Path(__file__), "stats.py": Path(a.repo) / "common" / "stats.py", "sap.json": sap_p, "drug_map.csv": out / "drug_map.csv",
                 "frozen_candidate_list": frozen_p}
        manifest = {k: {"name": p.name, "size": p.stat().st_size, "sha256": sha256(p)} for k, p in files.items()}
        manifest.update(data_manifest(a.data))
        (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        env = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (out / "environment.txt").write_text(f"python {sys.version}\n{env}", encoding="utf-8")

        stats = import_stats(a.repo)
        frozen = pd.read_csv(frozen_p)
        dmap = pd.read_csv(out / "drug_map.csv").fillna("")
        ann, mut, dss, clin, lib = load_fimm(a.data)
        genes = sorted(frozen["gene"].unique())
        summary = {}
        # 1) PRIMARY (sDSS) - the only decision-bearing analysis; finished and hashed before any sensitivity variant is touched
        sel, G, Y = build_matrices(ann, mut, dss, clin, genes)
        df = evaluate_pairs(stats, frozen, dmap, G, Y["sDSS"], sap)
        df.to_csv(out / "results_primary.csv", index=False)
        gene_summary(df).to_csv(out / "gene_summary_primary.csv")
        summary["primary"] = {"decision_bearing": True, "patients": len(sel), "tiers": df["tier"].value_counts().to_dict(),
                              "classification": df["classification"].value_counts().to_dict(), "concordance": concordance_test(df)}
        log.info("PRIMARY done: sha256(results_primary.csv)=%s", sha256(out / "results_primary.csv"))
        # 2) sensitivity variants: reported only
        for name in sap["sensitivity_variants"]:
            metric, kw = KNOWN_VARIANTS[name]
            sel, G, Y = build_matrices(ann, mut, dss, clin, genes, **kw)
            d2 = evaluate_pairs(stats, frozen, dmap, G, Y[metric], sap)
            d2["decision_bearing"] = False
            d2.to_csv(out / f"sensitivity_{name}.csv", index=False)
            gene_summary(d2).to_csv(out / f"gene_summary_sensitivity_{name}.csv")
            summary[name] = {"decision_bearing": False, "patients": len(sel), "tiers": d2["tier"].value_counts().to_dict(),
                             "concordance": concordance_test(d2)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        (out / "RUN_COMPLETED.txt").write_text(f"run_id={run_id}\ncompleted_utc={now()}\n"
                                               f"results_primary_sha256={sha256(out / 'results_primary.csv')}\n", encoding="utf-8")
        log.info("COMPLETED")
        print(json.dumps(summary["primary"], indent=2, default=str))
    except BaseException:
        tb = traceback.format_exc()
        (out / "RUN_FAILED.txt").write_text(f"run_id={run_id}\nfailed_utc={now()}\n{tb}", encoding="utf-8")
        log.error("FAILED\n%s", tb)
        sys.exit("RUN FAILED - no partial output is a result. See RUN_FAILED.txt; retry needs a deviation file.")
    finally:                                   # release run.log (Windows cannot move/delete an open file)
        root = logging.getLogger()
        for h in list(root.handlers):
            h.close(); root.removeHandler(h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "run", "mark-failed"])
    ap.add_argument("--repo", help="path to discovery-freeze-validation-beataml (for common/stats.py)")
    ap.add_argument("--data", help="folder with FIMM File_0..File_6")
    ap.add_argument("--frozen", help="frozen_candidate_list.csv")
    ap.add_argument("--out", default="fimm_output")
    ap.add_argument("--sap-sha256", default=None)
    ap.add_argument("--deviation", default=None, help="dated deviation file, required to retry after a FAILED run")
    ap.add_argument("--reason", default=None)
    a = ap.parse_args()
    if a.stage == "mark-failed":
        cmd_mark_failed(a)
    else:
        for k in ("repo", "data", "frozen"):
            if not getattr(a, k):
                ap.error(f"--{k} is required for {a.stage}")
        cmd_prepare(a) if a.stage == "prepare" else cmd_run(a)
