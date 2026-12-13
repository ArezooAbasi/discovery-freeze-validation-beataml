# SAP amendment v1.1 (pre-run; date: 2026-12-13; no FIMM association statistic had been computed)

Scope: external, one-shot evaluation of the frozen BeatAML main list (139 pairs, SHA-256 80a4fff8eaff11155b2b606ccca1239d1915506bf801c2a43fbc3ae34ee0fc24) in the FIMM AML cohort.
**The frozen list is unchanged. No pair was added, dropped or re-ranked.**

| # | Change | Type | Effect on results |
|---|--------|------|-------------------|
| 1 | All analysis parameters are read only from `sap.json` (`load_and_validate_sap`); `evaluate_pairs`/`classify` have no defaults. Found: v1.0 `cmd_run` loaded sap.json but the analysis functions used a hard-coded dict. | Implementation fix | None (values identical) |
| 2 | `fdr_method` (fdr_bh), `flt3_unknown_policy` (exclude) written explicitly (unchanged). **Contradiction criterion changed from unadjusted p<0.05 to BH q<0.10** (`contradiction_q`), same family and threshold as `validated`, because an unadjusted 0.05 threshold across multiple primary tests does not control multiplicity. Decided before any FIMM statistic was computed. | Criterion change (pre-run) | Fewer pairs can be labelled `contradicted`; more fall into `discordant_ns` (split by power) |
| 3 | `data_manifest`: name, size, SHA-256 of FIMM File_0, 1.1, 2, 3.2, 6 (the files that enter the analysis) | Added | None |
| 4 | **Harmonisation correction:** BeatAML "Nutlin 3a" is not mapped to FIMM "Nutlin-3". Nutlin-3 is the racemate; 3a is the active enantiomer. | Drug-matching criterion | Evaluable pairs 87 -> 86 as a *consequence* (not a manual pair deletion) |
| 5 | One-shot protocol: RUN_STARTED before computation; RUN_COMPLETED => no re-run ever; RUN_FAILED => retry only with a dated deviation file, new run id, failed evidence archived | Procedure | None |
| 6 | Concordance test reported as descriptive only: k/n, Wilson 95% CI, one-sided binomial p; pairs share genes/drugs (not independent) | Reporting | None |

Unchanged and fixed before the run: primary outcome sDSS; two-sided Mann-Whitney, rank-biserial effect; min group n = 10;
validated = concordant and q < 0.10; contradicted = discordant and q < 0.10 (BH over all evaluated primary pairs, one family);
power = normal approximation at |effect_EB| (target 0.80), alpha 0.05; bootstrap B = 2000, seed 20261112.
Sensitivity variants (dss, flt3_unknown_as_negative, diagnosis_only) are reported only and never alter classification.

Rationale (stated before seeing results): both claims use the same multiplicity-controlled criterion, so no asymmetry between validation and contradiction remains.

Methods/limitations text to carry into the manuscript: power for FIMM uses a normal approximation, whereas BeatAML used resampling; both use the
rank-biserial effect on the same -1..1 scale, but the approximation ignores ties and distribution shape.
