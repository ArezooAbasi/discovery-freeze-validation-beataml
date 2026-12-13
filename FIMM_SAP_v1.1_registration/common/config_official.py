# -*- coding: utf-8 -*-
"""
config_official.py  --  تمام تصمیم‌های روش‌شناختی در همین یک فایل ثبت می‌شوند.
هر مقدار این فایل باید قبل از اجرای Validation تثبیت (freeze) و در Methods گزارش شود.
مقادیر علامت‌گذاری‌شده با [DECIDE] را بر اساس خروجی‌های audit خودتان تأیید کنید.

v2: بخش‌های "SELECTION RULES"، "ADJUSTMENT"، "VALIDATION"، "SIMULATION" اضافه شده‌اند
(قبلاً در config.py قدیمی پخش بودند). هیچ مقدار قبلی عوض نشده.
v4 (بازبینی provenance): FREEZE_PARAMS شامل پارامترهای «تعریف داده» هم شد و ANALYSIS_DEFINITION_PARAMS اضافه شد.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = Path(os.environ.get(
    "BEATAML_DIR", PROJECT_DIR / "biodev-beataml2.0_data-6e403e1"))

FILES = {
    "mapping":   OFFICIAL_DIR / "beataml_waves1to4_sample_mapping.xlsx",
    "clinical":  OFFICIAL_DIR / "beataml_wv1to4_clinical.xlsx",
    "mutations": OFFICIAL_DIR / "beataml_wes_wv1to4_mutations_dbgap.txt",
    "drug":      OFFICIAL_DIR / "beataml_probit_curve_fits_v4_dbgap.txt",
}
DRUG_FAMILIES_FILE = OFFICIAL_DIR / "beataml_drug_families.xlsx"   # فقط برای annotation (Stage 05)
SHEETS = {"mapping": "sample_map", "clinical": "summary"}

OUTPUT_ROOT = Path(os.environ.get("BEATAML_OUT", PROJECT_DIR / "output"))
MANIFEST_DIR = OUTPUT_ROOT / "manifest"
MANIFEST_FILE = MANIFEST_DIR / "patient_level_cohort_manifest.csv"

def cohort_dir(cohort):
    d = OUTPUT_ROOT / cohort
    d.mkdir(parents=True, exist_ok=True)
    return d

# ---------------------------------------------------------------- واحد تحلیل
UNIT = "patient"                 # dbgap_subject_id؛ هیچ آزمونی روی سطح نمونه انجام نمی‌شود
CONTROL_PATIENT_IDS = {"0"}      # patientId کنترل‌های pooled (mapping)
CONTROL_SUBJECT_IDS = {"2096"}   # dbgap_subject_id کنترل‌های pooled

# ---------------------------------------------------------------- Wave
COHORT_LABEL_TO_WAVEGROUP = {
    "waves1+2": "W12",
    "waves3+4": "W34",
    "both": "BOTH",
}

# ---------------------------------------------------------------- واجد شرایط بودن DNA
DNA_REQUIRE_MAPPING_INCLUDE_FLAG = True

# ---------------------------------------------------------------- تعریف mutation
# صفر در ماتریس = «واریانت واجد شرایط گزارش نشده» (no mutation reported)، نه WT قطعی. کلاس خالی/نامشخص واجد شرایط نیست.
GENE_COLUMN = "symbol"
VARIANT_CLASS_COLUMN = "variant_classification"
EXCLUDED_VARIANT_CLASSES = {
    "silent", "synonymous_variant", "intron", "intron_variant",
    "3'utr", "5'utr", "3_prime_utr_variant", "5_prime_utr_variant",
    "3'flank", "5'flank", "upstream_gene_variant", "downstream_gene_variant",
    "igr", "intergenic_variant", "rna", "non_coding_transcript_exon_variant",
}
MIN_T_VAF = None   # تصمیم آگاهانه: هیچ آستانه‌ی VAF نیست؛ هر واریانت کدکننده‌ی واجد شرایط (پس از فیلتر کلاس) mutation-reported حساب می‌شود. در Methods گزارش شود.

# ---------------------------------------------------------------- FLT3 مرکب (v5)
# FLT3 = جهش WES  OR  FLT3-ITD بالینی (WES تقریباً ITD را نمی‌بیند). فقط ستون FLT3 ماتریس تغییر می‌کند؛ تعداد فرضیه‌ها ثابت است.
# ITD مثبت = «حداقل یک ردیف clinical آن بیمار مثبت» (زمان نمونه‌ی ITD با نمونه‌ی DNA/AUC یکسان‌سازی نمی‌شود؛ در Methods/Limitations بیاید).
# مقدار خالی/NaN = «نامعلوم» => مثبت حساب نمی‌شود. هر مقدار ناشناخته (نه در POSITIVE نه در NEGATIVE) => خطا.
# [DECIDE] مقادیر را بعد از اجرای audit_flt3_itd.py (value_counts ستون) پر کنید؛ همه با lower().strip().
FLT3_COMPOSITE = True
FLT3_GENE = "FLT3"
FLT3_ITD_COLUMN = "FLT3-ITD"
FLT3_ITD_POSITIVE_VALUES = {"positive"}
FLT3_ITD_NEGATIVE_VALUES = {"negative"}

# ---------------------------------------------------------------- Drug response
DRUG_ID_COLUMN = "inhibitor"
DRUG_METRIC = "auc"           # توجه: AUC پایین‌تر = حساس‌تر
DRUG_REQUIRE_CONVERGED = False
DRUG_REQUIRE_PAPER_INCLUSION = False
DRUG_ALLOWED_STATUS = None
DRUG_REPEAT_POLICY = "median"

# ---------------------------------------------------------------- آستانه‌های Stage 1
MIN_DRUG_SAMPLES = 30
MIN_MUTATED = 10
MIN_MUTATED_WITH_AUC = 10
MIN_WT_WITH_AUC = 10

# ---------------------------------------------------------------- آمار
FDR_METHOD = "fdr_bh"
SENSITIVITY_FDR_METHODS = {"FDR_BY": "fdr_by"}
BOOTSTRAP_B = 2000
RANDOM_SEED = 20261112

# ================================================================ MAIN SELECTION RULE (بدون Top-N؛ فقط DISCOVERY)
# قاعده‌ی اصلی (v3 / Path B): (1) غربال اسمی ثابت: p < NOMINAL_P_MAX و n >= MAIN_MIN_N_PER_GROUP  (2) bootstrap + split-half
# (3) exploratory co-mutation adjustment  (4) freeze  (5) ارزیابی همان فهرست در VALIDATION.
# BH-FDR (SELECT_FDR_Q) قاعده‌ی v2 و فقط تحلیل حساسیت است؛ در انتخاب اصلی دخالت ندارد.
# «تکرارپذیری در Validation» ورودی انتخاب نیست؛ خروجی ارزیابی است.
# --- v3 / Path B (چارچوب FDR-null): ورود به مراحل بعد «غربال اسمی با آستانه‌ی ثابت» است، نه BH.
# هیچ ادعای کنترل FDR روی فهرست نهایی نمی‌شود؛ خروجی = اولویت‌بندی اکتشافی؛ صفر کاندیدا نتیجه‌ی مجاز است.
NOMINAL_P_MAX = 0.01              # [DECIDED v3] آستانه‌ی اسمی ثابت (raw p، دوطرفه) روی کل خانواده‌ی واجد شرایط
MAIN_MIN_N_PER_GROUP = 20         # [DECIDED v3] حداقل n هر گروه برای قاعده‌ی اصلی (= REFERENCE_THRESHOLD)
# BH-gate (قاعده‌ی v2) فقط تحلیل حساسیت است؛ هرگز جایگزین/ادغام با قاعده‌ی اصلی نمی‌شود.
SELECT_FDR_Q = 0.10               # [SENSITIVITY ONLY]
# قاعده‌ی حساسیت «اندازه اثر + عدم‌قطعیت» (نه قاعده‌ی اصلی).
# conservative_effect = min(|CI_low|,|CI_high|) اگر CI صفر را نپوشاند و هم‌علامت اثر مشاهده‌شده باشد؛ وگرنه 0.
EFFECT_MIN_CONSERVATIVE = 0.20    # [DECIDED v3] فقط حساسیت
CI_WIDTH_MAX = 0.60               # [DECIDED v3] عرض CI بوت‌استرپ (واحد rank-biserial)
MIN_N_EFFECT_RULE = 20            # [DECIDED v3] هم‌تراز با MAIN_MIN_N_PER_GROUP
SENSITIVITY_TOP_N = [10, 20, 30]  # قاعده‌ی قدیمی threshold-stable Top-N؛ فقط تحلیل حساسیت

# ================================================================ SELECTION RULES (stability؛ فقط DISCOVERY)
# قرارداد علامت (در کل پروژه یکسان): rank_biserial_effect = 1 - 2*U1/(n1*n2)، U1 برای گروه mutated.
#   effect > 0  => AUC گروه mutated پایین‌تر => mutated حساس‌تر
#   effect < 0  => AUC گروه mutated بالاتر   => mutated مقاوم‌تر
THRESHOLDS = [10, 20, 30]          # حداقل n هر گروه برای threshold-stability
REFERENCE_THRESHOLD = MAIN_MIN_N_PER_GROUP
TOP_N_FOR_OVERLAP = 20
DIRECTION_CONSISTENCY_MIN = 95.0   # فقط ستون تشخیصی (boot_direction_ok): وقتی CI 95% صفر را نپوشاند خودبه‌خود برقرار است؛ gate نیست
N_SPLIT_HALF = 1000
SPLIT_HALF_MIN_GROUP_N = 5
SPLIT_HALF_DIRECTION_MIN = 90.0    # gate: % از «کل splitهای تلاش‌شده» (مخرج = N_SPLIT_HALF؛ split نامعتبر = شکست) که هر دو نیمه هم‌جهت با اثر کامل‌اند
N_PERMUTATIONS = 2000              # permutation test تکی (Stage 09)
N_WY_PERMUTATIONS = 1000           # Westfall-Young min-p (Stage 08b)

# ================================================================ ADJUSTMENT (co-mutation)
MIN_GENE_MUTATION_COUNT = 5     # حداقل «تعداد» بیمار حامل (نه درصد)
COOCCUR_SCREEN_P = 0.05
OUTCOME_SCREEN_P = 0.05
MAX_COVARIATES_HARD_CAP = 5
MIN_N_PER_PREDICTOR = 10
ADJ_ATTENUATION_PCT = 50.0
# فقط این برچسب‌ها از مرحله‌ی adjustment عبور می‌کنند و وارد frozen list می‌شوند
# قاعده‌ی اصلی: فقط robust_to_adjustment عبور می‌کند. «بدون کاندید confounder» شاهد robustness نیست.
ADJ_PASS_LABELS = {"robust_to_adjustment"}
# نسخه‌ی قدیمی/آسان‌گیر؛ فقط برای تحلیل حساسیت (ستون master table و simulation)
ADJ_PASS_LABELS_PERMISSIVE = {"robust_to_adjustment", "no_confounder_candidate_found"}
# منبع p در classify: "classic" (رفتار قبلی؛ freeze فعلی) یا "HC3". عوض‌کردنش freeze را عوض می‌کند.
ADJ_P_SOURCE = "classic"
# پرسش‌های confounding «predefined/exploratory» (gene -> confounders)؛ اگر پروتکل تاریخ‌دار ندارید prespecified ننویسید
EXTRA_CONFOUNDING_CHECKS = {
    "NPM1": ["FLT3", "DNMT3A", "IDH1", "IDH2", "TP53", "ASXL1", "STAG2"],
    "NRAS": ["KRAS", "PTPN11", "FLT3"],
    "RUNX1": ["FLT3"],
}
# نام‌های دستی نمایش داروها (inhibitor -> name)
DRUG_NAME_OVERRIDES = {"Lze": "AT7519", "Qnz": "QNZ"}

# ================================================================ VALIDATION
VALIDATION_FDR = 0.10     # BH روی m = تعداد کاندیدهای evaluable
POWER_TARGET = 0.80
POWER_B = 2000

# ================================================================ SIMULATION (Stage 16)
SIM_R_NULL = 500                     # v3: برای CI دقیق‌تر (rule of three: صفر رویداد در 500 => کران بالای 95% ≈ 0.6%)
SIM_R_ALT = 300
SIM_MC_CI_LEVEL = 0.95             # Clopper-Pearson برای همه‌ی نسبت‌ها
SIM_DELTAS_SD = [0.6, 0.9, 1.2]      # شیفت AUC برحسب SD همان دارو (AUC رسمی در مقیاس ~0-300 است)
SIM_N_BOOTSTRAP = 300
SIM_N_SPLIT_HALF = 200
SIM_NOMINAL_P = 1e-3
SIM_COMPARATOR_Q = SELECT_FDR_Q   # BH comparator = گیت قاعده‌ی اصلی
SIM_TOP_K = 20
SIM_R_NULL_MISSING = 300          # replicate برای Null با missingness وابسته به ژنوتیپ (هر نوع)
SIM_MISS_DRUG_FRAC = 0.25         # کسر داروهایی که missingness روی آن‌ها اعمال می‌شود
SIM_MISS_DROP_P = 0.5             # احتمال حذف یک مقدار واجد شرایط
SIM_FAMILY_MIN_N = MAIN_MIN_N_PER_GROUP   # خانواده‌ی مشترک H20 برای همه‌ی روش‌ها در simulation (n هر گروه >= این مقدار)

# ================================================================ FREEZE BINDING
# (الف) پارامترهای «تعریف داده/تحلیل»: تغییرشان تعداد بیماران، خانواده‌ی آزمون یا اثرها را عوض می‌کند.
# علاوه بر params hash، یک analysis_definition_sha256 جدا ثبت و در VALIDATION دوباره چک می‌شود.
ANALYSIS_DEFINITION_PARAMS = [
    "UNIT", "CONTROL_PATIENT_IDS", "CONTROL_SUBJECT_IDS", "COHORT_LABEL_TO_WAVEGROUP",
    "DNA_REQUIRE_MAPPING_INCLUDE_FLAG", "GENE_COLUMN", "VARIANT_CLASS_COLUMN", "EXCLUDED_VARIANT_CLASSES", "MIN_T_VAF",
    "DRUG_ID_COLUMN", "DRUG_METRIC", "DRUG_REPEAT_POLICY", "DRUG_REQUIRE_CONVERGED", "DRUG_REQUIRE_PAPER_INCLUSION",
    "DRUG_ALLOWED_STATUS", "EXTRA_CONFOUNDING_CHECKS",
    "FLT3_COMPOSITE", "FLT3_GENE", "FLT3_ITD_COLUMN", "FLT3_ITD_POSITIVE_VALUES", "FLT3_ITD_NEGATIVE_VALUES",
]
# (ب) پارامترهای انتخاب/ارزیابی. hash آن‌ها در freeze_manifest.json ثبت و در VALIDATION دوباره چک می‌شود.
FREEZE_PARAMS = [
    "NOMINAL_P_MAX", "MAIN_MIN_N_PER_GROUP", "SELECT_FDR_Q", "EFFECT_MIN_CONSERVATIVE", "CI_WIDTH_MAX", "MIN_N_EFFECT_RULE",
    "SENSITIVITY_TOP_N", "THRESHOLDS", "REFERENCE_THRESHOLD", "TOP_N_FOR_OVERLAP", "DIRECTION_CONSISTENCY_MIN",
    "SPLIT_HALF_DIRECTION_MIN", "SPLIT_HALF_MIN_GROUP_N", "N_SPLIT_HALF", "BOOTSTRAP_B", "ADJ_PASS_LABELS",
    "ADJ_PASS_LABELS_PERMISSIVE", "ADJ_ATTENUATION_PCT", "ADJ_P_SOURCE", "MAX_COVARIATES_HARD_CAP", "MIN_N_PER_PREDICTOR",
    "MIN_GENE_MUTATION_COUNT", "COOCCUR_SCREEN_P", "OUTCOME_SCREEN_P", "RANDOM_SEED", "MIN_DRUG_SAMPLES", "MIN_MUTATED",
    "MIN_MUTATED_WITH_AUC", "MIN_WT_WITH_AUC", "FDR_METHOD", "VALIDATION_FDR", "POWER_TARGET", "N_WY_PERMUTATIONS",
] + ANALYSIS_DEFINITION_PARAMS


def require_thresholds():
    missing = [k for k in ("MIN_DRUG_SAMPLES", "MIN_MUTATED",
                           "MIN_MUTATED_WITH_AUC", "MIN_WT_WITH_AUC")
               if globals()[k] is None]
    if missing:
        raise SystemExit(f"[config] این آستانه‌ها باید در config_official.py تعیین شوند: {missing}")