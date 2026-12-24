# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/method_references.py
# ║ FUNCTION  Curated method references of the weaknesses of pipeline_health,
# ║           tabular_generic and fairness: published work on the problem
# ║           each detector looks for, kept apart from harvested papers.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Curated method references, attached to manifest entries as ``method_references``.

Every identifier below was resolved on 2026-12-24 (DOIs through the Crossref
REST API, arXiv ids through the arXiv API) and its title, year and first
author compared with the entry; so were the authors listed before "et al.".
The venue of an arXiv entry is the conference where the paper appeared; the
arXiv API does not confirm it. ``supports`` says what the publication is
about with respect to the weakness; it does not claim that the publication
justifies the threshold a detector uses (those are listed, with their own
provenance, in each manifest's ``THRESHOLD_SOURCES``).

Only pipeline_health, tabular_generic and fairness have references: they are
the domains whose detectors were reviewed and whose evidence
:mod:`lappato_mcb.capture` computes. A weakness without a suitable reference
has none rather than a loosely related one.
"""
from __future__ import annotations

from collections.abc import Iterable

# ******************************************************************************
# ** PUBLICATIONS
# ** authors, year, title, venue and one identifier (doi or arxiv).
# ******************************************************************************

VERIFIED_ON = "2026-12-24"

PUBLICATIONS: dict[str, dict[str, str]] = {
    "kapoor2023": dict(
        authors="Kapoor S, Narayanan A", year="2023",
        title="Leakage and the reproducibility crisis in machine-learning-based science",
        venue="Patterns", doi="10.1016/j.patter.2023.100804"),
    "kapoor2024": dict(
        authors="Kapoor S, Cantrell EM, Peng K, et al.", year="2024",
        title="REFORMS: Consensus-based Recommendations for Machine-learning-based Science",
        venue="Science Advances", doi="10.1126/sciadv.adk3452"),
    "kaufman2012": dict(
        authors="Kaufman S, Rosset S, Perlich C, Stitelman O", year="2012",
        title="Leakage in data mining: Formulation, detection, and avoidance",
        venue="ACM Transactions on Knowledge Discovery from Data", doi="10.1145/2382577.2382579"),
    "vancalster2019": dict(
        authors="Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW", year="2019",
        title="Calibration: the Achilles heel of predictive analytics",
        venue="BMC Medicine", doi="10.1186/s12916-019-1466-7"),
    "guo2017": dict(
        authors="Guo C, Pleiss G, Sun Y, Weinberger KQ", year="2017",
        title="On Calibration of Modern Neural Networks",
        venue="ICML 2017", arxiv="1706.04599"),
    "collins2024": dict(
        authors="Collins GS, Moons KGM, Dhiman P, et al.", year="2024",
        title="TRIPOD+AI statement: updated guidance for reporting clinical prediction models "
              "that use regression or machine learning methods",
        venue="BMJ", doi="10.1136/bmj-2023-078378"),
    "steyerberg2016": dict(
        authors="Steyerberg EW, Harrell FE", year="2016",
        title="Prediction models need appropriate internal, internal-external, and external validation",
        venue="Journal of Clinical Epidemiology", doi="10.1016/j.jclinepi.2015.04.005"),
    "riley2020": dict(
        authors="Riley RD, Ensor J, Snell KIE, et al.", year="2020",
        title="Calculating the sample size required for developing a clinical prediction model",
        venue="BMJ", doi="10.1136/bmj.m441"),
    "saito2015": dict(
        authors="Saito T, Rehmsmeier M", year="2015",
        title="The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating "
              "Binary Classifiers on Imbalanced Datasets",
        venue="PLOS ONE", doi="10.1371/journal.pone.0118432"),
    "brodersen2010": dict(
        authors="Brodersen KH, Ong CS, Stephan KE, Buhmann JM", year="2010",
        title="The Balanced Accuracy and Its Posterior Distribution",
        venue="ICPR 2010", doi="10.1109/ICPR.2010.764"),
    "varma2006": dict(
        authors="Varma S, Simon R", year="2006",
        title="Bias in error estimation when using cross-validation for model selection",
        venue="BMC Bioinformatics", doi="10.1186/1471-2105-7-91"),
    "dietterich1998": dict(
        authors="Dietterich TG", year="1998",
        title="Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms",
        venue="Neural Computation", doi="10.1162/089976698300017197"),
    "bouthillier2021": dict(
        authors="Bouthillier X, Delaunay P, Bronzi M, et al.", year="2021",
        title="Accounting for Variance in Machine Learning Benchmarks",
        venue="MLSys 2021", arxiv="2103.03098"),
    "morenotorres2012": dict(
        authors="Moreno-Torres JG, Raeder T, Alaiz-Rodríguez R, Chawla NV, Herrera F", year="2012",
        title="A unifying view on dataset shift in classification",
        venue="Pattern Recognition", doi="10.1016/j.patcog.2011.06.019"),
    "rabanser2019": dict(
        authors="Rabanser S, Günnemann S, Lipton ZC", year="2019",
        title="Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift",
        venue="NeurIPS 2019", arxiv="1810.11953"),
    "northcutt2021": dict(
        authors="Northcutt CG, Jiang L, Chuang IL", year="2021",
        title="Confident Learning: Estimating Uncertainty in Dataset Labels",
        venue="Journal of Artificial Intelligence Research", doi="10.1613/jair.1.12125"),
    "oakdenrayner2020": dict(
        authors="Oakden-Rayner L, Dunnmon J, Carneiro G, Ré C", year="2020",
        title="Hidden stratification causes clinically meaningful failures in machine learning "
              "for medical imaging",
        venue="ACM CHIL 2020", doi="10.1145/3368555.3384468"),
    "rubin1976": dict(
        authors="Rubin DB", year="1976", title="Inference and missing data",
        venue="Biometrika", doi="10.1093/biomet/63.3.581"),
    "sterne2009": dict(
        authors="Sterne JAC, White IR, Carlin JB, et al.", year="2009",
        title="Multiple imputation for missing data in epidemiological and clinical research: "
              "potential and pitfalls",
        venue="BMJ", doi="10.1136/bmj.b2393"),
    "gama2014": dict(
        authors="Gama J, Žliobaitė I, Bifet A, Pechenizkiy M, Bouchachia A", year="2014",
        title="A survey on concept drift adaptation",
        venue="ACM Computing Surveys", doi="10.1145/2523813"),
    "vickers2006": dict(
        authors="Vickers AJ, Elkin EB", year="2006",
        title="Decision Curve Analysis: A Novel Method for Evaluating Prediction Models",
        venue="Medical Decision Making", doi="10.1177/0272989X06295361"),
    "strobl2007": dict(
        authors="Strobl C, Boulesteix AL, Zeileis A, Hothorn T", year="2007",
        title="Bias in random forest variable importance measures: Illustrations, sources and a solution",
        venue="BMC Bioinformatics", doi="10.1186/1471-2105-8-25"),
    "hardt2016": dict(
        authors="Hardt M, Price E, Srebro N", year="2016",
        title="Equality of Opportunity in Supervised Learning",
        venue="NeurIPS 2016", arxiv="1610.02413"),
    "pleiss2017": dict(
        authors="Pleiss G, Raghavan M, Wu F, Kleinberg J, Weinberger KQ", year="2017",
        title="On Fairness and Calibration", venue="NeurIPS 2017", arxiv="1709.02012"),
    "kearns2018": dict(
        authors="Kearns M, Neel S, Roth A, Wu ZS", year="2018",
        title="Preventing Fairness Gerrymandering: Auditing and Learning for Subgroup Fairness",
        venue="ICML 2018", arxiv="1711.05144"),
    "mitchell2019": dict(
        authors="Mitchell M, Wu S, Zaldivar A, et al.", year="2019",
        title="Model Cards for Model Reporting", venue="ACM FAT* 2019",
        doi="10.1145/3287560.3287596"),
}

# ******************************************************************************
# ** WEAKNESS -> REFERENCES
# ** (domain, weakness id) -> [(publication key, what it supports)].
# ******************************************************************************

_SAMPLE_SIZE = ("riley2020", "sample-size criteria for developing a prediction model, which grow "
                "as the number of outcome events falls")
_HIDDEN_STRATA = ("oakdenrayner2020", "errors concentrated in subgroups that aggregate metrics hide "
                  "(hidden stratification), and how to look for them")
_CALIBRATION = ("vancalster2019", "why calibration matters for risk predictions, its levels, and "
                "how to assess it (calibration curves rather than one summary number)")
_RELIABILITY = ("guo2017", "reliability diagrams and expected calibration error; over-confidence "
                "of modern networks and temperature scaling")
_LEAKAGE = ("kapoor2023", "taxonomy of data leakage in ML-based science, duplicates across "
            "training and test sets and preprocessing on both included")
_IMBALANCE = ("saito2015", "on imbalanced data the precision-recall curve is more informative "
              "than the ROC curve")
_SELECTION_BIAS = ("varma2006", "choosing a model or setting on the data that also estimates its "
                   "performance biases the estimate upwards; nested cross-validation")
_SHIFT_TYPES = ("morenotorres2012", "definitions of covariate, prior-probability and concept shift")

REFERENCES: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("pipeline_health", "small_minority_class"): [_SAMPLE_SIZE],
    ("pipeline_health", "high_cross_seed_variance"): [
        ("bouthillier2021", "sources of variance in ML benchmarks (data splits, initialisation, "
         "hyper-parameter search) and how many runs a comparison needs")],
    ("pipeline_health", "single_split_used"): [
        ("bouthillier2021", "a single split or seed leaves the variance of the result unmeasured"),
        ("dietterich1998", "statistical tests for comparing classifiers and the error rates of "
         "tests based on resampled splits")],
    ("pipeline_health", "acc_BAC_gap_high"): [
        ("brodersen2010", "balanced accuracy as the measure to report when classes are "
         "imbalanced, and its posterior distribution")],
    ("pipeline_health", "severe_class_imbalance"): [_IMBALANCE],
    ("pipeline_health", "feature_importance_concentration"): [
        ("strobl2007", "random-forest importance measures are biased towards some kinds of "
         "predictors; conditional alternatives")],
    ("pipeline_health", "small_cohort_size"): [_SAMPLE_SIZE],
    ("pipeline_health", "external_test_calibration_drop"): [
        ("steyerberg2016", "internal, internal-external and external validation of prediction "
         "models, and why performance usually falls outside the development data"),
        ("collins2024", "reporting guideline for prediction models, evaluation on external data "
         "included")],
    ("pipeline_health", "train_test_overlap_detected"): [
        _LEAKAGE,
        ("kaufman2012", "formal definition of leakage and ways to detect and avoid it")],
    ("pipeline_health", "label_noise_detected"): [
        ("northcutt2021", "confident learning: estimating which labels are wrong from predicted "
         "probabilities")],
    ("pipeline_health", "prediction_confidence_collapsed"): [_RELIABILITY],
    ("pipeline_health", "train_eval_prevalence_shift"): [_SHIFT_TYPES],
    ("pipeline_health", "hyperparameter_overfit_to_validation"): [_SELECTION_BIAS],
    ("pipeline_health", "threshold_picked_on_test_set"): [_SELECTION_BIAS],
    ("pipeline_health", "subgroup_disparity"): [_HIDDEN_STRATA],
    ("pipeline_health", "calibration_bin_gap"): [_RELIABILITY, _CALIBRATION],
    ("pipeline_health", "decision_threshold_suboptimal"): [
        ("vickers2006", "decision curve analysis: the net benefit of a model across decision "
         "thresholds")],
    ("pipeline_health", "failure_clustering"): [_HIDDEN_STRATA],
    ("pipeline_health", "cross_cycle_drift"): [
        ("gama2014", "survey of concept-drift detection and adaptation for models in use")],
    ("pipeline_health", "underpowered_cohort"): [_SAMPLE_SIZE],
    ("tabular_generic", "probability_calibration"): [_CALIBRATION, _RELIABILITY],
    ("tabular_generic", "class_imbalance"): [_IMBALANCE],
    ("tabular_generic", "feature_drift"): [
        ("rabanser2019", "empirical comparison of two-sample tests and dimensionality reductions "
         "for detecting dataset shift"),
        _SHIFT_TYPES],
    ("tabular_generic", "leakage_audit_missing"): [
        _LEAKAGE,
        ("kapoor2024", "REFORMS checklist for ML-based science, with items on leakage and on "
         "the separation of training and evaluation data")],
    ("tabular_generic", "missingness_audit_missing"): [
        ("rubin1976", "missingness mechanisms (missing completely at random, at random, not at "
         "random) and when they can be ignored"),
        ("sterne2009", "multiple imputation in clinical research and the pitfalls of its use")],
    ("fairness", "subgroup_performance_gap"): [_HIDDEN_STRATA],
    ("fairness", "equal_opportunity_gap"): [
        ("hardt2016", "definition of equal opportunity: equal true positive rates across "
         "protected groups")],
    ("fairness", "subgroup_calibration_gap"): [
        ("pleiss2017", "calibration within groups and its tension with equalised error rates")],
    ("fairness", "sensitive_attribute_policy_missing"): [
        ("mitchell2019", "model cards: reporting intended use and performance across groups, "
         "including demographic ones")],
    ("fairness", "intersectional_audit_missing"): [
        ("kearns2018", "subgroup fairness over combinations of protected attributes, and its "
         "auditing")],
}

# ******************************************************************************
# ** ATTACH
# ******************************************************************************


def references_for(domain: str, weakness_id: str) -> list[dict[str, str]]:
    """Method references of one weakness, each a publication plus ``supports``."""
    return [
        {**PUBLICATIONS[key], "supports": supports, "verified_on": VERIFIED_ON}
        for key, supports in REFERENCES.get((domain, weakness_id), ())
    ]


def attach(domain: str, manifest: Iterable[dict]) -> None:
    """Set ``method_references`` on every entry of ``manifest`` that has some."""
    for weakness in manifest:
        found = references_for(domain, weakness["id"])
        if found:
            weakness["method_references"] = found


__all__ = ["PUBLICATIONS", "REFERENCES", "VERIFIED_ON", "attach", "references_for"]
