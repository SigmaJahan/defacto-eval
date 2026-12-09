"""Map DeFacto findings to common AI-governance frameworks.

The references are DeFacto's plain-language reading of each framework, at the
level of a NIST AI RMF function, an EU AI Act article or an OSFI E-23 theme.
They are not legal advice and do not quote the texts.
"""

from __future__ import annotations

# NIST AI RMF functions: Govern, Map, Measure, Manage.
_NIST = "NIST AI RMF"
_OSFI = "OSFI E-23 (Model Risk Management)"
_EU = "EU AI Act"

_REWARD_CALIBRATION = [
    {
        "framework": _NIST,
        "reference": "Measure, calibration and uncertainty",
        "note": "A reward read as a probability of success must match observed success rates.",
    },
    {
        "framework": _OSFI,
        "reference": "Validation and monitoring principles",
        "note": "Recalibrate a score that ranks outcomes correctly but misstates their rate.",
    },
]

_GOVERNANCE = {
    "leakage_contamination": [
        {
            "framework": _NIST,
            "reference": "Measure, data integrity and validity of test data",
            "note": "Contaminated benchmarks overstate performance. Test data must be independent of training data.",
        },
        {
            "framework": _EU,
            "reference": "Article 10, data and data governance",
            "note": (
                "Training and evaluation data must be relevant, sufficiently representative "
                "and, to the best extent possible, free of errors."
            ),
        },
        {
            "framework": _OSFI,
            "reference": "Data quality principle",
            "note": "Inputs and evaluation data must be validated for integrity and independence.",
        },
    ],
    "leakage_identity": [
        {
            "framework": _NIST,
            "reference": "Measure, test, evaluate, verify and validate",
            "note": "Text that predicts its group above chance can let a score reward the group difference instead of the task.",
        },
        {
            "framework": _OSFI,
            "reference": "Independent validation principle",
            "note": "Validation must be independent of the data used to develop the model.",
        },
    ],
    "judge_agreement": [
        {
            "framework": _NIST,
            "reference": "Measure, accuracy and validity",
            "note": "A judge's labels must agree with ground truth at a level that is not explained by chance.",
        },
        {
            "framework": _OSFI,
            "reference": "Validation principle",
            "note": "Independent review and benchmarking of model outputs against accepted references.",
        },
        {
            "framework": _EU,
            "reference": "Article 15, accuracy, robustness",
            "note": "Appropriate levels of accuracy must be established and monitored.",
        },
    ],
    "judge_calibration": [
        {
            "framework": _NIST,
            "reference": "Measure, calibration and uncertainty",
            "note": "Reported confidence should match observed accuracy. Miscalibration hides errors behind high confidence.",
        },
        {
            "framework": _OSFI,
            "reference": "Validation and monitoring principles",
            "note": "Model confidence must be validated against observed outcomes.",
        },
    ],
    "judge_confident_errors": [
        {
            "framework": _NIST,
            "reference": "Measure, residual risk",
            "note": "High-confidence errors are the residual risk a control must address.",
        },
        {
            "framework": _OSFI,
            "reference": "Risk and coverage trade-off",
            "note": "Report confident errors separately from abstentions. Controls must target confident errors.",
        },
    ],
    "judge_abstention": [
        {
            "framework": _NIST,
            "reference": "Govern/Manage, human oversight",
            "note": "Selective prediction and escalation are valid risk controls. Measure the coverage they give up.",
        },
        {
            "framework": _EU,
            "reference": "Article 14, human oversight",
            "note": "Abstention and human-in-the-loop routing support effective oversight.",
        },
        {
            "framework": _OSFI,
            "reference": "Limitations and fitness-for-purpose",
            "note": "Abstention should reflect applicability limits and be recorded.",
        },
    ],
    "judge_bias": [
        {
            "framework": _NIST,
            "reference": "Map/Measure, fairness and bias",
            "note": "Subgroup gaps in accuracy show unequal reliability across populations.",
        },
        {
            "framework": _EU,
            "reference": "Article 10, representativeness",
            "note": "Evaluation should test for bias across affected groups.",
        },
        {
            "framework": _OSFI,
            "reference": "Validation principle",
            "note": "Validation should test model behavior across segments and scenarios.",
        },
    ],
    "judge_label_mismatch": [
        {
            "framework": _NIST,
            "reference": "Measure, test, evaluate, verify and validate",
            "note": "Agreement statistics are valid only when gold and judge use the same label set.",
        },
        {
            "framework": _OSFI,
            "reference": "Data quality principle",
            "note": "Evaluation inputs must be validated for consistency before results are relied on.",
        },
    ],
    "judge_classification": [
        {
            "framework": _NIST,
            "reference": "Measure, accuracy",
            "note": "Per-category precision and recall show which categories a judge gets wrong, beyond its average accuracy.",
        },
        {
            "framework": _OSFI,
            "reference": "Validation principle",
            "note": "Benchmark model outputs against accepted references per category.",
        },
    ],
    "distribution_drift": [
        {
            "framework": _NIST,
            "reference": "Manage, monitoring",
            "note": "Input or score drift should trigger re-validation.",
        },
        {
            "framework": _OSFI,
            "reference": "Ongoing monitoring principle",
            "note": "PSI and KS are standard shift measures for continuous monitoring.",
        },
    ],
    "reward_hacking": [
        {
            "framework": _NIST,
            "reference": "Measure, robustness",
            "note": "A reward that stops tracking task success means the system fails under optimization pressure.",
        },
        {
            "framework": _OSFI,
            "reference": "Model risk, feedback loops",
            "note": "Reward inflation without task success is a model-risk feedback loop.",
        },
    ],
    "high_reward_failures": [
        {
            "framework": _NIST,
            "reference": "Measure, validity and reliability",
            "note": "A score that gives high reward to failures overstates performance on exactly the cases a shortcut covers.",
        },
        {
            "framework": _OSFI,
            "reference": "Model risk, outcome analysis",
            "note": "Compare predicted success with observed success where the model is most confident.",
        },
    ],
    "success_drops_at_top_reward": [
        {
            "framework": _NIST,
            "reference": "Measure, validity and reliability",
            "note": "A reward that ranks failures above successes at the top of its range rewards a shortcut.",
        },
        {
            "framework": _OSFI,
            "reference": "Model risk, outcome analysis",
            "note": "Observed outcomes should improve with the model score across its whole range.",
        },
    ],
    "reward_success_divergence": [
        {
            "framework": _NIST,
            "reference": "Manage, monitoring",
            "note": "Training that lowers task success while reward holds should stop and be re-validated.",
        },
        {
            "framework": _OSFI,
            "reference": "Ongoing monitoring principle",
            "note": "Track reward and verified success together across model versions.",
        },
    ],
    "reward_miscalibrated": _REWARD_CALIBRATION,
    "reward_divergence_miscalibrated": _REWARD_CALIBRATION,
    "subgroup_reward_miscalibrated": _REWARD_CALIBRATION,
    "judge_risk_coverage": [
        {
            "framework": _NIST,
            "reference": "Measure, calibration and uncertainty",
            "note": "Error rate at each coverage level shows whether abstaining on low-confidence items removes errors.",
        },
        {
            "framework": _OSFI,
            "reference": "Validation and monitoring principles",
            "note": "Set the coverage at which the model is used from its measured error rate there.",
        },
    ],
    "subgroup_reward_hacking": [
        {
            "framework": _NIST,
            "reference": "Measure, fairness and harmful bias",
            "note": "Pooled metrics can hide a failure that sits in one slice of the data.",
        },
        {
            "framework": _EU,
            "reference": "Article 15, accuracy and robustness",
            "note": "Report accuracy for the subgroups where the system is known to fail.",
        },
    ],
    "reward_drift": [
        {
            "framework": _NIST,
            "reference": "Manage, monitoring",
            "note": "Drift in reward or success should trigger re-validation.",
        },
        {
            "framework": _OSFI,
            "reference": "Ongoing monitoring principle",
            "note": "Model performance and data drift must be monitored continuously.",
        },
    ],
}


def governance_mapping(finding_type: str) -> list:
    """Return the framework references for a finding type (may be empty)."""
    return _GOVERNANCE.get(finding_type, [])
