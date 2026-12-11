"""judgekit: calibrate, monitor, and refuse to ship miscalibrated LLM judges."""

from judgekit.agreement import cohens_kappa, fleiss_kappa, krippendorff_alpha
from judgekit.bias import BiasReport, format_sensitivity, position_bias, verbosity_bias
from judgekit.calibration import (
    BetaCalibrator,
    Calibrator,
    ConfidenceInterval,
    HistogramBinCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    bootstrap_ci,
    expected_calibration_error,
    select_calibrator,
)
from judgekit.drift import DriftMonitor, DriftStatus, kl_divergence, ks_test, psi, wasserstein
from judgekit.exceptions import JudgekitError
from judgekit.harness import CalibrationStaleError, EvalResult, JudgeHarness
from judgekit.judge import CalibrationSet, Judge, JudgeOutput, LabeledExample
from judgekit.pairwise import (
    PairwiseHarness,
    PairwiseJudge,
    PairwiseOutcome,
    PairwiseResult,
    PairwiseVerdict,
)
from judgekit.pass_rate import (
    CorrectedPassRate,
    JudgeTooWeakError,
    corrected_pass_rate,
    rogan_gladen,
)
from judgekit.persistence import StateFormatError, StateMetadata, load_harness, load_metadata
from judgekit.ppi import PPIResult, ppi_mean, ppi_optimal_lambda
from judgekit.selective import NoSafeThresholdError, SelectiveThreshold, selective_threshold

__version__ = "1.0.0rc1"

__all__ = [
    "BetaCalibrator",
    "BiasReport",
    "CalibrationSet",
    "CalibrationStaleError",
    "Calibrator",
    "ConfidenceInterval",
    "CorrectedPassRate",
    "DriftMonitor",
    "DriftStatus",
    "EvalResult",
    "HistogramBinCalibrator",
    "IsotonicCalibrator",
    "Judge",
    "JudgeHarness",
    "JudgeOutput",
    "JudgeTooWeakError",
    "JudgekitError",
    "LabeledExample",
    "NoSafeThresholdError",
    "PPIResult",
    "PairwiseHarness",
    "PairwiseJudge",
    "PairwiseOutcome",
    "PairwiseResult",
    "PairwiseVerdict",
    "PlattCalibrator",
    "SelectiveThreshold",
    "StateFormatError",
    "StateMetadata",
    "TemperatureCalibrator",
    "bootstrap_ci",
    "cohens_kappa",
    "corrected_pass_rate",
    "expected_calibration_error",
    "fleiss_kappa",
    "format_sensitivity",
    "kl_divergence",
    "krippendorff_alpha",
    "ks_test",
    "load_harness",
    "load_metadata",
    "position_bias",
    "ppi_mean",
    "ppi_optimal_lambda",
    "psi",
    "rogan_gladen",
    "select_calibrator",
    "selective_threshold",
    "verbosity_bias",
    "wasserstein",
]
