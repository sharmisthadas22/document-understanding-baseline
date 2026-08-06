"""
Ablation configs for the paper's Experiments section:
  - heuristic edges vs. distilled edges (isolates the core claim)
  - single-page vs. cross-page identity resolution
  - distillation from different teacher sizes (scaling-law appendix figure)

Each config describes *what to toggle*, not the run loop itself - wire
these into a training/eval script once services.distillation.trainer and
services.reasoning are both runnable end-to-end against real data.
"""
from __future__ import annotations

from dataclasses import dataclass

from utils.config import TeacherModel


@dataclass
class AblationConfig:
    name: str
    use_heuristic_edges: bool = True
    use_distilled_edges: bool = True
    cross_page_identity_resolution: bool = True
    teacher_model: TeacherModel = TeacherModel.DOCOPILOT
    notes: str = ""


# The paper's core ablation set (Experiments section). Run QA eval
# (eval.metrics.score_qa_predictions) once per config and compare the
# cross-page subset scores - that delta is the headline result.
ABLATION_SUITE: list[AblationConfig] = [
    AblationConfig(
        name="full_model",
        use_heuristic_edges=True,
        use_distilled_edges=True,
        cross_page_identity_resolution=True,
        notes="Full proposed pipeline.",
    ),
    AblationConfig(
        name="heuristic_edges_only",
        use_heuristic_edges=True,
        use_distilled_edges=False,
        notes="Removes distilled edges - isolates the core claim; expect "
        "performance to drop specifically on cross-page questions, not overall.",
    ),
    AblationConfig(
        name="distilled_edges_only",
        use_heuristic_edges=False,
        use_distilled_edges=True,
        notes="Removes heuristic edges - tests whether distilled topology "
        "alone is sufficient, or heuristic structure is still load-bearing.",
    ),
    AblationConfig(
        name="no_cross_page_identity",
        cross_page_identity_resolution=False,
        notes="Disables cross-page node re-identification - single-page "
        "graphs stitched with no shared identity for repeated entities.",
    ),
    AblationConfig(
        name="teacher_internvl3_38b",
        teacher_model=TeacherModel.INTERNVL3_38B,
        notes="Cross-teacher robustness check - do distilled graphs from a "
        "different architecture/training data agree on cross-page edges?",
    ),
    AblationConfig(
        name="teacher_qwen25_vl_32b",
        teacher_model=TeacherModel.QWEN25_VL_32B,
        notes="Second cross-teacher robustness check.",
    ),
]


@dataclass
class ScalingLawPoint:
    teacher_model: TeacherModel
    approx_teacher_params_billion: float


# "Teacher size vs. distilled-student downstream accuracy" scaling-law
# appendix figure - run the same distillation pipeline once per point.
TEACHER_SCALING_SWEEP: list[ScalingLawPoint] = [
    ScalingLawPoint(TeacherModel.QWEN25_VL_32B, 32),
    ScalingLawPoint(TeacherModel.INTERNVL3_38B, 38),
    ScalingLawPoint(TeacherModel.QWEN25_VL_72B, 72),
    ScalingLawPoint(TeacherModel.INTERNVL3_78B, 78),
]
