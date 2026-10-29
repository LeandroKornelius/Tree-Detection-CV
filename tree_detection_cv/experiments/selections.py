"""
Choices carried from one experiment to the next. EDIT THIS FILE after reading each report.

Every experiment reads the choices of the previous ones from here, so the order is
    E0 (synthetic) -> E1 mask -> E2 SLIC input -> E3 scale -> E4 fusion -> E5 stability.
The values below are the starting point (the current pipeline defaults), not results. Each report
prints the configuration its decision rule recommends on the CALIBRATION images; copy it here
(or justify a different choice in the monograph) before running the next experiment.

A dataset-level threshold is written as `PooledMask(...)`: its value is computed from the images
at run time (features.vegetation_mask.pooled_threshold), so it is never typed by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types.fusion import FusionMethod
from ..types.mask_config import MaskConfig
from ..types.slic_params import SlicInput, SlicParams
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .config import FusionConfig


@dataclass(frozen=True)
class PooledMask:
    """Dataset-level threshold of `index` with the global `method`, resolved at run time."""

    index: VegetationIndex = VegetationIndex.NDVI
    method: ThresholdMethod = ThresholdMethod.OTSU
    min_object_size: int | None = 500
    closing_radius: int = 0


MaskChoice = MaskConfig | PooledMask

# ── E1: vegetation mask ───────────────────────────────────────────────────────
# E1 (2026-10-20): the GT-free criteria picked degenerate masks; NDVI chosen by separability and
# plausible vegetated fractions, per-image Li threshold (less fragmented than Otsu in the test).
SELECTED_MASK: MaskChoice = MaskConfig(index=VegetationIndex.NDVI, method=ThresholdMethod.LI)
MASK_ALTERNATIVE: MaskChoice = PooledMask(VegetationIndex.NDVI, ThresholdMethod.OTSU)

# ── E2: SLIC input / E3: scale ────────────────────────────────────────────────
# E2: lab_w0.5. E3: target area 1000 px (Global Score), compactness 10.
SELECTED_SLIC = SlicParams(input=SlicInput.LAB, lightness_weight=0.5, target_area=1_000,
                           compactness=10.0, sigma=0.5)
SLIC_INPUT_ALTERNATIVE = SlicParams(input=SlicInput.LAB, lightness_weight=1.0, target_area=1_000,
                                    compactness=10.0, sigma=0.5)
SLIC_SCALE_ALTERNATIVE = SlicParams(input=SlicInput.LAB, lightness_weight=0.5, target_area=3_000,
                                    compactness=10.0, sigma=0.5)

# ── E4: fusion ────────────────────────────────────────────────────────────────
# From E0 (synthetic canopies, 2026-10-20): persistence has the highest IoU per crown and is
# flat for h in [0.25, 1] L*; rag_c3 is the best colour-only method; boundary with its old
# default (valley_threshold=2) is no better than no fusion. E4 confirms (or replaces) these on the
# real images.
SELECTED_FUSION = FusionConfig(method=FusionMethod.PERSISTENCE, params={"persistence": 0.25})
FUSION_ALTERNATIVE = FusionConfig(method=FusionMethod.RAG_THRESHOLD, params={"color_threshold": 3.0})
