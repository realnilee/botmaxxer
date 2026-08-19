"""Face-shape classification + hairstyle styling suggestions.

IMPORTANT EVIDENCE CAVEAT (docs/01_research_dossier.md addendum): there is
NO peer-reviewed research validating "face shape -> flattering hairstyle"
matching as a real predictor of attractiveness. This entire module encodes
hairdressing/styling INDUSTRY CONVENTION, same evidence tier as the golden
ratio (i.e. not scientific). It must always be presented to users labeled
as "popular styling convention", never as a validated fact, exactly like
the golden-ratio section of the report.

The classification thresholds below are a first-pass heuristic -- no
publicly published, agreed-upon numeric thresholds exist for this
(commercial tools keep theirs proprietary). They have NOT been validated
against expert-labeled face shapes; treat them as provisional and revisit
once real labeled examples are available (docs/03_test_plan.md).

REQUIRES a near-frontal ("front" angle bucket, see landmarks.classify_angle_bucket)
photo. Confirmed on a real test photo: running this on a profile shot
collapsed the forehead/cheekbone/jaw width bands to near-zero (only one
side of the face is visible edge-on), producing a nonsensical
length_to_cheekbone_ratio of ~7 instead of a plausible ~1-1.5. The
orchestration layer must gate this to front-bucket photos only -- this is
not a math bug to "fix" here, profile views genuinely don't preserve
comparable left-right widths.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cv_pipeline.landmarks import FACE_OVAL_INDICES

FaceShape = str  # one of: oval, round, square, heart, diamond, oblong


@dataclass
class FaceShapeRatios:
    face_length: float
    forehead_width: float
    cheekbone_width: float
    jaw_width: float
    length_to_cheekbone_ratio: float
    jaw_to_forehead_ratio: float
    cheekbone_to_jaw_ratio: float


def band_extreme_points(oval_px: np.ndarray, y_min: float, y_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (leftmost, rightmost) oval points within the given y-band.
    Public so the report layer draws the exact same band width it scored."""
    band = oval_px[(oval_px[:, 1] >= y_min) & (oval_px[:, 1] <= y_max)]
    if len(band) < 2:
        band = oval_px
    left = band[int(np.argmin(band[:, 0]))]
    right = band[int(np.argmax(band[:, 0]))]
    return left, right


def face_shape_band_points(
    landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Returns {'forehead': (left, right), 'cheekbone': (...), 'jaw': (...)}
    -- the exact point pairs compute_face_shape_ratios measures widths from."""
    oval = landmarks_px[face_oval_indices, :2]
    y_min, y_max = float(oval[:, 1].min()), float(oval[:, 1].max())
    face_length = y_max - y_min
    if face_length <= 0:
        raise ValueError("face_shape_band_points: degenerate face oval")
    return {
        "forehead": band_extreme_points(oval, y_min + face_length * 0.05, y_min + face_length * 0.25),
        "cheekbone": band_extreme_points(oval, y_min + face_length * 0.35, y_min + face_length * 0.55),
        "jaw": band_extreme_points(oval, y_min + face_length * 0.75, y_min + face_length * 0.95),
    }


def compute_face_shape_ratios(
    landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES
) -> FaceShapeRatios:
    oval = landmarks_px[face_oval_indices, :2]
    y_min, y_max = float(oval[:, 1].min()), float(oval[:, 1].max())
    face_length = y_max - y_min
    if face_length <= 0:
        raise ValueError("compute_face_shape_ratios: degenerate face oval")

    bands = face_shape_band_points(landmarks_px, face_oval_indices)
    forehead_l, forehead_r = bands["forehead"]
    cheek_l, cheek_r = bands["cheekbone"]
    jaw_l, jaw_r = bands["jaw"]
    forehead_width = float(forehead_r[0] - forehead_l[0])
    cheekbone_width = float(cheek_r[0] - cheek_l[0])
    jaw_width = float(jaw_r[0] - jaw_l[0])

    return FaceShapeRatios(
        face_length=face_length,
        forehead_width=forehead_width,
        cheekbone_width=cheekbone_width,
        jaw_width=jaw_width,
        length_to_cheekbone_ratio=face_length / cheekbone_width if cheekbone_width else float("nan"),
        jaw_to_forehead_ratio=jaw_width / forehead_width if forehead_width else float("nan"),
        cheekbone_to_jaw_ratio=cheekbone_width / jaw_width if jaw_width else float("nan"),
    )


def classify_face_shape(ratios: FaceShapeRatios) -> FaceShape:
    """First-pass heuristic classifier -- see module docstring caveats."""
    length_ratio = ratios.length_to_cheekbone_ratio
    jaw_forehead = ratios.jaw_to_forehead_ratio
    cheek_jaw = ratios.cheekbone_to_jaw_ratio

    if length_ratio > 1.5:
        return "oblong"
    if length_ratio < 1.15 and abs(jaw_forehead - 1.0) < 0.08 and cheek_jaw < 1.1:
        return "round" if length_ratio < 1.05 else "square"
    if cheek_jaw > 1.15 and jaw_forehead < 0.9:
        return "heart" if ratios.forehead_width > ratios.jaw_width else "diamond"
    return "oval"


# Styling suggestions per shape, encoded from hairdressing-industry convention
# (dossier addendum sources) -- NOT a scientific recommendation.
HAIRSTYLE_ADVICE: dict[FaceShape, dict[str, list[str]]] = {
    "oval": {
        "recommended": ["большинство длин и форм — считается наиболее универсальной формой"],
        "avoid": ["тяжёлая густая чёлка на всё лицо, полностью скрывающая пропорции"],
    },
    "round": {
        "recommended": [
            "объём и высота в верхней части (не по бокам)",
            "асимметричные/угловатые стрижки, удлинение книзу",
        ],
        "avoid": ["одинаковая длина по кругу (боб без слоёв)", "сильный округлый объём по бокам"],
    },
    "square": {
        "recommended": ["мягкие слои, волны, текстура для смягчения линии челюсти"],
        "avoid": ["чёткие прямые срезы, повторяющие угловатость челюсти"],
    },
    "heart": {
        "recommended": [
            "длина до подбородка/чуть ниже, объём на уровне челюсти",
            "косая/шторка-чёлка",
        ],
        "avoid": ["большой объём сверху, очень короткие стрижки, подчёркивающие широкий лоб"],
    },
    "diamond": {
        "recommended": ["стрижки до подбородка, чёлка, смягчающая скулы"],
        "avoid": ["добавление объёма на уровне скул"],
    },
    "oblong": {
        "recommended": ["чёлка, горизонтальный объём по бокам — визуально укорачивают лицо"],
        "avoid": ["очень длинные прямые волосы без объёма — визуально удлиняют лицо ещё больше"],
    },
}

ADVICE_DISCLAIMER_RU = (
    "Эта рекомендация основана на популярной парикмахерской практике, "
    "а не на научных исследованиях — воспринимай как ориентир, а не факт."
)
