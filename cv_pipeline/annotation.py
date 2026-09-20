"""Phase 5A annotation system: ONE Annotation per metric, built generically
from `MetricDefinition.dependencies` (names of `FaceReferencePoints` fields)
-- never by re-deriving geometry. This is deliberately generic rather than
hand-coded per metric (contrast with the legacy report/annotate.py, which
hand-draws each metric and in at least one case -- marker 9,
"Трети лица / мидфейс / fWHR" -- draws THREE metrics as one visual block,
exactly the double-counting-by-presentation this phase forbids).

COVERAGE: only metrics whose `dependencies` resolve to real
`FaceReferencePoints` fields get a real Annotation. Phase 5A/5B wired 9 of
20 registry metrics this way (the 7 CORE metrics + facial_convexity_angle +
mentolabial_angle) -- see reference_points.py / metric_registry.py.
facial_symmetry and skin_homogeneity are handled specially below (whole-
cloud / region-based, not a fixed point triangle).

Phase 6A migrated 9 more of the 11 legacy-wired informational metrics onto
FaceReferencePoints (eye_spacing_ratio, jaw_to_face_width_ratio, lip_ratio,
philtrum_ratio, chin_height_ratio, lower_face_ratio, facial_thirds,
midface_ratio, fwhr -- see docs/06_face_engine_redesign.md sec.18 for the
full audit), bringing coverage to 18 of 20. golden_ratio_face was left on
the legacy path at the time (needed a global-oval-extreme point concept
with no existing equivalent) -- Phase 27 added it (FaceReferencePoints.
oval_top/oval_left/oval_right) specifically so this metric could get a real
annotation and be promoted into scoring, bringing coverage to 19 of 20.
nose_mouth_width_ratio remains the only metric genuinely left on the legacy
popular_ratios.py path with no annotation (lateral nose width has no named
equivalent), per the explicit "never add a point just to get a picture"
rule -- reported honestly via `unavailable_reason`, never faked. Migration
status has NO bearing on evidence tier or score inclusion by itself: an
annotation is a transparency aid, not a validity upgrade -- golden_ratio_face
was promoted into scoring on its own separate merits (see its
MetricDefinition.notes in metric_registry.py), not because it got a picture.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from cv_pipeline.landmarks import FACE_OVAL_INDICES
from cv_pipeline.metric_registry import REGISTRY, brow_top_field, metric_correlation_pairs
from cv_pipeline.metric_types import Confidence, MetricDefinition, MetricResult, MetricStatus
from cv_pipeline.presentation_types import Annotation, AnnotationPoint
from cv_pipeline.lang import IS_EN
from cv_pipeline.reference_points import FaceReferencePoints

# Phase 23 (docs/06_face_engine_redesign.md sec.33): human-readable anatomical
# labels for every point name this module ever puts in an Annotation --
# shown ON the image next to the point/line, not just as an internal name.
# "Не писать огромные технические названия MediaPipe landmarks" (explicit
# product instruction) -- these are plain-language anatomical terms, never
# a MediaPipe index or a Python identifier. A name absent from this dict
# (should not happen for anything this module emits) falls back to the raw
# name rather than crashing -- see _label_ru.
_POINT_LABEL_RU: dict[str, str] = {
    "ramus_ref_left": "Ветвь челюсти", "ramus_ref_right": "Ветвь челюсти",
    "gonion_left": "Гонион (угол челюсти)", "gonion_right": "Гонион (угол челюсти)",
    "chin_menton": "Нижняя точка подбородка", "chin_pogonion": "Выступающая точка подбородка",
    "labiomental_sulcus": "Губно-подбородочная складка",
    "glabella": "Надпереносье", "nasion": "Переносица",
    "nose_tip": "Кончик носа", "subnasale": "Основание носа",
    "lip_top": "Верхняя губа", "lip_bottom": "Нижняя губа",
    "mouth_left": "Уголок рта", "mouth_right": "Уголок рта",
    "eye_left_inner": "Внутренний уголок глаза", "eye_left_outer": "Внешний уголок глаза",
    "eye_right_inner": "Внутренний уголок глаза", "eye_right_outer": "Внешний уголок глаза",
    "eye_left_center": "Центр глаза", "eye_right_center": "Центр глаза",
    "brow_left": "Бровь", "brow_right": "Бровь",
    "jaw_left": "Линия челюсти", "jaw_right": "Линия челюсти",
    "cheekbone_left": "Скула", "cheekbone_right": "Скула",
    "forehead_left": "Лоб", "forehead_right": "Лоб",
    "midline_top": "Верх лица (осевая линия)", "midline_bottom": "Низ лица (осевая линия)",
    "e_line_foot_upper": "Проекция на E-line", "e_line_foot_lower": "Проекция на E-line",
    "lip_seam_center": "Линия смыкания губ",
    "oval_top": "Верхняя точка лица", "oval_left": "Левый край лица", "oval_right": "Правый край лица",
}


if IS_EN:
    from cv_pipeline.metric_texts_en import POINT_LABEL_EN as _POINT_LABEL_RU  # noqa: F811 -- English twin, same keys


def _label_ru(name: str) -> str:
    return _POINT_LABEL_RU.get(name, name)


def _labeled_point(name: str, value: np.ndarray) -> AnnotationPoint:
    return AnnotationPoint(name=name, x=float(value[0]), y=float(value[1]), label_ru=_label_ru(name))


def _foot_of_perpendicular(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The point on line a-b closest to p (orthogonal projection) -- the
    visual/geometric counterpart of metric_registry._signed_offset_ratio's
    perpendicular-distance formula, so the drawn perpendicular segment
    always terminates exactly where the number was actually measured to,
    never an approximate/eyeballed point."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0:
        return a
    t = float(np.dot(p - a, ab)) / denom
    return a + t * ab


# metric_id -> ordered pairs of FaceReferencePoints field names to connect
# with a line. Built from each metric's own raw_fn geometry (angle_at_vertex
# calls in metric_registry.py) -- NOT guessed. The vertex (middle point of
# an angle) is always dependencies[1] in these three-point metrics except
# where noted. gonial_angle is NOT listed here -- Phase 23: only ONE side of
# the jaw is real in a profile photo (the other side's gonion/ramus_ref land
# on the occluded far side, which MediaPipe's monocular estimate collapses
# onto the visible anterior features -- confirmed via a 22-degree gap between
# the two sides on a real photo), so which side to draw must be resolved
# dynamically per-photo, exactly matching metric_registry._raw_gonial_angle's
# own side selection -- see the dedicated branch in build_annotation below.
_ANGLE_LINE_PAIRS: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "nasolabial_angle": (("nose_tip", "subnasale"), ("subnasale", "lip_top")),
    "facial_convexity_angle": (("glabella", "subnasale"), ("subnasale", "chin_pogonion")),
    "mentolabial_angle": (("lip_bottom", "labiomental_sulcus"), ("labiomental_sulcus", "chin_pogonion")),
}
_OFFSET_LINE_PAIRS: dict[str, tuple[str, str]] = {
    "e_line_upper_lip": ("nose_tip", "chin_pogonion"),
    "e_line_lower_lip": ("nose_tip", "chin_pogonion"),
}
_CANTHAL_PAIRS: tuple[tuple[str, str], tuple[str, str]] = (("eye_left_inner", "eye_left_outer"), ("eye_right_inner", "eye_right_outer"))

# Phase 6A: width/height-ratio informational metrics -- each pair of lines is
# (numerator segment, denominator/reference segment), built the same generic
# way as the tables above, straight from each metric's own raw_fn geometry in
# metric_registry.py (NOT guessed). No shared vertex is implied or drawn --
# these compare two independent lengths, not an angle.
_RATIO_LINE_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "eye_spacing_ratio": (("eye_left_inner", "eye_right_inner"), ("eye_left_inner", "eye_left_outer"), ("eye_right_inner", "eye_right_outer")),
    "jaw_to_face_width_ratio": (("jaw_left", "jaw_right"), ("cheekbone_left", "cheekbone_right")),
    "philtrum_ratio": (("subnasale", "lip_top"), ("nose_tip", "chin_menton")),
    # Phase 29: chin_height_ratio's formula changed to chin-height/philtrum-
    # length (see metric_registry._raw_chin_height_ratio) -- the denominator
    # segment updated to match (subnasale-lip_top is the exact same philtrum
    # segment philtrum_ratio's own numerator already draws above).
    "chin_height_ratio": (("lip_bottom", "chin_menton"), ("subnasale", "lip_top")),
    # Phase 29: lower_face_ratio's formula changed to subnasale-to-chin /
    # HAIRLINE-to-chin (see metric_registry._raw_lower_face_ratio) --
    # hairline is not a FaceReferencePoints field (resolved on the fly from
    # a separate segmentation model, not a landmark), so it has no named
    # point this table can reference. Handled as a dedicated branch in
    # build_annotation below instead of a table entry.
    "golden_ratio_face": (("oval_top", "chin_menton"), ("oval_left", "oval_right")),
}
# Phase 23: role per line in _RATIO_LINE_PAIRS, same order/length -- the
# FIRST segment is always what the metric's own numerator measures
# (visually "primary"), the rest are the denominator/reference segment(s)
# it's being compared against. lip_ratio is handled in its own dedicated
# branch above (its old line pair didn't match its formula at all).
_RATIO_LINE_ROLES: dict[str, tuple[str, ...]] = {
    "eye_spacing_ratio": ("primary", "reference", "reference"),
    "jaw_to_face_width_ratio": ("primary", "reference"),
    "philtrum_ratio": ("primary", "reference"),
    "chin_height_ratio": ("primary", "reference"),
    "golden_ratio_face": ("primary", "reference"),
}

# Phase 6A: the 3 ratio metrics whose legacy formula uses "brow" (the
# topmost of the two per-side brow points, see metric_registry.brow_top_field)
# rather than a single named field. metric_id -> (other endpoint of the brow
# line, additional fixed line pairs). The brow endpoint is resolved with the
# SAME function metric_registry.py's raw_fn uses, so the drawn line always
# matches the point that actually fed the number -- not a presentation-layer
# guess.
_BROW_ANCHORED_RATIO: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "facial_thirds": ("subnasale", (("subnasale", "chin_menton"),)),
    "midface_ratio": ("subnasale", (("cheekbone_left", "cheekbone_right"),)),
    "fwhr": ("lip_top", (("cheekbone_left", "cheekbone_right"),)),
}


def _points_from_dependencies(metric_id: str, deps: tuple[str, ...], ref_points: FaceReferencePoints) -> Optional[tuple[AnnotationPoint, ...]]:
    collected = []
    for name in deps:
        value = getattr(ref_points, name, None)
        if value is None:
            return None
        collected.append(_labeled_point(name, value))
    return tuple(collected)


def _dependency_group_id_for(metric_id: str, registry: tuple[MetricDefinition, ...]) -> Optional[str]:
    """A stable id shared by every metric correlated (directly or
    transitively) with `metric_id` via metric_correlation_pairs -- lets a
    renderer visually cluster e.g. nasolabial_angle + e_line_upper_lip +
    e_line_lower_lip instead of presenting 3 unrelated-looking proofs. Pure
    presentation hint: does not change what data each Annotation carries."""
    pairs = metric_correlation_pairs(registry)
    partners = {metric_id}
    changed = True
    while changed:
        changed = False
        for a, b, _shared in pairs:
            if a in partners and b not in partners:
                partners.add(b)
                changed = True
            elif b in partners and a not in partners:
                partners.add(a)
                changed = True
    if len(partners) <= 1:
        return None
    return "group:" + "+".join(sorted(partners))


def build_annotation(
    metric_id: str,
    metric_result: MetricResult,
    ref_points: FaceReferencePoints,
    landmarks_px: Optional[np.ndarray] = None,
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
) -> Optional[Annotation]:
    """Returns None (not a fake/empty Annotation) if this metric has no
    resolvable geometry -- either because it's one of the 11 legacy-wired
    informational metrics (see module docstring) or because a required
    reference point wasn't available on this photo.

    `landmarks_px` is OPTIONAL (Phase 5B): a ReportRenderer only ever has
    `FaceReferencePoints` (stored on FacePhotoAnalysis), never the raw
    landmark array -- so facial_symmetry/skin_homogeneity, the two cases
    that used the full face-oval point cloud, now have a
    FaceReferencePoints-only fallback (approximated from named perimeter
    points: forehead_left/right, cheekbone_left/right, jaw_left/right,
    chin_menton) used whenever landmarks_px is None. When landmarks_px IS
    provided (e.g. scripts/validate_face_pipeline_v2.py-style diagnostics
    with direct MediaPipe access), the original precise full-oval geometry
    is used unchanged -- this is a pure additive fallback, not a behavior
    change for existing callers.
    """
    definitions_by_id = {d.metric_id: d for d in registry}
    definition = definitions_by_id.get(metric_id)
    if definition is None:
        return None

    group_id = _dependency_group_id_for(metric_id, registry)
    confidence = metric_result.confidence.value

    if metric_id == "facial_symmetry":
        midline_x = ref_points.midline_x
        if landmarks_px is not None:
            oval_pts = landmarks_px[FACE_OVAL_INDICES, :2]
            top_y = float(oval_pts[:, 1].min())
            bottom_y = float(oval_pts[:, 1].max())
        else:
            # approximate: forehead band ~ top of face, chin_menton ~ bottom
            top_y = float((ref_points.forehead_left[1] + ref_points.forehead_right[1]) / 2)
            bottom_y = float(ref_points.chin_menton[1])
        points = (
            _labeled_point("midline_top", np.array([midline_x, top_y])),
            _labeled_point("midline_bottom", np.array([midline_x, bottom_y])),
        )
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=(("midline_top", "midline_bottom"),), region_indices=(), label=definition.label_ru,
            visualization_type="axis", confidence=confidence, dependency_group_id=group_id,
            line_roles=("reference",),
        )

    if metric_id == "skin_homogeneity":
        if landmarks_px is not None:
            oval_pts = landmarks_px[FACE_OVAL_INDICES, :2]
            region_points = tuple(
                AnnotationPoint(name=f"oval_{idx}", x=float(pt[0]), y=float(pt[1]))
                for idx, pt in zip(FACE_OVAL_INDICES, oval_pts)
            )
            region_indices = tuple(FACE_OVAL_INDICES)
        else:
            # approximate hexagonal outline from named perimeter points --
            # NOT the exact convex-hull pixel mask the real measurement
            # uses (that lives in metrics_face.skin_homogeneity_score and
            # is not reconstructible from FaceReferencePoints alone) --
            # an illustrative approximation only, never claimed as exact.
            perimeter = (
                ref_points.forehead_left, ref_points.forehead_right, ref_points.cheekbone_right,
                ref_points.jaw_right, ref_points.chin_menton, ref_points.jaw_left, ref_points.cheekbone_left,
            )
            region_points = tuple(
                AnnotationPoint(name=f"approx_{i}", x=float(p[0]), y=float(p[1])) for i, p in enumerate(perimeter)
            )
            region_indices = ()
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=(),
            lines=(), region_indices=region_indices, label=definition.label_ru,
            visualization_type="region", confidence=confidence, dependency_group_id=group_id,
            region_points=region_points,
        )

    if metric_id == "gonial_angle":
        # Phase 23: mirrors metric_registry._raw_gonial_angle's own side
        # selection EXACTLY (posterior side = away from the nose's anterior
        # direction) -- see that function's docstring for the 22-degree-gap
        # finding that made averaging both sides wrong. Drawing whichever
        # side the SCORE actually used, not a hardcoded "_left", is the
        # whole point of this branch: the picture must always match the number.
        if ref_points.nose_tip[0] > ref_points.midline_x:
            ramus_name, gonion_name = "ramus_ref_left", "gonion_left"
        else:
            ramus_name, gonion_name = "ramus_ref_right", "gonion_right"
        ramus_val = getattr(ref_points, ramus_name)
        gonion_val = getattr(ref_points, gonion_name)
        if ramus_val is None or gonion_val is None or ref_points.chin_menton is None:
            return None
        points = (
            _labeled_point(ramus_name, ramus_val),
            _labeled_point(gonion_name, gonion_val),
            _labeled_point("chin_menton", ref_points.chin_menton),
        )
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=((ramus_name, gonion_name), (gonion_name, "chin_menton")), region_indices=(), label=definition.label_ru,
            visualization_type="angle", confidence=confidence, dependency_group_id=group_id,
            line_roles=("arm", "arm"),
        )

    if metric_id in _ANGLE_LINE_PAIRS:
        deps = definition.dependencies
        points = _points_from_dependencies(metric_id, deps, ref_points)
        if points is None:
            return None
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=_ANGLE_LINE_PAIRS[metric_id], region_indices=(), label=definition.label_ru,
            visualization_type="angle", confidence=confidence, dependency_group_id=group_id,
            line_roles=("arm", "arm"),
        )

    if metric_id in _OFFSET_LINE_PAIRS:
        deps = definition.dependencies
        points = list(_points_from_dependencies(metric_id, deps, ref_points) or ())
        if not points:
            return None
        line_a_name, line_b_name = _OFFSET_LINE_PAIRS[metric_id]
        line_a, line_b = getattr(ref_points, line_a_name), getattr(ref_points, line_b_name)
        # Phase 23 sec.4: the lip point is dependencies[-1] for both e_line
        # metrics (see metric_registry.py's dependencies tuples) -- draw the
        # ACTUAL perpendicular from it to the E-line, terminating at the
        # exact point _signed_offset_ratio's projection formula measures to,
        # so "here's the E-line, here's my lip, here's the distance" is
        # visible, not just two disconnected lines.
        lip_point_name = deps[-1]
        lip_value = getattr(ref_points, lip_point_name)
        foot_name = "e_line_foot_upper" if metric_id == "e_line_upper_lip" else "e_line_foot_lower"
        foot = _foot_of_perpendicular(np.asarray(lip_value, dtype=float), np.asarray(line_a, dtype=float), np.asarray(line_b, dtype=float))
        points.append(_labeled_point(foot_name, foot))
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=tuple(points),
            lines=((line_a_name, line_b_name), (lip_point_name, foot_name)), region_indices=(), label=definition.label_ru,
            visualization_type="offset", confidence=confidence, dependency_group_id=group_id,
            line_roles=("reference", "perpendicular"),
        )

    if metric_id == "canthal_tilt":
        deps = definition.dependencies
        points = _points_from_dependencies(metric_id, deps, ref_points)
        if points is None:
            return None
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=_CANTHAL_PAIRS, region_indices=(), label=definition.label_ru,
            visualization_type="angle", confidence=confidence, dependency_group_id=group_id,
            line_roles=("primary", "primary"),
        )

    if metric_id == "lip_ratio":
        # Phase 23 finding (not one of the 7 originally-flagged metrics, but
        # the same class of bug, found during the systematic per-metric
        # audit this phase requires): the OLD annotation drew mouth_left to
        # mouth_right (mouth WIDTH), which has nothing to do with what
        # _raw_lip_ratio actually measures (upper lip height vs lower lip
        # height, both relative to lip_seam_y -- the mouth-corner line where
        # the lips meet). Fixed to draw the two vertical segments the
        # formula actually uses, via a synthetic point on the seam line
        # (same pattern facial_symmetry already uses for its own synthetic
        # midline points).
        lip_top, lip_bottom = ref_points.lip_top, ref_points.lip_bottom
        mouth_left, mouth_right = ref_points.mouth_left, ref_points.mouth_right
        if lip_top is None or lip_bottom is None or mouth_left is None or mouth_right is None:
            return None
        seam_x = (float(mouth_left[0]) + float(mouth_right[0])) / 2
        seam_point = _labeled_point("lip_seam_center", np.array([seam_x, ref_points.lip_seam_y]))
        points = (_labeled_point("lip_top", lip_top), _labeled_point("lip_bottom", lip_bottom), seam_point)
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=(("lip_top", "lip_seam_center"), ("lip_seam_center", "lip_bottom")), region_indices=(),
            label=definition.label_ru, visualization_type="ratio", confidence=confidence, dependency_group_id=group_id,
            line_roles=("primary", "primary"),
        )

    if metric_id == "lower_face_ratio":
        # Phase 29: the denominator (hairline-to-chin) has no named
        # FaceReferencePoints field -- hairline is resolved on the fly from
        # a separate segmentation model, not a landmark point (see
        # metric_registry._raw_lower_face_ratio) -- so unlike every other
        # _RATIO_LINE_PAIRS entry, only the NUMERATOR (the real, drawable
        # subnasale-to-chin segment) gets a line here. Re-running the
        # segmentation model just to draw one more line on the photo would
        # be a real per-annotation CV cost for a cosmetic line, not
        # justified by this being a folklore-tier metric.
        subnasale, chin_menton = ref_points.subnasale, ref_points.chin_menton
        if subnasale is None or chin_menton is None:
            return None
        points = (_labeled_point("subnasale", subnasale), _labeled_point("chin_menton", chin_menton))
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=(("subnasale", "chin_menton"),), region_indices=(), label=definition.label_ru,
            visualization_type="ratio", confidence=confidence, dependency_group_id=group_id,
            line_roles=("primary",),
        )

    if metric_id in _RATIO_LINE_PAIRS:
        deps = definition.dependencies
        points = _points_from_dependencies(metric_id, deps, ref_points)
        if points is None:
            return None
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=_RATIO_LINE_PAIRS[metric_id], region_indices=(), label=definition.label_ru,
            visualization_type="ratio", confidence=confidence, dependency_group_id=group_id,
            line_roles=_RATIO_LINE_ROLES.get(metric_id, ()),
        )

    if metric_id in _BROW_ANCHORED_RATIO:
        deps = definition.dependencies
        points = _points_from_dependencies(metric_id, deps, ref_points)
        if points is None:
            return None
        brow_target, extra_lines = _BROW_ANCHORED_RATIO[metric_id]
        lines = ((brow_top_field(ref_points), brow_target),) + extra_lines
        # facial_thirds compares two PEER segments (upper third vs lower
        # third) -- both "primary". midface_ratio/fwhr compare a width
        # (the extra_line, cheekbone-to-cheekbone) against a height (the
        # brow-anchored line) -- the brow line is the reference/denominator
        # there, matching metric_registry.py's own width/height formula.
        roles = ("primary", "primary") if metric_id == "facial_thirds" else ("reference", "primary")
        return Annotation(
            annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=ref_points.view, points=points,
            lines=lines, region_indices=(), label=definition.label_ru,
            visualization_type="ratio", confidence=confidence, dependency_group_id=group_id,
            line_roles=roles,
        )

    return None  # no annotation available for this metric yet -- see module docstring


def build_annotations(
    metric_results: list[MetricResult],
    ref_points: FaceReferencePoints,
    landmarks_px: Optional[np.ndarray] = None,
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
) -> list[Annotation]:
    """One entry per metric that (a) has a usable result on this photo and
    (b) has resolvable geometry -- see build_annotation. Metrics with no
    annotation available are simply absent from the result, never given a
    placeholder."""
    usable = (MetricStatus.OK, MetricStatus.LOW_CONFIDENCE, MetricStatus.OCCLUDED, MetricStatus.EXPERIMENTAL)
    annotations = []
    for result in metric_results:
        if result.status not in usable:
            continue
        annotation = build_annotation(result.metric_id, result, ref_points, landmarks_px, registry=registry)
        if annotation is not None:
            annotations.append(annotation)
    return annotations
