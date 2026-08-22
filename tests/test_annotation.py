"""Phase 5A: cv_pipeline.annotation tests -- ONE metric = ONE Annotation,
dependency groups are represented as a renderer hint (not a merge), and
every Annotation's geometry comes from FaceReferencePoints fields (never
recomputed independently of the measurement layer)."""
from pathlib import Path

import pytest

from cv_pipeline.annotation import build_annotation, build_annotations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


@requires_real_assets
class TestOnRealPhotos:
    @pytest.fixture(scope="class")
    def profile_data(self):
        import cv2

        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo
        from cv_pipeline.reference_points import resolve_reference_points

        with FaceLandmarkExtractor() as extractor:
            image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            detection = extractor.extract(rgb)
            result = analyze_face_photo(image_bgr, "profile", extractor)
        landmarks_px = detection.pixel_coords()
        points = resolve_reference_points(landmarks_px, view="profile")
        return result.analysis.metrics, points, landmarks_px

    def test_one_metric_produces_exactly_one_annotation(self, profile_data):
        metrics, points, landmarks_px = profile_data
        annotations = build_annotations(metrics, points, landmarks_px)
        metric_ids = [a.metric_id for a in annotations]
        assert len(metric_ids) == len(set(metric_ids)), "a metric must never produce more than one Annotation"

    def test_annotation_belongs_to_the_metric_it_was_built_for(self, profile_data):
        metrics, points, landmarks_px = profile_data
        annotations = build_annotations(metrics, points, landmarks_px)
        for a in annotations:
            assert a.annotation_id == f"annotation:{a.metric_id}"

    def test_expected_profile_metrics_get_annotations(self, profile_data):
        metrics, points, landmarks_px = profile_data
        annotations = build_annotations(metrics, points, landmarks_px)
        ids = {a.metric_id for a in annotations}
        assert {"gonial_angle", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip"} <= ids

    def test_dependency_group_links_correlated_metrics(self, profile_data):
        """nasolabial_angle + e_line_upper_lip + e_line_lower_lip share
        reference points (metric_correlation_pairs) -- their Annotations
        must carry the SAME dependency_group_id so a renderer can visually
        cluster them. Phase 29: chin_height_ratio/lower_face_ratio were
        promoted into scoring and share chin_menton with gonial_angle,
        which in turn shares subnasale with nasolabial_angle via
        lower_face_ratio -- these connected components TRANSITIVELY merge
        into one large group (gonial_angle + chin_height_ratio +
        lower_face_ratio + nasolabial_angle + both e_line metrics), unlike
        pre-Phase-29, when gonial_angle was isolated. This is the
        anti-double-counting machinery correctly doing its job now that
        more scored metrics share dependencies -- not a bug to route
        around."""
        metrics, points, landmarks_px = profile_data
        annotations = {a.metric_id: a for a in build_annotations(metrics, points, landmarks_px)}
        nasolabial_group = annotations["nasolabial_angle"].dependency_group_id
        e_upper_group = annotations["e_line_upper_lip"].dependency_group_id
        e_lower_group = annotations["e_line_lower_lip"].dependency_group_id
        gonial_group = annotations["gonial_angle"].dependency_group_id
        assert nasolabial_group is not None
        assert nasolabial_group == e_upper_group == e_lower_group == gonial_group

    def test_each_annotation_has_its_own_geometry_not_shared_across_group(self, profile_data):
        """Even though the group shares an id, each metric's line geometry
        (which points connect) must be its own -- grouping is a display
        hint, never a merge of the underlying measurements."""
        metrics, points, landmarks_px = profile_data
        annotations = {a.metric_id: a for a in build_annotations(metrics, points, landmarks_px)}
        upper_points = {p.name for p in annotations["e_line_upper_lip"].points}
        lower_points = {p.name for p in annotations["e_line_lower_lip"].points}
        assert upper_points != lower_points  # upper uses lip_top, lower uses lip_bottom -- distinct

    def test_informational_metric_without_clean_dependencies_gets_no_annotation(self, profile_data):
        """nose_mouth_width_ratio remains legacy-wired after the Phase 6A
        audit (docs/06_face_engine_redesign.md sec.18): nose WIDTH has no
        FaceReferencePoints equivalent (nose_tip is a protrusion point, a
        different axis), so it was deliberately left un-migrated --
        build_annotation must return None, never a fake/empty Annotation."""
        metrics, points, landmarks_px = profile_data
        nose_mouth = next(m for m in metrics if m.metric_id == "nose_mouth_width_ratio")
        annotation = build_annotation("nose_mouth_width_ratio", nose_mouth, points, landmarks_px)
        assert annotation is None

    def test_philtrum_ratio_migrated_in_phase_6a_now_gets_an_annotation(self, profile_data):
        """philtrum_ratio WAS legacy-wired pre-Phase-6A; the audit found its
        4 points (lip_top, subnasale, nose_tip, chin_menton) are exact
        matches for existing FaceReferencePoints fields, so it is now one of
        the 9 migrated metrics -- see docs/06_face_engine_redesign.md sec.18."""
        metrics, points, landmarks_px = profile_data
        philtrum = next(m for m in metrics if m.metric_id == "philtrum_ratio")
        annotation = build_annotation("philtrum_ratio", philtrum, points, landmarks_px)
        assert annotation is not None
        assert annotation.visualization_type == "ratio"
        assert {p.name for p in annotation.points} == {"lip_top", "subnasale", "nose_tip", "chin_menton"}

    def test_symmetry_and_skin_have_distinct_visualization_types(self):
        """Sanity check on the two special-cased (non point-triangle)
        annotation types."""
        from cv_pipeline.annotation import _ANGLE_LINE_PAIRS, _OFFSET_LINE_PAIRS

        assert "facial_symmetry" not in _ANGLE_LINE_PAIRS
        assert "skin_homogeneity" not in _OFFSET_LINE_PAIRS

    def test_facial_convexity_and_mentolabial_get_annotations_despite_not_being_scored(self, profile_data):
        """Informational/experimental metrics still get an honest
        visualization if their geometry is resolvable -- annotation
        availability is about GEOMETRY, not about scored status."""
        metrics, points, landmarks_px = profile_data
        annotations = {a.metric_id for a in build_annotations(metrics, points, landmarks_px)}
        assert "facial_convexity_angle" in annotations
        assert "mentolabial_angle" in annotations

    # -----------------------------------------------------------------
    # Phase 23 (docs/06_face_engine_redesign.md sec.33): gonial_angle
    # geometry fix + diagnostic annotation upgrade (labels/line roles/
    # E-line perpendicular).
    # -----------------------------------------------------------------

    def test_gonial_angle_annotation_uses_the_same_side_the_score_used(self, profile_data):
        """Regression guard for the exact bug this phase fixed: the
        annotation used to hardcode 'ramus_ref_left'/'gonion_left'
        regardless of which side metric_registry._raw_gonial_angle
        actually measured, so a right-facing profile's picture and number
        could silently disagree. build_annotation must derive the side
        with the SAME rule (nose_tip vs midline_x)."""
        metrics, points, landmarks_px = profile_data
        gonial = next(m for m in metrics if m.metric_id == "gonial_angle")
        annotation = build_annotation("gonial_angle", gonial, points, landmarks_px)
        assert annotation is not None
        point_names = {p.name for p in annotation.points}
        posterior_is_left = points.nose_tip[0] > points.midline_x
        if posterior_is_left:
            assert point_names == {"ramus_ref_left", "gonion_left", "chin_menton"}
        else:
            assert point_names == {"ramus_ref_right", "gonion_right", "chin_menton"}

    def test_gonial_angle_ramus_sits_above_gonion_not_at_eye_level(self, profile_data):
        """Acceptance criterion (Phase 23 sec.3): the ramus arm must run
        toward the ear/jaw-hinge region (above gonion, i.e. smaller y),
        never up at brow/eye height -- the exact failure mode of the old
        'closest to a fixed 35%-down eye-level height' rule."""
        metrics, points, landmarks_px = profile_data
        gonial = next(m for m in metrics if m.metric_id == "gonial_angle")
        annotation = build_annotation("gonial_angle", gonial, points, landmarks_px)
        by_name = {p.name: p for p in annotation.points}
        ramus = next(p for p in by_name.values() if p.name.startswith("ramus_ref"))
        gonion = next(p for p in by_name.values() if p.name.startswith("gonion"))
        assert ramus.y < gonion.y, "ramus must be above (smaller y than) gonion, not below/level with it"

    def test_gonial_angle_points_carry_russian_anatomical_labels_not_raw_names(self, profile_data):
        """Phase 23 sec.9 explicit instruction: no raw MediaPipe/internal
        identifiers shown to the user -- every point must carry a plain
        Russian anatomical label."""
        metrics, points, landmarks_px = profile_data
        gonial = next(m for m in metrics if m.metric_id == "gonial_angle")
        annotation = build_annotation("gonial_angle", gonial, points, landmarks_px)
        for p in annotation.points:
            assert p.label_ru, f"{p.name} has no Russian label"
            assert p.label_ru != p.name
            assert not any(ch.isdigit() for ch in p.label_ru), f"{p.label_ru!r} looks like it leaked an index"

    def test_gonial_angle_line_roles_mark_both_arms(self, profile_data):
        metrics, points, landmarks_px = profile_data
        gonial = next(m for m in metrics if m.metric_id == "gonial_angle")
        annotation = build_annotation("gonial_angle", gonial, points, landmarks_px)
        assert annotation.line_roles == ("arm", "arm")
        assert len(annotation.line_roles) == len(annotation.lines)

    def test_e_line_annotation_includes_a_perpendicular_to_the_lip_point(self, profile_data):
        """Acceptance criterion (Phase 23 sec.4): the annotation must show
        the E-line itself, the lip point, AND the perpendicular segment
        connecting them -- not just two disconnected lines."""
        metrics, points, landmarks_px = profile_data
        e_line = next(m for m in metrics if m.metric_id == "e_line_upper_lip")
        annotation = build_annotation("e_line_upper_lip", e_line, points, landmarks_px)
        assert annotation is not None
        assert annotation.line_roles == ("reference", "perpendicular")
        point_names = {p.name for p in annotation.points}
        assert "lip_top" in point_names
        assert any(n.startswith("e_line_foot") for n in point_names)
        perpendicular_line = annotation.lines[1]
        assert "lip_top" in perpendicular_line

    def test_e_line_perpendicular_foot_actually_lies_on_the_e_line(self, profile_data):
        """The foot point must be a real orthogonal projection onto the
        nose_tip-chin_pogonion line, not an approximate/eyeballed point --
        verified by checking it's collinear with the two E-line endpoints."""
        metrics, points, landmarks_px = profile_data
        e_line = next(m for m in metrics if m.metric_id == "e_line_upper_lip")
        annotation = build_annotation("e_line_upper_lip", e_line, points, landmarks_px)
        by_name = {p.name: p for p in annotation.points}
        foot = next(p for n, p in by_name.items() if n.startswith("e_line_foot"))
        a, b = points.nose_tip, points.chin_pogonion
        # cross product of (b-a) and (foot-a) must be ~0 for collinearity
        cross = (b[0] - a[0]) * (foot.y - a[1]) - (b[1] - a[1]) * (foot.x - a[0])
        line_length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        assert abs(cross) / line_length < 1.0  # within 1px of the line

    def test_profile_core_metric_annotation_points_exactly_match_raw_formula_dependencies(self, profile_data):
        """Phase 26: generic, code-level annotation<->measurement consistency
        proof for every scored profile CORE metric that goes through the
        generic _ANGLE_LINE_PAIRS/_OFFSET_LINE_PAIRS path (gonial_angle is
        excluded -- it uses its own dynamic per-photo side-selection branch,
        already covered by test_gonial_angle_annotation_uses_the_same_side_the_score_used
        above). Points shown to the user must be EXACTLY the set of points
        MetricDefinition.dependencies declares (the same set raw_fn reads off
        the `points` object) -- no fewer, no more, no substitutes.

        lower_face_ratio is ALSO excluded (Phase 29): its denominator is a
        hairline point resolved on the fly from a separate segmentation
        model, not a FaceReferencePoints field -- dependencies correctly
        lists brow_left/brow_right/nose_tip (used to pick which side's
        forehead to anchor the hairline search on, see
        metric_registry._raw_lower_face_ratio) even though the annotation
        deliberately draws only the real, drawable numerator segment
        (subnasale-chin_menton) -- see annotation.py's dedicated
        lower_face_ratio branch for why re-running segmentation just to
        draw a denominator line isn't justified for a folklore-tier metric."""
        from cv_pipeline.metric_registry import REGISTRY

        metrics, points, landmarks_px = profile_data
        by_id = {m.metric_id: m for m in metrics}
        checked = 0
        for definition in REGISTRY:
            if definition.metric_id in ("gonial_angle", "lower_face_ratio") or not definition.include_in_score:
                continue
            if definition.view != "profile" or not definition.dependencies:
                continue
            result = by_id.get(definition.metric_id)
            if result is None or result.raw_value is None:
                continue
            annotation = build_annotation(definition.metric_id, result, points, landmarks_px)
            assert annotation is not None, f"{definition.metric_id}: expected an annotation, got None"
            annotated_names = {p.name for p in annotation.points if not p.name.startswith("e_line_foot")}
            assert annotated_names == set(definition.dependencies), (
                f"{definition.metric_id}: annotation points {annotated_names} != "
                f"raw_fn dependencies {set(definition.dependencies)}"
            )
            checked += 1
        assert checked >= 3, "expected to have checked nasolabial_angle + both e_line metrics at minimum"

    def test_lip_ratio_points_carry_russian_labels(self, profile_data):
        metrics, points, landmarks_px = profile_data
        lip_ratio = next((m for m in metrics if m.metric_id == "lip_ratio"), None)
        if lip_ratio is None:
            pytest.skip("lip_ratio has no result on this photo (view mismatch)")
        annotation = build_annotation("lip_ratio", lip_ratio, points, landmarks_px)
        assert annotation is not None
        for p in annotation.points:
            assert p.label_ru
