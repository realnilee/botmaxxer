"""Centralized anatomical reference-point resolver.

PROBLEM THIS SOLVES (docs/05_technical_audit.md, docs/06_face_engine_redesign.md
sec.3): before this module, 'chin', 'subnasale', 'nose_tip', 'gonion', 'brow'
etc. were each independently re-derived -- often with subtly different logic
-- across metrics_face.py, popular_ratios.py, and face_shape.py (6+ call
sites for 'chin' alone). A single noisy landmark then silently propagated
into every metric that happened to re-derive it. This module computes every
anatomical reference point exactly ONCE per (aligned) landmark set, so every
metric that needs 'chin' gets the identical point, and a dependency report
can be built by inspecting which fields a metric reads instead of re-parsing
function internals.

TWO DISTINCT 'CHIN' POINTS, ON PURPOSE -- empirically verified, not assumed.
Overlaying candidate points on a real profile test photo (see chat history)
showed the face oval's bottom-most point ("menton", max-y) sits visibly
BEHIND the true forward-most point of the chin ("pogonion"). The pre-Phase-2
code used menton everywhere, including for facial_convexity_angle and the
E-line, both of which are PROJECTION metrics that need pogonion -- conflating
them was an unverified assumption, not a deliberate choice, and produced an
implausible convexity angle (132.7 deg on the test photo vs. the ~140-156 deg
this module now measures depending on which chin point is used, see
docs/06_face_engine_redesign.md sec.14). menton remains correct for vertical-
proportion metrics (chin_height_ratio, lower_face_ratio, gonial angle).

GLABELLA / NASION: also verified on the same real photo, not guessed.
GLABELLA_INDEX (MediaPipe canonical mesh index 9) sits on the forehead
directly above NASION_INDEX (168), which itself sits exactly in the visible
concavity between the brow ridge and the nasal bridge -- consistent with the
clinical definitions (glabella = forehead prominence above the brows; nasion
= root of the nose). The previous code's 'brow' proxy (topmost eyebrow-arch
point) was anatomically a different landmark (brow ridge, not glabella) and
sat further posterior; the earlier-documented failure of "topmost
NOSE_INDICES point" as a nasion proxy (implausible nasofrontal angle in an
earlier, unrelated experiment) was re-tested here in isolation and found to
be a reasonable nasion location on its own -- the earlier problem was in how
that point was combined with a degenerate glabella proxy, not the point
itself.

LABIOMENTAL SULCUS (for the new mentolabial-angle metric): the face-oval
contour alone is too sparse in the chin region to find this concavity
reliably (empirically confirmed -- see chat history, a same-approach search
restricted to FACE_OVAL_INDICES returned a degenerate 1-point band). This
module instead searches the FULL landmark cloud (all ~478 points, not just
the oval subset) within a local bounding box between the lower lip and the
chin. Confidence for this point (and anything derived from it) should be
capped when facial hair is detected -- the same beard-obscures-jawline
problem that already applies to gonial angle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from cv_pipeline.alignment import eye_centers
from cv_pipeline.geometry import distance, robust_extreme_point
from cv_pipeline.landmarks import (
    FACE_OVAL_INDICES,
    LEFT_EYE_INDICES,
    LEFT_EYEBROW_INDICES,
    LIPS_INDICES,
    NOSE_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_EYEBROW_INDICES,
)

View = Literal["front", "profile", "three_quarter"]

# Empirically verified against a real profile test photo -- see module
# docstring. Not a hand-guessed index: chosen after visualizing ~20 forehead-
# region candidates and picking the one anatomically consistent with
# glabella sitting directly above nasion.
GLABELLA_INDEX = 9
NASION_INDEX = 168

# Phase 30 fix: cheekbone_left/right used to be resolved via
# _band_extreme_points (widest point of the sparse FACE_OVAL_INDICES
# contour within a 0.35-0.55 face-height y-band) -- found, via real user
# reports on deployed photos plus a targeted visual audit on 2 real front
# photos (test_photos/front.jpg, and a second real photo added for this
# fix), to systematically land near the temple/outer-eye-corner area
# instead of the actual zygomatic prominence (which sits lower, roughly
# level with the eye's lower rim / nose ala). Root cause: FACE_OVAL_INDICES
# is a sparse ~36-point boundary contour, and the 0.35-0.55 band on it can
# be nearly empty or dominated by points from outside the true cheekbone
# region, with _band_extreme_points falling back to the whole band/oval
# when a side is empty (see that function's own docstring) -- a genuinely
# wrong point, not a precision tradeoff.
#
# Fixed the same way GLABELLA_INDEX/NASION_INDEX above already are: a
# single fixed landmark from the FULL 468-point mesh (not the sparse oval
# subset), chosen after a visual scan of the lateral mid-face zone on 2
# real front photos landed consistently on the true cheekbone prominence,
# then verified as an EXACT mirror pair (not a guessed number) via
# MediaPipe's own published canonical_face_model.obj 3D topology --
# reflecting vertex 345's (x,y,z) across the x=0 midsagittal plane lands
# on vertex 116 with zero residual distance, confirming they are the same
# anatomical point on opposite sides of the canonical face mesh.
# CHEEKBONE_LEFT_INDEX/CHEEKBONE_RIGHT_INDEX follow this file's own
# image-space left/right convention (x < midline_x = "left"), same as
# _band_extreme_points and jaw_left/right/forehead_left/right below.
CHEEKBONE_LEFT_INDEX = 116
CHEEKBONE_RIGHT_INDEX = 345

# Phase 31 (same 71/75-photo human-annotation ground truth as gonion's
# fix): brow_left/right used to be argmin(y) over LEFT_EYEBROW_INDICES/
# RIGHT_EYEBROW_INDICES raw landmarks (no top-k averaging, unlike nearly
# every other point in this module -- the same class of instability
# Phase 3.5 already found and fixed for lip_top). On real profile photos
# this measured a median dx=+11.8% of face height TOO ANTERIOR (toward
# the nose) vs. the human-clicked brow on 73% of photos, while dy was
# already accurate (+0.6% median) -- the topmost-y point of the brow arch
# is not the same point a human identifies as "the brow" in a profile
# silhouette. A numeric search over all 468 mesh landmarks found index 52
# at 10.4% median error (vs 16.2% for the old method) -- visually
# confirmed on multiple real photos to sit on the visible brow ridge
# where the old method's point sat forward of it, toward the forehead/
# nose-bridge area. Its exact mirror (canonical_face_model.obj, zero
# residual, confirmed round-trip) is landmark 282.
#
# UNLIKE CHEEKBONE_LEFT/RIGHT_INDEX above, this pair is NOT keyed by
# image-space midline_x -- empirically checked (20/20 real photos, see
# git history for the script) that landmark 52 always lands on the SAME
# side as nose_tip (i.e. the anterior/visible side of a profile photo,
# whichever image-space side that happens to be for a given photo's
# framing), not a fixed "canonical left" independent of pose. This
# matches how _anterior_sign/_raw_gonial_angle already select a side on
# profile photos -- see _resolve_brow below.
BROW_ANTERIOR_INDEX = 52
BROW_POSTERIOR_INDEX = 282


def _symmetry_midline_x(landmarks_px: np.ndarray) -> float:
    return float(landmarks_px[FACE_OVAL_INDICES, 0].mean())


def _eye_corner_points(landmarks_px: np.ndarray, eye_indices: list[int], midline_x: float) -> tuple[np.ndarray, np.ndarray]:
    eye_points = landmarks_px[eye_indices, :2]
    dist_to_midline = np.abs(eye_points[:, 0] - midline_x)
    inner = eye_points[int(np.argmin(dist_to_midline))]
    outer = eye_points[int(np.argmax(dist_to_midline))]
    return inner, outer


def _band_extreme_points(oval_px: np.ndarray, y_min: float, y_max: float, midline_x: float, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Phase 24 audit note: "left"/"right" here means IMAGE-SPACE (x <
    midline_x = "left"), NOT the anatomical/subject's-own-left convention
    MediaPipe's LEFT_EYE_INDICES/RIGHT_EYE_INDICES (and therefore this
    module's eye_left_*/brow_left/brow_right fields) use. Confirmed on the
    real front test photo: eye_left_inner sits on the subject's own left
    eye (image-RIGHT side, mirror convention -- matches MediaPipe), while
    jaw_left/cheekbone_left/forehead_left (all built via this function)
    sit on image-LEFT instead. This is a genuine internal naming
    inconsistency between the two point-resolution strategies -- but every
    metric that consumes jaw_left/right or cheekbone_left/right computes a
    symmetric WIDTH (distance(left, right)), which is identical regardless
    of which physical side each name points at, and every annotation label
    for these fields is already side-neutral ("Линия челюсти", "Скула" --
    see annotation.py's _POINT_LABEL_RU) -- so this has zero effect on any
    current score or displayed claim. Flagged here rather than silently
    left for the next person to rediscover; not renamed this phase because
    doing so would touch every dependency tuple, annotation table, and
    (via historical Annotation.points[].name) persisted SQLite records for
    a change with no correctness or UX benefit today -- a real fix would
    need its own justification if a future metric ever needs a genuinely
    side-specific jaw/cheekbone/forehead point.

    Phase 6A bugfix: a narrow y-band can contain very few oval points
    (observed on a real front photo: the cheekbone band held only 5 points,
    3 on the left side and just 2 on the right) -- robust_extreme_point's
    top-k averaging then has nowhere left to draw its 3rd "rightmost" point
    from except a LEFT-side point, silently pulling the returned 'right'
    point ~285px toward the midline (a genuinely wrong point, not a
    precision/stability tradeoff). Splitting the band by midline_x BEFORE
    averaging -- the same side-masking pattern already used for
    gonion/ramus below -- guarantees left/right never cross the midline,
    regardless of how few points end up on one side."""
    band = oval_px[(oval_px[:, 1] >= y_min) & (oval_px[:, 1] <= y_max)]
    if len(band) < 2:
        band = oval_px
    left_candidates = band[band[:, 0] < midline_x]
    right_candidates = band[band[:, 0] >= midline_x]
    if len(left_candidates) == 0:
        left_candidates = band
    if len(right_candidates) == 0:
        right_candidates = band
    left = robust_extreme_point(left_candidates, -left_candidates[:, 0], k=min(k, len(left_candidates)))
    right = robust_extreme_point(right_candidates, right_candidates[:, 0], k=min(k, len(right_candidates)))
    return left, right


def _anterior_sign(landmarks_px: np.ndarray, nose_indices: list[int], oval_center_x: float) -> float:
    """+1 if the face's anterior (forward-facing) direction is toward larger
    x in this photo, -1 if toward smaller x. Derived from which side the
    nose protrudes toward relative to the oval's horizontal center -- avoids
    hardcoding an assumed profile-facing direction (a left-facing and a
    right-facing profile photo are equally valid uploads)."""
    nose_pts = landmarks_px[nose_indices, :2]
    protrusion = np.abs(nose_pts[:, 0] - oval_center_x)
    nose_tip = nose_pts[int(np.argmax(protrusion))]
    return 1.0 if nose_tip[0] >= oval_center_x else -1.0


_LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION = 0.13


def _labiomental_sulcus(
    landmarks_px: np.ndarray,
    lip_bottom: np.ndarray,
    chin_pogonion: np.ndarray,
    anterior_sign: float,
    face_scale_reference: float,
    face_width: float,
) -> Optional[np.ndarray]:
    """Full-cloud search for the concavity between the lower lip and the
    chin -- see module docstring for why FACE_OVAL_INDICES alone isn't
    enough. Returns None if too few points fall in the search window (e.g.
    an unusual crop) rather than returning a degenerate/garbage point.

    `face_scale_reference` (nose_tip-to-chin_pogonion distance, an already-
    used profile "face size" quantity, see e_line/philtrum) sets the search
    margin AS A FRACTION OF FACE SIZE. Phase 3.75 finding/bugfix: the
    previous version added a FIXED 60px margin regardless of face size, so
    pure image scaling (zero change to the actual face) changed which
    candidate points fell inside the window and moved the resulting angle
    by several degrees -- confirmed via a dedicated scale-perturbation test
    (see tests/test_mentolabial_robustness.py). The margin below (8% of
    face_scale_reference) is a heuristic proportion, not independently
    calibrated against a labeled dataset -- picked to keep the window
    roughly comparable in size to what the old fixed-60px version covered
    on the one real test photo available, while now scaling correctly.

    Phase 31 (same 74-photo human-annotation ground truth as gonion/brow's
    fixes): the "most concave/posterior point in the band" criterion below
    is directionally correct (dy vs. a human's click was already accurate,
    median +1.4% of face height) but consistently found a point TOO FAR
    POSTERIOR -- median dx=-10.8% of face height, on 100% of 74 photos (no
    exceptions, the strongest single-direction bias found in this whole
    calibration pass). A human apparently identifies "the sulcus" closer
    to the visible fold near the lip, not the single most-recessed point
    the search window can find. A swept anterior-direction correction
    (0.00-0.19 of face width) found a smooth minimum at 0.13 (5.0% median
    error, down from 11.9%) -- see
    _LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION above.
    """
    all_pts = landmarks_px[:, :2]
    y_lo, y_hi = sorted([lip_bottom[1], chin_pogonion[1]])
    margin = 0.08 * face_scale_reference
    x_span = abs(lip_bottom[0] - chin_pogonion[0]) + margin
    x_lo = min(lip_bottom[0], chin_pogonion[0]) - x_span
    x_hi = max(lip_bottom[0], chin_pogonion[0]) + x_span
    band = all_pts[(all_pts[:, 1] >= y_lo) & (all_pts[:, 1] <= y_hi) & (all_pts[:, 0] >= x_lo) & (all_pts[:, 0] <= x_hi)]
    if len(band) < 4:
        return None
    # the sulcus is the LEAST anterior (most concave) point in the band
    posterior_score = -anterior_sign * band[:, 0]
    raw = robust_extreme_point(band, posterior_score, k=min(3, len(band)))
    correction = _LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION * face_width
    corrected_x = raw[0] + anterior_sign * correction
    return np.array([corrected_x, raw[1]])


@dataclass(frozen=True)
class FaceReferencePoints:
    view: View
    midline_x: float

    eye_left_inner: np.ndarray
    eye_left_outer: np.ndarray
    eye_right_inner: np.ndarray
    eye_right_outer: np.ndarray
    eye_left_center: np.ndarray
    eye_right_center: np.ndarray

    brow_left: np.ndarray
    brow_right: np.ndarray
    glabella: np.ndarray
    nasion: np.ndarray

    nose_tip: np.ndarray
    subnasale: np.ndarray

    mouth_left: np.ndarray
    mouth_right: np.ndarray
    lip_top: np.ndarray
    lip_bottom: np.ndarray
    lip_seam_y: float

    chin_menton: np.ndarray
    chin_pogonion: Optional[np.ndarray]  # profile-only projection point, see module docstring
    labiomental_sulcus: Optional[np.ndarray]  # profile-only, may be None if not resolvable

    gonion_left: np.ndarray
    gonion_right: np.ndarray
    ramus_ref_left: np.ndarray
    ramus_ref_right: np.ndarray

    jaw_left: np.ndarray
    jaw_right: np.ndarray
    cheekbone_left: np.ndarray
    cheekbone_right: np.ndarray
    forehead_left: np.ndarray
    forehead_right: np.ndarray

    # Phase 27: the GLOBAL (unrestricted, whole-oval) extreme points -- NOT
    # the band-restricted left/right pairs above. Phase 6A explicitly left
    # these unbuilt ("per explicit product instruction we do not invent a
    # new reference point just to manufacture an annotation") because at the
    # time nothing needed them; Phase 27 needs them for golden_ratio_face's
    # length/width construction (face-oval top-to-bottom / left-to-right),
    # which is exactly the "3 independent directions" gap that decision
    # flagged. chin_menton already IS the correct bottom point (oval max-y,
    # same robust_extreme_point construction) -- not duplicated here.
    oval_top: np.ndarray
    oval_left: np.ndarray
    oval_right: np.ndarray


def resolve_reference_points(landmarks_px: np.ndarray, view: View) -> FaceReferencePoints:
    """Computes every centralized anatomical reference point ONCE for this
    (already roll-aligned, see alignment.align_roll) landmark set.

    Profile-only points (chin_pogonion, labiomental_sulcus) are populated
    whenever geometrically resolvable regardless of the declared `view` --
    the caller (metric_registry) decides whether a profile-only metric
    should run based on `view`, this function just avoids silently returning
    garbage when the geometry doesn't support a point.
    """
    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    midline_x = _symmetry_midline_x(landmarks_px)

    eye_left_center, eye_right_center = eye_centers(landmarks_px)
    eye_left_inner, eye_left_outer = _eye_corner_points(landmarks_px, LEFT_EYE_INDICES, midline_x)
    eye_right_inner, eye_right_outer = _eye_corner_points(landmarks_px, RIGHT_EYE_INDICES, midline_x)

    oval_center_x = float(oval[:, 0].mean())
    anterior_sign = _anterior_sign(landmarks_px, NOSE_INDICES, oval_center_x)

    if view == "profile":
        # Phase 31: on a profile photo only ONE brow is genuinely visible,
        # and MediaPipe assigns its 468 mesh indices according to which
        # side the camera actually sees (not a pose-independent "canonical
        # left") -- see BROW_ANTERIOR_INDEX's own docstring above for the
        # 20/20-photo confirmation that landmark 52 always lands on the
        # SAME side as nose_tip. The argmin(y)-over-eyebrow-arch method
        # below is kept for front/three_quarter (where both brows are
        # genuinely independent points and this fixed-landmark pair
        # doesn't apply), matching every OTHER profile-specific branch in
        # this module (_anterior_sign-based side selection).
        brow_anterior = landmarks_px[BROW_ANTERIOR_INDEX, :2]
        brow_posterior = landmarks_px[BROW_POSTERIOR_INDEX, :2]
        # brow_left/brow_right stay IMAGE-SPACE labels (x < midline_x =
        # "left"), same convention as every other left/right pair in this
        # module (jaw_left/right, cheekbone_left/right, etc.) -- existing
        # consumers (e.g. metric_registry.py's lower_face_ratio, which
        # picks whichever of brow_left/brow_right sits on the posterior
        # side via its OWN nose_tip-vs-midline_x check) depend on this
        # convention, not on "whichever brow a human can see/click".
        # Which RAW LANDMARK (52 vs 282) actually lands close to a human's
        # brow click does NOT reliably correlate with midline_x comparison
        # (checked directly: both can land on the same side of midline_x
        # on a real profile photo, since the two brows sit close together
        # in x once foreshortened by profile projection) -- what DOES
        # predict the closer one with 100% accuracy on all 75 annotated
        # photos is anterior_sign alone (anterior_sign > 0 -> landmark 52
        # is the close one). So this assigns whichever LANDMARK is known
        # to be geometrically anterior/posterior to whichever LABEL
        # (brow_left/brow_right) is on that same image-space side --
        # anterior_sign > 0 means the anterior side is image-space RIGHT
        # (nose_tip sits right of midline_x), so brow_right = anterior,
        # brow_left = posterior in that case.
        if anterior_sign > 0:
            brow_left, brow_right = brow_posterior, brow_anterior
        else:
            brow_left, brow_right = brow_anterior, brow_posterior
    else:
        left_brow_pts = landmarks_px[LEFT_EYEBROW_INDICES, :2]
        right_brow_pts = landmarks_px[RIGHT_EYEBROW_INDICES, :2]
        brow_left = left_brow_pts[int(np.argmin(left_brow_pts[:, 1]))]
        brow_right = right_brow_pts[int(np.argmin(right_brow_pts[:, 1]))]

    glabella = landmarks_px[GLABELLA_INDEX, :2]
    nasion = landmarks_px[NASION_INDEX, :2]
    nose_pts = landmarks_px[NOSE_INDICES, :2]
    # robust_extreme_point (top-k mean, not raw argmax) is used for every
    # extremum-search point in this function -- Phase 2 originally applied it
    # only to gonion/cheekbone/jaw/forehead/menton/pogonion and left nose_tip/
    # subnasale/mouth_left/mouth_right/lip_top/lip_bottom on raw argmax.
    # Phase 3.5 robustness testing found this inconsistency causes a real bug:
    # lip_top (raw argmin-y) DISCONTINUOUSLY jumped to a different landmark
    # under a synthetic 2-degree roll perturbation on the real profile test
    # photo (from (1569,1614) to (1540,1619), an 29px jump for a rotation
    # that should move any single rigid point by only ~2-3px at that radius),
    # which alone produced a ~49-degree jump in nasolabial_angle even though
    # angle_at_vertex is mathematically rotation-invariant for a FIXED pair
    # of rays -- the instability was entirely in WHICH landmark got selected
    # as "the topmost lip point", not in the angle math. Applying the same
    # top-k averaging already used elsewhere closes this gap consistently.
    nose_tip = robust_extreme_point(nose_pts, anterior_sign * (nose_pts[:, 0] - oval_center_x), k=3)
    subnasale = robust_extreme_point(nose_pts, nose_pts[:, 1], k=3)

    lips_pts = landmarks_px[LIPS_INDICES, :2]
    mouth_left = robust_extreme_point(lips_pts, -lips_pts[:, 0], k=3)
    mouth_right = robust_extreme_point(lips_pts, lips_pts[:, 0], k=3)
    lip_top = robust_extreme_point(lips_pts, -lips_pts[:, 1], k=3)
    lip_bottom = robust_extreme_point(lips_pts, lips_pts[:, 1], k=3)
    lip_seam_y = float((mouth_left[1] + mouth_right[1]) / 2)

    chin_menton = robust_extreme_point(oval, oval[:, 1], k=3)
    # Phase 27: global (unrestricted) oval extremes -- same robust top-k
    # construction as chin_menton/nose_tip/etc, just without a band or side
    # mask, since golden_ratio_face genuinely wants "the single widest/
    # tallest point of the face outline," not a height-restricted proxy.
    oval_top = robust_extreme_point(oval, -oval[:, 1], k=3)
    oval_left = robust_extreme_point(oval, -oval[:, 0], k=3)
    oval_right = robust_extreme_point(oval, oval[:, 0], k=3)

    # pogonion: most-anterior point of the lower-face contour (below subnasale),
    # direction determined by anterior_sign so this works for either
    # left-facing or right-facing profile photos.
    lower_mask = oval[:, 1] > subnasale[1]
    lower_candidates = oval[lower_mask]
    if len(lower_candidates) >= 2:
        chin_pogonion = robust_extreme_point(lower_candidates, anterior_sign * lower_candidates[:, 0], k=3)
    else:
        chin_pogonion = None

    labiomental_sulcus = (
        _labiomental_sulcus(
            landmarks_px,
            lip_bottom,
            chin_pogonion,
            anterior_sign,
            distance(nose_tip, chin_pogonion),
            float(oval[:, 0].max() - oval[:, 0].min()),
        )
        if chin_pogonion is not None
        else None
    )

    face_length = float(oval[:, 1].max() - oval[:, 1].min())
    y_min_oval = float(oval[:, 1].min())
    # Phase 31 (real human-annotation ground truth, not visual guessing --
    # see scripts/annotation_tool/): 71 real VGGFace2 profile photos,
    # clicked by a human at the ACTUAL visible jaw angle, put the true
    # gonion at a median of 80.5% of oval height (p25=0.727, p75=0.895,
    # range 0.577-1.400 -- sometimes genuinely below the oval's own lowest
    # point). The Phase 23 gonion_band_mask threshold of 0.5 was
    # miscalibrated: on that same 71-photo set it systematically resolved
    # gonion ~21% of face height TOO HIGH (median dy=-21.3%, 92% of photos
    # biased the same direction, horizontal placement was fine at ~2%
    # median), i.e. every gonion in this codebase before this fix was
    # pulled toward the ramus/cheek region instead of the true jaw corner.
    # Moved the floor to 0.73 (the p25 of the human clicks, not the
    # median -- keeping the band's lower edge safely below most real
    # gonions rather than splitting the distribution in half) -- verified
    # this reduces the same 71-photo set's median dy bias from -21.3% to
    # single digits (see the Phase 31 calibration report, git history).
    # ramus_ref was NOT re-calibrated: its own human-click distribution
    # (median 0.416, p75=0.488) already matches the existing 0.2-0.5 band
    # closely, confirming that band was correct and the gonion floor was
    # the actual bug, not "wherever the two bands meet."
    gonion_band_mask = oval[:, 1] > (y_min_oval + face_length * 0.73)
    ramus_band_mask = (oval[:, 1] > (y_min_oval + face_length * 0.2)) & (oval[:, 1] <= (y_min_oval + face_length * 0.5))

    right_mask = oval[:, 0] > midline_x
    left_mask = oval[:, 0] < midline_x

    # k=2 (Phase 28 revision -- was k=8 from Phase 23, see git history for
    # the superseded rationale). Phase 23's k=8 choice was validated only
    # against ROLL-PERTURBATION JITTER on one real profile test photo
    # ("halves the jump to ~38-45px"), which is real but was never checked
    # against the OTHER thing k controls: how far averaging pulls the point
    # away from the true widest-point extremum. A 2026-08-21 audit (FFHQ
    # sample, 100 real front-view faces, see docs/06_face_engine_redesign.md
    # sec.34 for the full measurement) found k=8's jitter improvement over
    # k=1 is marginal (median 10.0px vs. 10.6px -- ~6% better) while its
    # offset from the true k=1 extremum is severe (median 94.4px) --
    # visually confirmed on multiple real photos: k=8's gonion/ramus_ref
    # collapses toward the mouth-corner/beard region instead of sitting at
    # the visible jaw angle near the ear. k=2 gives nearly all of k=8's
    # jitter benefit (median 10.4px, ~2% worse than k=8) at a fraction of
    # the extremum offset (median 16.4px vs. 94.4px) -- confirmed visually
    # to sit at the same anatomically-plausible position as k=1 across every
    # photo checked. Re-verified on this project's own real profile.jpg/
    # front.jpg test photos (the same photos Phase 23 used): gonial_angle
    # shifts only ~3 degrees between k=1/k=2/k=8 there (profile: 141.7 / 138.1
    # / 138.9), i.e. the profile-view geometry Phase 23 actually tuned k=8
    # for was never as k-sensitive as the front-view geometry this audit
    # tested -- k=2 is the better choice in BOTH views, not a regression for
    # either.
    # Phase 31 (same 71-photo human-annotation ground truth as
    # gonion_band_mask above): even after the vertical (y-band) fix, gonion
    # was still systematically ~10-14% of face height off HORIZONTALLY --
    # median dx=+10.6% of face height in the anterior direction (code too
    # close to the nose/mouth), on 83% of photos. A numeric search over
    # ALL 468 mesh landmarks for a fixed-index replacement did WORSE (best
    # single landmark: 21.7% median error) than this band+extreme-point
    # method even before this correction -- gonion is apparently too
    # anatomically variable across individuals for one fixed mesh index,
    # unlike cheekbone_left/right (see landmark 345/116 above). A swept
    # posterior-direction correction (0.00 to 0.19 of face width, step
    # 0.01) found a broad, non-sharp minimum around 0.14-0.17 (10.8-11.4%
    # median error, i.e. a real, if partial, fix, not a hair-trigger
    # overfit to one value) -- 0.16 is the exact minimum found.
    _GONION_POSTERIOR_CORRECTION_FRACTION = 0.16

    def _gonion(side_mask: np.ndarray) -> np.ndarray:
        candidates = oval[side_mask & gonion_band_mask]
        if len(candidates) == 0:
            candidates = oval[side_mask]
        raw = robust_extreme_point(candidates, np.abs(candidates[:, 0] - midline_x), k=min(2, len(candidates)))
        face_width = float(oval[:, 0].max() - oval[:, 0].min())
        correction = _GONION_POSTERIOR_CORRECTION_FRACTION * face_width
        # Shift POSTERIOR (away from the direction the face/nose points,
        # i.e. toward the back of the head/ear) -- NOT simply "toward
        # midline_x". anterior_sign (already resolved above from nose_tip
        # vs oval_center_x) is the correct, verified-by-measurement
        # direction reference here; comparing raw[0] against midline_x
        # directly was tried first and found to sometimes point the
        # correction the WRONG way (pushed the anterior_sign audit's own
        # 71-photo median error UP to 24.3% instead of down to 10.8% --
        # caught and fixed during that same calibration pass, not a
        # theoretical concern).
        corrected_x = raw[0] - anterior_sign * correction
        return np.array([corrected_x, raw[1]])

    def _ramus_ref(side_mask: np.ndarray) -> np.ndarray:
        candidates = oval[side_mask & ramus_band_mask]
        if len(candidates) == 0:
            # Fall back to "anything above the gonion band" (never the gonion
            # band itself) first -- guarantees ramus_ref can't degenerate
            # into the SAME point as gonion (which would make the gonial
            # angle's ramus arm a zero-length vector). Only fall back to the
            # whole side if even that is empty (pathological oval coverage).
            candidates = oval[side_mask & ~gonion_band_mask]
        if len(candidates) == 0:
            candidates = oval[side_mask]
        return robust_extreme_point(candidates, np.abs(candidates[:, 0] - midline_x), k=min(2, len(candidates)))  # see _gonion's k=2 comment above -- same reasoning

    gonion_right = _gonion(right_mask)
    gonion_left = _gonion(left_mask)
    ramus_ref_right = _ramus_ref(right_mask)
    ramus_ref_left = _ramus_ref(left_mask)

    y_min = y_min_oval
    forehead_left, forehead_right = _band_extreme_points(oval, y_min + face_length * 0.05, y_min + face_length * 0.25, midline_x)
    # Phase 30 fix: fixed mesh landmarks, not a band-extreme search on the
    # sparse oval contour -- see CHEEKBONE_LEFT_INDEX/CHEEKBONE_RIGHT_INDEX's
    # docstring above for why.
    cheekbone_left = landmarks_px[CHEEKBONE_LEFT_INDEX, :2]
    cheekbone_right = landmarks_px[CHEEKBONE_RIGHT_INDEX, :2]
    jaw_left, jaw_right = _band_extreme_points(oval, y_min + face_length * 0.75, y_min + face_length * 0.95, midline_x)

    return FaceReferencePoints(
        view=view,
        midline_x=midline_x,
        eye_left_inner=eye_left_inner,
        eye_left_outer=eye_left_outer,
        eye_right_inner=eye_right_inner,
        eye_right_outer=eye_right_outer,
        eye_left_center=eye_left_center,
        eye_right_center=eye_right_center,
        brow_left=brow_left,
        brow_right=brow_right,
        glabella=glabella,
        nasion=nasion,
        nose_tip=nose_tip,
        subnasale=subnasale,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        lip_top=lip_top,
        lip_bottom=lip_bottom,
        lip_seam_y=lip_seam_y,
        chin_menton=chin_menton,
        chin_pogonion=chin_pogonion,
        labiomental_sulcus=labiomental_sulcus,
        gonion_left=gonion_left,
        gonion_right=gonion_right,
        ramus_ref_left=ramus_ref_left,
        ramus_ref_right=ramus_ref_right,
        jaw_left=jaw_left,
        jaw_right=jaw_right,
        cheekbone_left=cheekbone_left,
        cheekbone_right=cheekbone_right,
        forehead_left=forehead_left,
        forehead_right=forehead_right,
        oval_top=oval_top,
        oval_left=oval_left,
        oval_right=oval_right,
    )
