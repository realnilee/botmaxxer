"""Draws the exact lines/points each metric is measured from directly onto a
copy of the source photo, numbered to match the report's metric table rows.

Every line drawn here comes from the same point-selection helpers the
scoring functions use (eye_corner_points, gonial_angle_points,
symmetry_midline_x, craniovertebral_angle_points, nasolabial_angle_points,
face_shape_band_points) -- not redrawn approximations -- so what the user
sees on the photo is guaranteed to match what was actually measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cv_pipeline.face_shape import face_shape_band_points
from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, RIGHT_EYE_INDICES
from cv_pipeline.metrics_body import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    _visible,
    _visible_side_shoulder_ankle,
    craniovertebral_angle_points,
)
from cv_pipeline.metrics_face import (
    eye_corner_points,
    facial_convexity_points,
    gonial_angle_points,
    nasolabial_angle_points,
    symmetry_midline_x,
)
from cv_pipeline.popular_ratios import (
    _profile_face_height,
    brow_point,
    e_line_points,
    eye_spacing_points,
    face_length_width_points,
    lip_ratio_points,
    nose_mouth_points,
    subnasale_point,
)

MARKER_COLOR = (60, 60, 235)  # BGR: red-orange -- evidence-graded metrics
BAND_COLOR = (200, 130, 20)  # BGR: blue -- face-shape bands
POPULAR_COLOR = (200, 60, 190)  # BGR: pink/magenta -- popular/folklore ratios
LINE_THICKNESS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Marker:
    number: int
    label: str
    anchor_px: tuple[float, float]  # where the numbered circle is drawn
    color: tuple[int, int, int] = MARKER_COLOR  # badge color, matches its line's color


def _draw_number_badge(image: np.ndarray, number: int, at: tuple[float, float], color=MARKER_COLOR) -> None:
    x, y = int(at[0]), int(at[1])
    radius = 22
    cv2.circle(image, (x, y), radius, (255, 255, 255), -1)
    cv2.circle(image, (x, y), radius, color, 3)
    text = str(number)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.9, 2)
    cv2.putText(image, text, (x - tw // 2, y + th // 2), FONT, 0.9, color, 2, cv2.LINE_AA)


def _draw_line(image: np.ndarray, a, b, color=MARKER_COLOR, thickness=LINE_THICKNESS) -> None:
    cv2.line(image, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thickness, cv2.LINE_AA)


def annotate_face_photo(image_bgr: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, list[Marker]]:
    """FRONT-photo annotations. Numbering: 1=symmetry, 2=canthal tilt L,
    3=canthal tilt R, 4=skin homogeneity region, 5=forehead width,
    6=cheekbone width, 7=jaw width (the three bands classify face shape).

    Gonial angle and nasolabial angle are drawn on the PROFILE photo instead
    (annotate_profile_photo) -- gonial angle is clinically measured from a
    profile view (dossier sec.1), and nasolabial angle only exists as a
    profile-view measurement, so showing them here would mix a
    frontal-projection reading with numbers the literature doesn't describe
    that way.
    """
    out = image_bgr.copy()
    markers: list[Marker] = []

    midline_x = symmetry_midline_x(landmarks_px)
    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    y_top, y_bottom = float(oval[:, 1].min()), float(oval[:, 1].max())
    cv2.line(out, (int(midline_x), int(y_top)), (int(midline_x), int(y_bottom)), MARKER_COLOR, 2, cv2.LINE_AA)
    markers.append(Marker(1, "Симметрия (осевая линия)", (midline_x, y_top - 10)))

    for number, label, eye_indices in (
        (2, "Канторальный тилt слева", LEFT_EYE_INDICES),
        (3, "Канторальный тилt справа", RIGHT_EYE_INDICES),
    ):
        inner, outer = eye_corner_points(landmarks_px, eye_indices, midline_x)
        _draw_line(out, inner, outer)
        markers.append(Marker(number, label, tuple(outer)))

    hull = cv2.convexHull(oval.astype(np.int32))
    cv2.polylines(out, [hull], isClosed=True, color=MARKER_COLOR, thickness=1, lineType=cv2.LINE_AA)
    markers.append(Marker(4, "Зона оценки кожи", (float(oval[:, 0].min()), float(oval[:, 1].mean()))))

    bands = face_shape_band_points(landmarks_px)
    for number, label, key in ((5, "Ширина лба", "forehead"), (6, "Ширина скул", "cheekbone"), (7, "Ширина челюсти", "jaw")):
        left, right = bands[key]
        _draw_line(out, left, right, color=BAND_COLOR, thickness=2)
        markers.append(Marker(number, label, tuple(right), color=BAND_COLOR))

    # --- popular/folklore ratios (pink) ---
    top, bottom, left, right = face_length_width_points(landmarks_px)
    _draw_line(out, top, bottom, color=POPULAR_COLOR)
    _draw_line(out, left, right, color=POPULAR_COLOR)
    markers.append(Marker(8, "Золотое сечение лица", tuple(top), color=POPULAR_COLOR))

    brow, subnasale = brow_point(landmarks_px), subnasale_point(landmarks_px)
    face_left_x, face_right_x = float(oval[:, 0].min()), float(oval[:, 0].max())
    for y in (brow[1], subnasale[1]):
        cv2.line(out, (int(face_left_x), int(y)), (int(face_right_x), int(y)), POPULAR_COLOR, 2, cv2.LINE_AA)
    markers.append(Marker(9, "Трети лица / мидфейс / fWHR", (face_right_x, float(brow[1])), color=POPULAR_COLOR))

    left_inner, _left_outer, right_inner, _right_outer = eye_spacing_points(landmarks_px)
    _draw_line(out, left_inner, right_inner, color=POPULAR_COLOR)
    markers.append(Marker(10, "Расстояние между глазами", tuple(left_inner), color=POPULAR_COLOR))

    nose_left, nose_right, mouth_left, mouth_right = nose_mouth_points(landmarks_px)
    _draw_line(out, nose_left, nose_right, color=POPULAR_COLOR, thickness=2)
    _draw_line(out, mouth_left, mouth_right, color=POPULAR_COLOR, thickness=2)
    markers.append(Marker(11, "Ширина носа и рта", tuple(mouth_right), color=POPULAR_COLOR))

    lip_top, lip_bottom, _lip_l, _lip_r, _seam_y = lip_ratio_points(landmarks_px)
    _draw_line(out, lip_top, lip_bottom, color=POPULAR_COLOR)
    markers.append(Marker(12, "Пропорции губ", tuple(lip_bottom), color=POPULAR_COLOR))

    for m in markers:
        _draw_number_badge(out, m.number, m.anchor_px, color=m.color)

    return out, markers


def annotate_profile_photo(
    image_bgr: np.ndarray, landmarks_px: np.ndarray, *, show_gonial: bool
) -> tuple[np.ndarray, list[Marker]]:
    """PROFILE-photo annotations. Numbering: 1=nasolabial angle (always, if
    computable), 2=gonial angle near side, 3=gonial angle far side (both
    only if show_gonial -- suppressed the same way as the front photo when
    facial hair is detected, dossier addendum)."""
    out = image_bgr.copy()
    markers: list[Marker] = []

    try:
        nose_tip, subnasale, upper_lip = nasolabial_angle_points(landmarks_px)
        _draw_line(out, subnasale, nose_tip)
        _draw_line(out, subnasale, upper_lip)
        # anchor at nose_tip, not the subnasale vertex: both lines meet at
        # subnasale and are short (confirmed on a real photo -- a badge
        # centered on the vertex hid most of the shorter subnasale->upper_lip
        # segment underneath it). nose_tip is an open, uncrowded endpoint.
        markers.append(Marker(1, "Носогубный угол", tuple(nose_tip)))
    except ValueError:
        pass

    if show_gonial:
        for number, label, side in ((2, "Гониальный угол (сторона A)", "left"), (3, "Гониальный угол (сторона B)", "right")):
            try:
                gonion, ramus_ref, chin = gonial_angle_points(landmarks_px, side=side)
            except ValueError:
                continue
            _draw_line(out, ramus_ref, gonion)
            _draw_line(out, gonion, chin)
            markers.append(Marker(number, label, tuple(gonion)))

    try:
        nose_tip, chin, upper_lip, lower_lip = e_line_points(landmarks_px)
        _draw_line(out, nose_tip, chin, color=POPULAR_COLOR, thickness=2)
        cv2.circle(out, (int(upper_lip[0]), int(upper_lip[1])), 4, POPULAR_COLOR, -1)
        cv2.circle(out, (int(lower_lip[0]), int(lower_lip[1])), 4, POPULAR_COLOR, -1)
        markers.append(Marker(4, "Профиль губ (E-line)", tuple(chin), color=POPULAR_COLOR))
    except ValueError:
        pass

    try:
        brow, subnasale, chin = facial_convexity_points(landmarks_px)
        _draw_line(out, brow, subnasale)
        _draw_line(out, subnasale, chin)
        markers.append(Marker(5, "Выпуклость профиля", tuple(brow)))
    except ValueError:
        pass

    try:
        nose_tip, chin, _face_h = _profile_face_height(landmarks_px)
        _draw_line(out, nose_tip, chin, color=POPULAR_COLOR, thickness=2)
        markers.append(Marker(6, "Филтрум / подбородок / нижняя треть", tuple(chin), color=POPULAR_COLOR))
    except ValueError:
        pass

    for m in markers:
        _draw_number_badge(out, m.number, m.anchor_px, color=m.color)

    return out, markers


def annotate_body_front_photo(image_bgr: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, list[Marker]]:
    """Numbering: 1=shoulder line (width + tilt), 2=hip line (width + tilt)."""
    out = image_bgr.copy()
    markers: list[Marker] = []

    ls, rs = landmarks_px[LEFT_SHOULDER, :2], landmarks_px[RIGHT_SHOULDER, :2]
    lh, rh = landmarks_px[LEFT_HIP, :2], landmarks_px[RIGHT_HIP, :2]

    _draw_line(out, ls, rs)
    markers.append(Marker(1, "Ширина плеч / наклон плеч", ((ls[0] + rs[0]) / 2, ls[1] - 10)))

    _draw_line(out, lh, rh)
    markers.append(Marker(2, "Ширина бёдер / наклон таза", ((lh[0] + rh[0]) / 2, lh[1] + 30)))

    if all(_visible(landmarks_px, idx) for idx in (LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST)):
        le, lw = landmarks_px[LEFT_ELBOW, :2], landmarks_px[LEFT_WRIST, :2]
        re, rw = landmarks_px[RIGHT_ELBOW, :2], landmarks_px[RIGHT_WRIST, :2]
        _draw_line(out, ls, le, color=POPULAR_COLOR, thickness=2)
        _draw_line(out, le, lw, color=POPULAR_COLOR, thickness=2)
        _draw_line(out, rs, re, color=POPULAR_COLOR, thickness=2)
        _draw_line(out, re, rw, color=POPULAR_COLOR, thickness=2)
        markers.append(Marker(3, "Симметрия и пропорции рук", tuple(lw), color=POPULAR_COLOR))

    for m in markers:
        _draw_number_badge(out, m.number, m.anchor_px, color=m.color)
    return out, markers


def annotate_body_side_photo(image_bgr: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, list[Marker]]:
    """Numbering: 1=craniovertebral angle, 2=standing lean (plumb line),
    3=knee plumb offset (both 2/3 need the ankle in frame -- often not the
    case for torso-framed photos, confirmed on the real test photo)."""
    out = image_bgr.copy()
    markers: list[Marker] = []
    try:
        shoulder_idx, ear_idx = craniovertebral_angle_points(landmarks_px)
        shoulder = landmarks_px[shoulder_idx, :2]
        ear = landmarks_px[ear_idx, :2]
        _draw_line(out, shoulder, ear)
        # horizontal reference line from the shoulder, for visual context
        ref_end = (shoulder[0] + abs(ear[0] - shoulder[0]), shoulder[1])
        cv2.line(out, (int(shoulder[0]), int(shoulder[1])), (int(ref_end[0]), int(ref_end[1])), (180, 180, 180), 2, cv2.LINE_AA)
        markers.append(Marker(1, "Краниовертебральный угол", tuple(ear)))
    except ValueError:
        pass

    try:
        shoulder_idx, ankle_idx = _visible_side_shoulder_ankle(landmarks_px)
        shoulder = landmarks_px[shoulder_idx, :2]
        ankle = landmarks_px[ankle_idx, :2]
        _draw_line(out, shoulder, ankle, color=BAND_COLOR)
        cv2.line(out, (int(shoulder[0]), int(shoulder[1])), (int(shoulder[0]), int(ankle[1])), (180, 180, 180), 2, cv2.LINE_AA)
        markers.append(Marker(2, "Наклон тела (отвес)", tuple(ankle), color=BAND_COLOR))
    except ValueError:
        pass

    for hip_idx, knee_idx, ankle_idx in ((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)):
        if _visible(landmarks_px, hip_idx) and _visible(landmarks_px, knee_idx) and _visible(landmarks_px, ankle_idx):
            hip, knee, ankle = landmarks_px[hip_idx, :2], landmarks_px[knee_idx, :2], landmarks_px[ankle_idx, :2]
            _draw_line(out, hip, ankle, color=BAND_COLOR)
            cv2.circle(out, (int(knee[0]), int(knee[1])), 5, POPULAR_COLOR, -1)
            markers.append(Marker(3, "Положение колена", tuple(knee), color=POPULAR_COLOR))
            break

    for m in markers:
        _draw_number_badge(out, m.number, m.anchor_px, color=m.color)
    return out, markers
