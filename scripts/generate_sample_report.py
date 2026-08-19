"""Assemble a real PDF report from the 6 test photos using the full pipeline:
front + profile face analysis (evidence-graded + popular/TikTok ratios), body,
posture -- each with its own section score, plus an overall composite. See
report/pdf_report.py for why it's ReportLab, not the planned WeasyPrint, on
this Windows dev machine.

Run with: .venv\\Scripts\\python.exe scripts\\generate_sample_report.py
Output: output\\sample_report.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline.face_shape import HAIRSTYLE_ADVICE, classify_face_shape, compute_face_shape_ratios
from cv_pipeline.facial_hair import facial_hair_likely
from cv_pipeline.landmarks import LEFT_EYE_INDICES, RIGHT_EYE_INDICES, FaceLandmarkExtractor
from cv_pipeline.metrics_body import compute_body_metrics_from_front, compute_posture_from_side
from cv_pipeline.metrics_face import (
    canthal_tilt_degrees,
    compute_face_metrics,
    facial_convexity_angle,
    gonial_angle_estimate,
    nasolabial_angle_estimate,
)
from cv_pipeline.pose import PoseLandmarkExtractor
import cv_pipeline.popular_ratios as pr
from cv_pipeline.scoring import (
    SubScore,
    compute_composite_score,
    score_arm_symmetry,
    score_canthal_tilt,
    score_chin_height_ratio,
    score_craniovertebral_angle,
    score_eye_spacing,
    score_facial_convexity,
    score_facial_thirds,
    score_forearm_to_upperarm,
    score_fwhr,
    score_golden_ratio_face,
    score_gonial_angle,
    score_jaw_to_face_width,
    score_knee_plumb_offset,
    score_lip_ratio,
    score_lower_face_ratio,
    score_midface_ratio,
    score_nasolabial_angle,
    score_nose_mouth_ratio,
    score_philtrum_ratio,
    score_shoulder_to_hip,
    score_skin_homogeneity,
    score_standing_lean_angle,
    score_symmetry,
    score_tilt_symmetry,
    verdict_text_ru,
)
from report.annotate import (
    annotate_body_front_photo,
    annotate_body_side_photo,
    annotate_face_photo,
    annotate_profile_photo,
)
from report.pdf_report import MetricRow, ReportSection, build_pdf_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS = PROJECT_ROOT / "test_photos"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def _load(name: str):
    return cv2.imread(str(PHOTOS / name))


def _section_score(sub_scores: list[SubScore]) -> tuple[float | None, str]:
    composite = compute_composite_score(sub_scores)
    verdict = verdict_text_ru(composite.overall_0_100) if composite.overall_0_100 is not None else ""
    return composite.overall_0_100, verdict


def build_face_front_section(fm, shape_ratios, shape, advice, hunter, jaw_face_ratio):
    image_bgr = _load("front.jpg")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with FaceLandmarkExtractor() as extractor:
        result = extractor.extract(image_rgb)
    landmarks_px = result.pixel_coords()
    annotated, markers = annotate_face_photo(image_bgr, landmarks_px)

    golden = pr.golden_ratio_face(landmarks_px)
    thirds = pr.facial_thirds_ratio(landmarks_px)
    midface = pr.midface_ratio(landmarks_px)
    fwhr_v = pr.fwhr(landmarks_px)
    eye_sp = pr.eye_spacing_ratio(landmarks_px)
    nose_mouth = pr.nose_mouth_width_ratio(landmarks_px)
    lips = pr.lip_ratio(landmarks_px)

    sub_scores = [
        SubScore("symmetry", "Симметрия", score_symmetry(fm.symmetry_asymmetry), "weak"),
        SubScore("canthal", "Канторальный тилt", score_canthal_tilt((fm.canthal_tilt_left + fm.canthal_tilt_right) / 2), "moderate"),
        SubScore("skin", "Однородность кожи", score_skin_homogeneity(fm.skin_homogeneity), "strong"),
        SubScore("golden_face", "Золотое сечение лица", score_golden_ratio_face(golden), "folklore"),
        SubScore("thirds", "Трети лица", score_facial_thirds(thirds), "folklore"),
        SubScore("midface", "Мидфейс", score_midface_ratio(midface), "folklore"),
        SubScore("fwhr", "fWHR", score_fwhr(fwhr_v), "folklore"),
        SubScore("eye_spacing", "Глаза врозь", score_eye_spacing(eye_sp), "folklore"),
        SubScore("nose_mouth", "Рот/нос", score_nose_mouth_ratio(nose_mouth), "folklore"),
        SubScore("lip_ratio", "Губы", score_lip_ratio(lips), "folklore"),
        SubScore("jaw_face", "Точёная челюсть", score_jaw_to_face_width(jaw_face_ratio), "folklore"),
    ]
    score, verdict = _section_score(sub_scores)

    rows = [
        MetricRow("Симметрия лица", f"{fm.symmetry_asymmetry:.3f}", "weak",
                   "Почти всегда естественная особенность лица — не тренируется.", marker_number=1),
        MetricRow("Канторальный тилt слева", f"{fm.canthal_tilt_left:.1f}°", "moderate",
                   "Положительное значение = внешний уголок глаза приподнят.", marker_number=2),
        MetricRow("Канторальный тилt справа", f"{fm.canthal_tilt_right:.1f}°", "moderate",
                   "См. пояснение выше.", marker_number=3),
        MetricRow("Однородность кожи", f"{fm.skin_homogeneity:.1f}", "strong",
                   "Ежедневный SPF и мягкое очищение — главное, что реально работает.", marker_number=4),
        MetricRow("Ширина лба", f"{shape_ratios.forehead_width:.0f} px", "weak", "Для формы лица ниже.", marker_number=5),
        MetricRow("Ширина скул", f"{shape_ratios.cheekbone_width:.0f} px", "weak", "Для формы лица ниже.", marker_number=6),
        MetricRow("Ширина челюсти", f"{shape_ratios.jaw_width:.0f} px", "weak", "Для формы лица ниже.", marker_number=7),
        MetricRow("Золотое сечение лица", f"{golden:.2f}", "folklore", "Тренд-ориентир: φ ≈ 1.618.", marker_number=8),
        MetricRow("Трети лица / мидфейс / fWHR", f"{thirds:.2f} / {midface:.2f} / {fwhr_v:.2f}", "folklore",
                   "Три популярных бьюти-канона пропорций по одним линиям.", marker_number=9),
        MetricRow("Расстояние между глазами", f"{eye_sp:.2f}", "folklore", "Канон: промежуток ≈ ширине глаза.", marker_number=10),
        MetricRow("Ширина рта / носа", f"{nose_mouth:.2f}", "folklore", "Канон: рот шире носа ≈ в 1.5 раза.", marker_number=11),
        MetricRow("Пропорции губ", f"{lips:.2f}", "folklore", "Тренд \"золотые губы\" ≈ 1.6.", marker_number=12),
        MetricRow("Точёная челюсть", f"{jaw_face_ratio:.2f}", "folklore", "Узкая челюсть относительно скул — тренд \"острого\" овала."),
        MetricRow("Hunter eyes", "да" if hunter.is_hunter_eyes else "нет", "folklore",
                   f"Тилt {hunter.avg_canthal_tilt:+.1f}° + форма глаз {hunter.eye_aspect_ratio:.1f}."),
    ]

    free_text = [
        f"<b>Форма лица:</b> {shape}. <b>Причёска:</b> {'; '.join(advice['recommended'])}. "
        f"<b>Избегать:</b> {'; '.join(advice['avoid'])}.",
    ]

    return ReportSection(title="Лицо — анфас", image_bgr=annotated, markers=markers, rows=rows, free_text=free_text,
                          headline_score=score, headline_verdict=verdict)


def build_face_profile_section(has_beard: bool):
    image_bgr = _load("profile.jpg")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with FaceLandmarkExtractor() as extractor:
        result = extractor.extract(image_rgb)
    landmarks_px = result.pixel_coords()
    show_gonial = not has_beard
    annotated, markers = annotate_profile_photo(image_bgr, landmarks_px, show_gonial=show_gonial)

    nasolabial = nasolabial_angle_estimate(landmarks_px)
    gonial_left = gonial_angle_estimate(landmarks_px, side="left") if show_gonial else None
    gonial_right = gonial_angle_estimate(landmarks_px, side="right") if show_gonial else None
    upper_off, lower_off = pr.e_line_lip_offsets(landmarks_px)
    convexity = facial_convexity_angle(landmarks_px)
    philtrum = pr.philtrum_ratio(landmarks_px)
    chin_h = pr.chin_height_ratio(landmarks_px)
    lower_face = pr.lower_face_ratio(landmarks_px)

    sub_scores = [
        SubScore("nasolabial", "Носогубный угол", score_nasolabial_angle(nasolabial), "moderate"),
        SubScore("convexity", "Выпуклость профиля", score_facial_convexity(convexity), "moderate"),
        SubScore("philtrum", "Филтрум", score_philtrum_ratio(philtrum), "folklore"),
        SubScore("chin_h", "Высота подбородка", score_chin_height_ratio(chin_h), "folklore"),
        SubScore("lower_face", "Нижняя треть лица", score_lower_face_ratio(lower_face), "folklore"),
    ]
    if gonial_left is not None and gonial_right is not None:
        sub_scores.append(SubScore("gonial", "Гониальный угол", score_gonial_angle((gonial_left + gonial_right) / 2), "moderate"))
    score, verdict = _section_score(sub_scores)

    rows = [
        MetricRow("Носогубный угол", f"{nasolabial:.1f}°", "moderate",
                   "Ориентир 90-120°. Анатомическая особенность, не меняется тренировками.", marker_number=1),
        MetricRow("Гониальный угол (сторона A)",
                   f"{gonial_left:.1f}°" if gonial_left is not None else "не измерено", "moderate",
                   "Борода мешает измерить надёжно." if not show_gonial else
                   "Чёткость челюсти — в основном % жира на лице, не \"мьюинг\".",
                   marker_number=2 if show_gonial else None),
        MetricRow("Гониальный угол (сторона B)",
                   f"{gonial_right:.1f}°" if gonial_right is not None else "не измерено", "moderate",
                   "См. выше.", marker_number=3 if show_gonial else None),
        MetricRow("Профиль губ (E-line)", f"верх {upper_off:+.2f} / низ {lower_off:+.2f}", "folklore",
                   "Баланс губ относительно линии нос-подбородок.", marker_number=4),
        MetricRow("Выпуклость профиля", f"{convexity:.1f}°", "moderate",
                   "Общая \"плоскость\" профиля лоб-нос-подбородок.", marker_number=5),
        MetricRow("Филтрум", f"{philtrum:.3f}", "folklore", "Тренд \"короткий/длинный филтрум\".", marker_number=6),
        MetricRow("Высота подбородка", f"{chin_h:.2f}", "folklore", "Тренд \"сильный подбородок\"."),
        MetricRow("Нижняя треть лица", f"{lower_face:.2f}", "folklore", "Пропорция нижней трети профиля."),
    ]

    section = ReportSection(title="Лицо — профиль", image_bgr=annotated, markers=markers, rows=rows,
                             headline_score=score, headline_verdict=verdict)
    return section, nasolabial, gonial_left, gonial_right


def build_body_section():
    image_bgr = _load("body_front.jpg")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with PoseLandmarkExtractor() as extractor:
        result = extractor.extract(image_rgb)
    landmarks_px = result.pixel_coords()
    metrics = compute_body_metrics_from_front(landmarks_px)
    annotated, markers = annotate_body_front_photo(image_bgr, landmarks_px)

    sub_scores = []
    if metrics.shoulder_to_hip_ratio is not None:
        sub_scores.append(SubScore("shoulder_hip", "Плечи/бёдра", score_shoulder_to_hip(metrics.shoulder_to_hip_ratio), "folklore"))
    if metrics.shoulder_tilt_degrees is not None:
        sub_scores.append(SubScore("shoulder_tilt", "Наклон плеч", score_tilt_symmetry(metrics.shoulder_tilt_degrees), "moderate"))
    if metrics.pelvic_tilt_degrees is not None:
        sub_scores.append(SubScore("pelvic_tilt", "Наклон таза", score_tilt_symmetry(metrics.pelvic_tilt_degrees), "moderate"))
    if metrics.arm_length_symmetry is not None:
        sub_scores.append(SubScore("arm_sym", "Симметрия рук", score_arm_symmetry(metrics.arm_length_symmetry), "weak"))
    if metrics.forearm_to_upperarm_ratio is not None:
        sub_scores.append(SubScore("arm_ratio", "Пропорции руки", score_forearm_to_upperarm(metrics.forearm_to_upperarm_ratio), "folklore"))
    score, verdict = _section_score(sub_scores)

    rows = [
        MetricRow("Плечи / бёдра (V-тейпер)",
                   f"{metrics.shoulder_to_hip_ratio:.2f}" if metrics.shoulder_to_hip_ratio else "не измерено",
                   "folklore", "\"Золотое сечение тела\" 1.618 — маркетинг, не наука. Тренировки спины/дельт расширяют плечи."),
        MetricRow("Наклон плеч",
                   f"{metrics.shoulder_tilt_degrees:.1f}°" if metrics.shoulder_tilt_degrees is not None else "не измерено",
                   "moderate", "Небольшой перекос — норма; выраженный — к физиотерапевту.", marker_number=1),
        MetricRow("Наклон таза",
                   f"{metrics.pelvic_tilt_degrees:.1f}°" if metrics.pelvic_tilt_degrees is not None else "не измерено",
                   "moderate", "0° = бёдра на одном уровне.", marker_number=2),
        MetricRow("Ноги / торс",
                   f"{metrics.leg_to_torso_ratio:.2f}" if metrics.leg_to_torso_ratio else "не измерено",
                   "weak", "Нужно фото в полный рост."),
        MetricRow("Симметрия рук",
                   f"{metrics.arm_length_symmetry:.3f}" if metrics.arm_length_symmetry is not None else "не измерено",
                   "weak", "Небольшая асимметрия — норма." if metrics.arm_length_symmetry is not None else "Локти/запястья не в кадре.",
                   marker_number=3),
        MetricRow("Пропорции руки (предплечье/плечо)",
                   f"{metrics.forearm_to_upperarm_ratio:.2f}" if metrics.forearm_to_upperarm_ratio is not None else "не измерено",
                   "folklore", "Тренд \"пропорции руки\" ≈ 1:1."),
    ]

    return ReportSection(title="Тело", image_bgr=annotated, markers=markers, rows=rows,
                          headline_score=score, headline_verdict=verdict), metrics


def build_posture_section():
    image_bgr = _load("body_side.jpg")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with PoseLandmarkExtractor() as extractor:
        result = extractor.extract(image_rgb)
    landmarks_px = result.pixel_coords()
    posture = compute_posture_from_side(landmarks_px)
    annotated, markers = annotate_body_side_photo(image_bgr, landmarks_px)

    sub_scores = []
    if posture.craniovertebral_angle_degrees is not None:
        sub_scores.append(SubScore("cva", "Осанка (CVA)", score_craniovertebral_angle(posture.craniovertebral_angle_degrees), "moderate"))
    if posture.standing_lean_angle_degrees is not None:
        sub_scores.append(SubScore("lean", "Наклон тела", score_standing_lean_angle(posture.standing_lean_angle_degrees), "moderate"))
    if posture.knee_plumb_offset is not None:
        sub_scores.append(SubScore("knee", "Колено", score_knee_plumb_offset(posture.knee_plumb_offset), "moderate"))
    score, verdict = _section_score(sub_scores)

    rows = [
        MetricRow("Осанка (краниовертебральный угол)",
                   f"{posture.craniovertebral_angle_degrees:.1f}°" if posture.craniovertebral_angle_degrees is not None else "не измерено",
                   "moderate",
                   "Ниже ~50° — признак выдвинутой вперёд головы. Помогают: подбородочные втягивания, сведение лопаток, растяжка груди.",
                   marker_number=1 if posture.craniovertebral_angle_degrees is not None else None),
        MetricRow("Наклон тела (отвес)",
                   f"{posture.standing_lean_angle_degrees:.1f}°" if posture.standing_lean_angle_degrees is not None else "не измерено",
                   "moderate",
                   "0° = идеально прямая стойка плечо-лодыжка." if posture.standing_lean_angle_degrees is not None else "Стопы не в кадре.",
                   marker_number=2 if posture.standing_lean_angle_degrees is not None else None),
        MetricRow("Положение колена",
                   f"{posture.knee_plumb_offset:.3f}" if posture.knee_plumb_offset is not None else "не измерено",
                   "moderate",
                   "Отклонение от линии бедро-лодыжка — признак переразгибания колена." if posture.knee_plumb_offset is not None else "Колено/лодыжка не в кадре.",
                   marker_number=3 if posture.knee_plumb_offset is not None else None),
    ]
    return ReportSection(title="Осанка", image_bgr=annotated, markers=markers, rows=rows,
                          headline_score=score, headline_verdict=verdict)


def main() -> None:
    front_bgr = _load("front.jpg")
    front_rgb = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2RGB)
    with FaceLandmarkExtractor() as extractor:
        front_result = extractor.extract(front_rgb)
    front_landmarks = front_result.pixel_coords()
    face_metrics = compute_face_metrics(front_bgr, front_landmarks)
    shape_ratios = compute_face_shape_ratios(front_landmarks)
    shape = classify_face_shape(shape_ratios)
    advice = HAIRSTYLE_ADVICE[shape]
    has_beard, _ratio = facial_hair_likely(front_bgr, front_landmarks)

    ctl = canthal_tilt_degrees(front_landmarks, LEFT_EYE_INDICES)
    ctr = canthal_tilt_degrees(front_landmarks, RIGHT_EYE_INDICES)
    hunter = pr.hunter_eyes_indicator(front_landmarks, ctl, ctr)
    jaw_face_ratio = pr.jaw_to_face_width_ratio(front_landmarks)

    face_front_section = build_face_front_section(face_metrics, shape_ratios, shape, advice, hunter, jaw_face_ratio)
    face_profile_section, nasolabial, gonial_left, gonial_right = build_face_profile_section(has_beard)
    body_section, body_metrics = build_body_section()
    posture_section = build_posture_section()

    # Overall = plain average of the 4 section scores (each already its own
    # evidence-weighted composite) -- simple and transparent: every section
    # counts equally toward the headline number, regardless of how many
    # metrics happen to live in it.
    section_scores = [
        s.headline_score for s in (face_front_section, face_profile_section, body_section, posture_section)
        if s.headline_score is not None
    ]
    overall = sum(section_scores) / len(section_scores) if section_scores else None

    summary_rows = [
        MetricRow(s.title, f"{s.headline_score:.0f}/100" if s.headline_score is not None else "нет данных", "moderate", "")
        for s in (face_front_section, face_profile_section, body_section, posture_section)
    ]
    if gonial_left is None:
        summary_rows.append(MetricRow("Гониальный угол (борода на фото)", "нет данных", "moderate", "Не вошло в оценку профиля."))

    summary_section = ReportSection(
        title="Общая оценка",
        rows=summary_rows,
        free_text=[
            "Итоговый балл — среднее по 4 разделам ниже (в каждом разделе — своё средневзвешенное по метрикам, "
            "вес зависит от доказательности). Подробности и кликабельные фото — на следующих страницах."
        ],
        headline_score=overall,
        headline_verdict=verdict_text_ru(overall) if overall is not None else "",
    )

    sections = [summary_section, face_front_section, face_profile_section, body_section, posture_section]
    output_path = OUTPUT_DIR / "sample_report.pdf"
    build_pdf_report(sections, output_path)
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
