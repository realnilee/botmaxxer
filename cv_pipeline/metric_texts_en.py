"""English display names and plain-language descriptions of every metric in
metric_registry.REGISTRY -- what the English report calls each measurement
and how it explains it.

Applied by metric_registry.py only when BOT_LANG=en (the Russian originals
stay next to each MetricDefinition, untouched). Keyed by metric_id; the second
element is None for metrics that have no user-facing description in the
Russian registry either. A metric_id missing here raises at import in English
mode (see metric_registry._translate_registry), so a newly added metric can't
silently ship with Russian text.
"""
from __future__ import annotations

METRIC_TEXT_EN: dict[str, tuple[str, str | None]] = {
    "facial_symmetry": (
        "Facial symmetry",
        "Compares the left and right halves of the face. A small amount of asymmetry is normal for almost "
        "everyone; perfect symmetry is rare. This metric hardly responds to conscious change — it reflects "
        "natural face structure, not posture or expression.",
    ),
    "canthal_tilt": (
        "Canthal tilt",
        "The angle of the eye line (from the inner to the outer corner). A positive upward tilt is sometimes "
        "called “fox eyes”. Scientific support is stronger for female faces than for male ones — right now "
        "everyone is scored on the same scale regardless of sex. An anatomical feature that can’t be changed "
        "by natural means (makeup can create a visual illusion, but doesn’t change the measurement).",
    ),
    "gonial_angle": (
        "Gonial angle",
        "The angle of the lower jaw in profile — how pronounced the transition from jaw to neck is. This is a "
        "bone measurement; it does not change with face training or weight loss. A beard often covers the "
        "jawline and lowers measurement reliability — when one is detected, confidence is lowered "
        "automatically.",
    ),
    "nasolabial_angle": (
        "Nasolabial angle",
        "The angle between the tip of the nose, the point under the nose and the upper lip in profile. Used in "
        "orthodontics and rhinoplasty as a guide to a harmonious profile. An anatomical feature that doesn’t "
        "change with training or cosmetics.",
    ),
    "facial_convexity_angle": (
        "Profile convexity (approximate)",
        "Shows the overall smoothness of the facial profile: how straight the line is that joins the forehead, "
        "the tip of the nose and the chin when viewed from the side. A smoother profile is often perceived as "
        "harmonious, a more pronounced break — as a “convex” profile. We don’t include this metric in the main "
        "score: the forehead point used (an analogue of the glabella) has no reliable confirmation in open "
        "MediaPipe sources, so the number may differ slightly from what an exact anatomical measurement would "
        "give. We show it as a guide for the profile, not as a precise scientific assessment.",
    ),
    "e_line_upper_lip": (
        "E-line — upper lip",
        "How far the upper lip protrudes forward or sits back relative to the nose–chin line in profile (the "
        "classic Ricketts line). The range is converted to relative units heuristically and isn’t calibrated "
        "on a real photo sample — a guide, not a precise clinical indicator.",
    ),
    "e_line_lower_lip": (
        "E-line — lower lip",
        "The same as the E-line for the upper lip, but for the lower lip. The two metrics measure similar "
        "things and correlate with each other — this is accounted for in the overall score (see the dependency "
        "group of profile metrics).",
    ),
    "mentolabial_angle": (
        "Mentolabial angle",
        "The angle between the lower lip, the fold above the chin and the most protruding point of the chin in "
        "profile — according to some studies it is linked to the perception of a harmonious chin. We mark this "
        "metric as experimental: the fold above the chin is a very small detail in a photo, and its exact "
        "position isn’t yet determined stably enough, especially with a beard or imperfect lighting. We show "
        "the value out of interest, but don’t use it in the main score until we can measure it more reliably.",
    ),
    "skin_homogeneity": (
        "Skin evenness",
        "How even the skin tone and texture are in the face area (excluding eyes and lips). The only one of the "
        "main metrics that can realistically be improved — with skincare, SPF and time. It depends heavily on "
        "photo lighting, so track it over time rather than from a single shot.",
    ),
    "golden_ratio_face": (
        "Golden ratio of the face",
        "The ratio of face length to width. The popular number “1.618” as an ideal isn’t supported by "
        "research — we compare your result with typical values from our own measurement method, not with that "
        "myth. An anatomical proportion that hardly changes with training or care.",
    ),
    "facial_thirds": ("Facial thirds", None),
    "midface_ratio": ("Midface", None),
    "fwhr": ("fWHR (perceived dominance)", None),
    "eye_spacing_ratio": ("Eye spacing", None),
    "nose_mouth_width_ratio": ("Mouth / nose", None),
    "jaw_to_face_width_ratio": ("Chiseled jaw", None),
    "lip_ratio": ("Lip proportions", None),
    "philtrum_ratio": ("Philtrum", None),
    "chin_height_ratio": ("Chin height (to philtrum)", None),
    "lower_face_ratio": (
        "Lower third of the face",
        "The share of the lower third of the face (from the tip of the nose to the chin) in the total face "
        "height (from the hairline to the chin). A popular target in looksmax communities is 40–45% (a more "
        "pronounced lower third is considered a “masculine” trait); the classic canon of equal thirds (33%) is "
        "considered a more “feminine” proportion for the same ratio. The hairline is detected by a separate "
        "segmentation model, not always accurately with bangs or a complex hairstyle.",
    ),
}

# On-image labels for the annotation points (annotation._POINT_LABEL_RU) --
# plain anatomical terms, same keys.
POINT_LABEL_EN: dict[str, str] = {
    "ramus_ref_left": "Jaw ramus", "ramus_ref_right": "Jaw ramus",
    "gonion_left": "Gonion (jaw angle)", "gonion_right": "Gonion (jaw angle)",
    "chin_menton": "Lowest point of the chin", "chin_pogonion": "Most protruding point of the chin",
    "labiomental_sulcus": "Labiomental fold",
    "glabella": "Glabella", "nasion": "Nasion",
    "nose_tip": "Tip of the nose", "subnasale": "Base of the nose",
    "lip_top": "Upper lip", "lip_bottom": "Lower lip",
    "mouth_left": "Mouth corner", "mouth_right": "Mouth corner",
    "eye_left_inner": "Inner eye corner", "eye_left_outer": "Outer eye corner",
    "eye_right_inner": "Inner eye corner", "eye_right_outer": "Outer eye corner",
    "eye_left_center": "Eye center", "eye_right_center": "Eye center",
    "brow_left": "Brow", "brow_right": "Brow",
    "jaw_left": "Jawline", "jaw_right": "Jawline",
    "cheekbone_left": "Cheekbone", "cheekbone_right": "Cheekbone",
    "forehead_left": "Forehead", "forehead_right": "Forehead",
    "midline_top": "Top of the face (midline)", "midline_bottom": "Bottom of the face (midline)",
    "e_line_foot_upper": "Projection on the E-line", "e_line_foot_lower": "Projection on the E-line",
    "lip_seam_center": "Lip closure line",
    "oval_top": "Top of the face", "oval_left": "Left edge of the face", "oval_right": "Right edge of the face",
}
