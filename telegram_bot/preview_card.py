"""Shareable branded PNG "reveal" card for the free preview -- an image
instead of plain text, built ONLY from fields the scoring pipeline already
computed (AnalysisResult.psl) plus the SAME in-memory front-photo pixels
_finalize already holds (never persisted -- matches the existing
embed_images=True privacy posture, see cv_pipeline/analyze.py's
embed_images docstring). Designed to be reposted as-is in marketing videos:
carries a watermark bar with the bot's own Telegram @username as a built-in
CTA, mirroring how competing looksmax bots present their teaser result.

Colors mirror cv_pipeline/html_report.py's dark theme tokens (--bg, --card-bg)
so the card and the paid HTML report read as the same product.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from cv_pipeline.presentation_types import AnalysisResult, EmbeddedImage
from cv_pipeline.lang import t

_CARD_W = 1080
_CARD_H = 1080

_BG = (18, 18, 31)  # #12121f
_CARD_BG = (30, 30, 46)  # #1e1e2e, matches html_report.py --card-bg
_ACCENT = (99, 102, 241)  # #6366f1, brighter than the HTML report's --accent for legibility at video scale
_TEXT = (236, 238, 252)  # #eceefc
_MUTED = (161, 161, 181)  # #a1a1b5
_GOOD = (34, 197, 94)  # #22c55e
_WARN = (234, 179, 8)  # #eab308
_BAD = (239, 68, 68)  # #ef4444

_CATEGORY_ORDER = ("structural", "harmony", "presentation")
_CATEGORY_LABELS_RU = {
    "structural": t("СТРУКТУРА", "STRUCTURE"),
    "harmony": t("ГАРМОНИЯ", "HARMONY"),
    "presentation": t("ПОДАЧА", "PRESENTATION"),
}

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans, bundled with matplotlib -- already a transitive
    dependency of mediapipe (see requirements.txt), so it's guaranteed
    present on every machine this bot runs on (dev Windows AND the Ubuntu
    VPS) without shipping a font file in this repo. Full Cyrillic coverage."""
    key = (size, bold)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name
    font = ImageFont.truetype(str(path), size)
    _FONT_CACHE[key] = font
    return font


def _tier_color(score: float | None) -> tuple[int, int, int]:
    if score is None:
        return _MUTED
    if score >= 65:
        return _GOOD
    if score >= 40:
        return _WARN
    return _BAD


def _draw_centered_text(
    draw: ImageDraw.ImageDraw, center_xy: tuple[float, float], text: str, font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = center_xy[0] - w / 2 - bbox[0]
    y = center_xy[1] - h / 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)


def _draw_blurred_centered_text(
    img: Image.Image, center_xy: tuple[float, float], text: str, font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int], blur_radius: int = 14,
) -> None:
    """Paywall teaser: renders `text` into its own small transparent patch,
    Gaussian-blurs JUST that patch, then composites it back -- so the number
    reads as "a value is here" without being legible, while the box label
    next to it (e.g. "СТРУКТУРА") stays sharp. A cropped patch (not a
    full-card-sized blur) keeps this cheap regardless of card size."""
    dummy_draw = ImageDraw.Draw(img)
    bbox = dummy_draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = blur_radius * 3
    patch = Image.new("RGBA", (int(w + pad * 2), int(h + pad * 2)), (0, 0, 0, 0))
    ImageDraw.Draw(patch).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(*fill, 255))
    patch = patch.filter(ImageFilter.GaussianBlur(blur_radius))
    paste_x = int(center_xy[0] - patch.width / 2)
    paste_y = int(center_xy[1] - patch.height / 2)
    img.paste(patch, (paste_x, paste_y), patch)


def decode_embedded_image_bgr(embedded: EmbeddedImage) -> np.ndarray:
    """Reverses the base64 data URI cv_pipeline.presentation.build_analysis_result
    produces (embed_images=True) back into the BGR array render_preview_card
    expects. Needed when building the SHARP post-payment card: at that point
    only the already-embedded AnalysisResult is in scope (see
    handlers._deliver_html_report_by_user_id), not the original numpy array
    _finalize had fresh off the upload."""
    _, b64data = embedded.data_uri.split(",", 1)
    raw = base64.b64decode(b64data)
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def render_preview_card(
    result: AnalysisResult, front_image_bgr: np.ndarray, bot_username: str, out_path: Path, *, blurred: bool = False,
) -> None:
    """front_image_bgr: HxWx3 BGR uint8 (cv_pipeline.image_io convention) --
    the same array _finalize already has in scope for this user's own
    freshly-uploaded photo, never read from disk/DB (or, post-payment, the
    embedded photo decoded via decode_embedded_image_bgr). bot_username:
    WITHOUT the leading '@'. Writes a PNG to out_path; caller owns cleanup
    (same tempfile-directory pattern as _send_html_report).

    blurred=True is the FREE preview: the per-category numbers (Структура/
    Гармония/Подача) are Gaussian-blurred as a paywall teaser -- the overall
    PSL score/tier stay sharp (that's the existing free-tier info, already
    duplicated in the caption text). blurred=False is what a successful
    purchase re-renders: same layout, every number legible."""
    img = Image.new("RGB", (_CARD_W, _CARD_H), _BG)
    draw = ImageDraw.Draw(img)

    # --- watermark / CTA bar, mirrors competing looksmax bots' teaser cards ---
    bar_w, bar_h = 640, 96
    bar_x = (_CARD_W - bar_w) // 2
    bar_y = 50
    draw.rounded_rectangle(
        [bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=bar_h // 2, fill=_CARD_BG, outline=_ACCENT, width=2,
    )
    _draw_centered_text(draw, (_CARD_W / 2, bar_y + 32), t("ИЩИ В TELEGRAM", "FIND US ON TELEGRAM"), _font(22, bold=True), _MUTED)
    _draw_centered_text(draw, (_CARD_W / 2, bar_y + 66), f"@{bot_username}", _font(32, bold=True), _TEXT)

    # --- circular avatar, cropped from the user's own uploaded photo -------
    avatar_d = 320
    avatar_top = bar_y + bar_h + 50
    rgb = cv2.cvtColor(front_image_bgr, cv2.COLOR_BGR2RGB)
    face_img = ImageOps.fit(Image.fromarray(rgb), (avatar_d, avatar_d), method=Image.LANCZOS)
    mask = Image.new("L", (avatar_d, avatar_d), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, avatar_d, avatar_d], fill=255)
    avatar_x = (_CARD_W - avatar_d) // 2
    ring_pad = 8
    draw.ellipse(
        [avatar_x - ring_pad, avatar_top - ring_pad, avatar_x + avatar_d + ring_pad, avatar_top + avatar_d + ring_pad],
        outline=_ACCENT, width=6,
    )
    img.paste(face_img, (avatar_x, avatar_top), mask)

    # --- headline PSL score --------------------------------------------
    # blurred=True hides EVERY number on the card (score, tier, categories)
    # -- only the color-coded verdict (good/mid/bad) and the person's own
    # photo stay visible pre-payment, per explicit product instruction:
    # maximum curiosity, zero readable numbers until purchase.
    score = result.psl.score_0_100 if result.psl is not None else None
    score_color = _tier_color(score)
    score_y = avatar_top + avatar_d + 95
    score_font = _font(110, bold=True)
    score_center = (_CARD_W / 2 - 40, score_y)
    score_text = f"{score:.1f}" if score is not None else "—"
    if blurred and score is not None:
        _draw_blurred_centered_text(img, score_center, score_text, score_font, score_color, blur_radius=22)
    else:
        _draw_centered_text(draw, score_center, score_text, score_font, score_color)
    _draw_centered_text(draw, (_CARD_W / 2 + 145, score_y + 32), "/100", _font(38), _MUTED)

    # --- tier pill -------------------------------------------------------
    tier_y = score_y + 105
    if result.psl is not None:
        tier_label = (result.psl.tier_label or "").upper()
        community = result.psl.community_tier_label
        tier_text = tier_label + (f" · {community}" if community else "")
        if tier_text.strip():
            tf = _font(30, bold=True)
            bbox = draw.textbbox((0, 0), tier_text, font=tf)
            pill_w = (bbox[2] - bbox[0]) + 60
            pill_h = 56
            px = (_CARD_W - pill_w) / 2
            draw.rounded_rectangle([px, tier_y, px + pill_w, tier_y + pill_h], radius=pill_h / 2, fill=score_color)
            tier_center = (_CARD_W / 2, tier_y + pill_h / 2)
            if blurred:
                _draw_blurred_centered_text(img, tier_center, tier_text, tf, _BG, blur_radius=10)
            else:
                _draw_centered_text(draw, tier_center, tier_text, tf, _BG)
            tier_y += pill_h

    # --- Структура / Гармония / Подача category boxes ----------------
    categories = result.psl.facial_aesthetic_score.category_scores if result.psl is not None else ()
    box_y = tier_y + 55
    box_h = 170
    gap = 24
    side_pad = 60
    box_w = (_CARD_W - 2 * side_pad - 2 * gap) / 3
    for i, cat in enumerate(_CATEGORY_ORDER):
        match = next((c for c in categories if c.category == cat), None)
        bx = side_pad + i * (box_w + gap)
        draw.rounded_rectangle([bx, box_y, bx + box_w, box_y + box_h], radius=20, fill=_CARD_BG)
        cat_score = match.score_0_100 if match is not None else None
        cs_text = f"{cat_score:.0f}" if cat_score is not None else "—"
        number_font = _font(52, bold=True)
        number_center = (bx + box_w / 2, box_y + 65)
        number_color = _tier_color(cat_score)
        if blurred and cat_score is not None:
            _draw_blurred_centered_text(img, number_center, cs_text, number_font, number_color)
        else:
            _draw_centered_text(draw, number_center, cs_text, number_font, number_color)
        _draw_centered_text(draw, (bx + box_w / 2, box_y + 130), _CATEGORY_LABELS_RU[cat], _font(19, bold=True), _MUTED)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
