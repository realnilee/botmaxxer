"""Phase 10: minimal Telegram MVP integration around the existing
cv_pipeline product engine. See docs/06_face_engine_redesign.md sec.22.

This package is a THIN client of cv_pipeline -- it must never duplicate
measurement/scoring logic. The only cv_pipeline entry points it touches are
cv_pipeline.analyze.analyze_face (the Phase 7 single entry point),
cv_pipeline.report_renderer.PdfReportRenderer (Phase 9), and
cv_pipeline.image_io.decode_image_bgr (already designed for in-memory
upload bytes, pre-dates this phase). Everything else about measurement,
scoring, PSL, and annotation geometry is opaque to this package -- see
tests/test_telegram_bot.py's static import guard.
"""
