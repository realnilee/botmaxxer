"""Phase 8: persistence/serialization boundary for `AnalysisResult`.

ARCHITECTURE (see docs/06_face_engine_redesign.md sec.20): this module is an
ADAPTER at the edge of the process, not a new domain model --

    AnalysisResult -> analysis_result_to_dict() -> JSON-safe dict -> JSON/DB
    JSON/DB -> analysis_result_from_dict() -> AnalysisResult -> renderers

`cv_pipeline.presentation_types.AnalysisResult` itself is UNCHANGED. This
module only knows how to walk it in and out of plain-data form.

WHY schema_version IS SEPARATE FROM analysis_engine_version/
scoring_model_version: the latter two describe WHAT WAS MEASURED/SCORED (the
CONTENT) -- they live on `AnalysisResult` itself and are stamped by
`cv_pipeline.analyze.analyze_face` from `cv_pipeline.config`. schema_version
describes HOW THE CONTAINER IS SHAPED (the field names/types of
`AnalysisResult` and everything nested inside it) -- it changes when
`presentation_types.py`/`scoring_types.py` change their dataclass shape, not
when a scoring formula or metric changes. Conflating the two would make it
impossible to add a field to `AnalysisResult` without it looking like a
scoring-methodology change, and vice versa.

WHAT THIS MODULE DELIBERATELY DOES NOT DO (Phase 8 scope):
  - no schema migrations between major versions (an unrecognized major
    version is a hard, explicit error -- see UnsupportedAnalysisSchemaError);
  - no revalidation of metric_id against cv_pipeline.metric_registry.REGISTRY
    -- a persisted AnalysisResult is a HISTORICAL result; the registry may
    have changed (metrics added/renamed) since it was computed, and this
    layer must still be able to read it back. This is why this module does
    not import metric_registry, reference_points, pipeline, scoring_engine,
    annotation, html_report, or report_renderer at all -- see
    tests/test_analysis_schema.py's static import guard;
  - no automatic photo embedding -- EmbeddedImage is serialized/deserialized
    exactly as already present on the AnalysisResult it's given, never added.
"""
from __future__ import annotations

import dataclasses
import json
import typing
from typing import Any, Mapping

from cv_pipeline.presentation_types import AnalysisResult

# The container's own version -- bump the MAJOR component when a dataclass
# field is added/removed/renamed/retyped anywhere in the AnalysisResult tree
# in a way that breaks old readers; bump MINOR for additive, backward-
# compatible changes (new optional-with-default field). See "unknown
# fields" policy below for why additive changes don't need a major bump.
ANALYSIS_RESULT_SCHEMA_VERSION = "1.0"
_SUPPORTED_MAJOR = ANALYSIS_RESULT_SCHEMA_VERSION.split(".")[0]


class InvalidAnalysisResultError(ValueError):
    """The payload's SHAPE doesn't match what a recognized schema_version
    expects -- missing required field, wrong type, or a corrupted nested
    object. Never a raw TypeError/KeyError/AttributeError for a malformed
    payload -- see analysis_result_from_dict/_reconstruct."""


class UnsupportedAnalysisSchemaError(ValueError):
    """schema_version is missing, malformed, or belongs to a major version
    this reader does not understand. Distinct from InvalidAnalysisResultError:
    this means 'wrong reader version for this data', not 'this data is
    corrupt' -- a caller can use this distinction to decide whether to
    upgrade code or discard the record."""


# ---------------------------------------------------------------------------
# AnalysisResult -> dict / JSON
# ---------------------------------------------------------------------------


def analysis_result_to_dict(result: AnalysisResult) -> dict:
    """`dataclasses.asdict()` is used as the INTERNAL mechanism (already
    proven JSON-safe in Phase 7 -- presentation_types.py carries no
    numpy/Enum) -- what makes this a real contract rather than "asdict()
    happens to work" is that schema_version is stamped explicitly and the
    reverse direction (`analysis_result_from_dict`) is a real, independent,
    type-driven reconstruction, not a raw `AnalysisResult(**data)`.
    """
    if not isinstance(result, AnalysisResult):
        raise TypeError(f"analysis_result_to_dict expects an AnalysisResult, got {type(result).__name__}")
    payload = dataclasses.asdict(result)
    return {"schema_version": ANALYSIS_RESULT_SCHEMA_VERSION, **payload}


def analysis_result_to_json(result: AnalysisResult, **json_kwargs: Any) -> str:
    """Thin wrapper -- all the real logic is in analysis_result_to_dict();
    this only adds json.dumps. `json_kwargs` forwards to json.dumps (e.g.
    `indent=2`) but `ensure_ascii` defaults to False (Cyrillic-heavy
    strings throughout this project) unless the caller overrides it."""
    json_kwargs.setdefault("ensure_ascii", False)
    return json.dumps(analysis_result_to_dict(result), **json_kwargs)


# ---------------------------------------------------------------------------
# dict / JSON -> AnalysisResult
# ---------------------------------------------------------------------------


def _check_schema_version(data: Mapping[str, Any]) -> None:
    if "schema_version" not in data:
        raise UnsupportedAnalysisSchemaError(
            "missing 'schema_version' -- refusing to guess this payload is schema 1.0; "
            "only explicitly versioned payloads can be deserialized"
        )
    version = data["schema_version"]
    if not isinstance(version, str) or "." not in version:
        raise UnsupportedAnalysisSchemaError(f"malformed schema_version: {version!r} (expected a 'MAJOR.MINOR' string)")
    major = version.split(".")[0]
    if not major.isdigit():
        raise UnsupportedAnalysisSchemaError(f"malformed schema_version: {version!r} (expected a 'MAJOR.MINOR' string)")
    if major != _SUPPORTED_MAJOR:
        raise UnsupportedAnalysisSchemaError(
            f"unsupported schema_version {version!r} -- this reader only understands major version "
            f"{_SUPPORTED_MAJOR}.x (no schema migration exists yet, see docs/06_face_engine_redesign.md sec.20)"
        )


def _union_none_arg(target_type: Any) -> Any:
    """Returns the non-None member of Optional[X] / X | None, or None if
    `target_type` isn't a 2-armed nullable union. Handles BOTH
    typing.Optional[X] (typing.Union origin) and the PEP 604 `X | None`
    spelling (types.UnionType origin) -- scoring_types.py uses the latter,
    presentation_types.py uses the former; empirically confirmed via
    typing.get_type_hints() before writing this, not assumed."""
    import types

    origin = typing.get_origin(target_type)
    if origin not in (typing.Union, types.UnionType):
        return None
    args = typing.get_args(target_type)
    non_none = [a for a in args if a is not type(None)]
    if len(non_none) != 1 or len(args) != 2:
        # this codebase only ever uses Optional[X] (exactly one real type +
        # NoneType) -- a wider union would be a new pattern this adapter
        # was not written for, safer to fail loudly than guess
        raise InvalidAnalysisResultError(f"unsupported union type {target_type!r} (only Optional[X] is supported)")
    return non_none[0]


def _reconstruct(value: Any, target_type: Any, *, path: str) -> Any:
    """The one recursive rule this whole module runs on: given a plain
    (JSON-decoded or asdict()-produced) `value` and the dataclass field
    type it is supposed to become, rebuild it. Dispatches on
    typing.get_origin()/get_args() so ONE code path handles every nesting
    depth in the AnalysisResult tree (currently up to 4 levels: AnalysisResult
    -> PSLResult -> FacialAestheticScore -> CategoryScore ->
    DependencyGroupContribution) instead of one hand-written function per
    dataclass, which would be far MORE code to keep in sync by hand, not
    less -- see the module docstring's "thin, transparent adapter" framing.
    """
    none_arm = _union_none_arg(target_type)
    if none_arm is not None:
        return None if value is None else _reconstruct(value, none_arm, path=path)

    if dataclasses.is_dataclass(target_type):
        if not isinstance(value, Mapping):
            raise InvalidAnalysisResultError(f"{path}: expected an object for {target_type.__name__}, got {type(value).__name__}")
        hints = typing.get_type_hints(target_type)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(target_type):
            field_type = hints[f.name]
            field_path = f"{path}.{f.name}"
            if f.name in value:
                kwargs[f.name] = _reconstruct(value[f.name], field_type, path=field_path)
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
                raise InvalidAnalysisResultError(f"{field_path}: missing required field")
            # else: field has a default (e.g. Annotation.region_points, AnalysisResult.annotations/
            # front_image/profile_image) -- omit from kwargs and let the dataclass apply it, this is
            # exactly the forward-compat "unknown/absent optional field" path
        try:
            return target_type(**kwargs)
        except TypeError as exc:
            raise InvalidAnalysisResultError(f"{path}: could not build {target_type.__name__} ({exc})") from exc

    origin = typing.get_origin(target_type)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise InvalidAnalysisResultError(f"{path}: expected a list/tuple for {target_type!r}, got {type(value).__name__}")
        args = typing.get_args(target_type)
        if len(args) == 2 and args[1] is Ellipsis:
            elem_type = args[0]
            return tuple(_reconstruct(v, elem_type, path=f"{path}[{i}]") for i, v in enumerate(value))
        # fixed-length tuple, e.g. Annotation.lines' tuple[str, str] pairs
        if len(args) != len(value):
            raise InvalidAnalysisResultError(f"{path}: expected {len(args)} elements for {target_type!r}, got {len(value)}")
        return tuple(_reconstruct(v, t, path=f"{path}[{i}]") for i, (v, t) in enumerate(zip(value, args)))

    # plain scalar (str/int/float/bool) or typing.Literal[...] -- the codebase
    # never restricts these beyond "one of a few strings", and re-validating
    # a historical Literal value against the CURRENT allowed set would risk
    # rejecting perfectly good old data if the allowed set ever changes; the
    # JSON-decoded value's own Python type is trusted as-is.
    return value


def analysis_result_from_dict(data: Mapping[str, Any]) -> AnalysisResult:
    """Inverse of analysis_result_to_dict(). Raises UnsupportedAnalysisSchemaError
    for a missing/malformed/unrecognized-major schema_version, and
    InvalidAnalysisResultError for anything else wrong with the payload's
    shape (missing required field, wrong type, corrupted nested object) --
    never a raw KeyError/TypeError/AttributeError."""
    if not isinstance(data, Mapping):
        raise InvalidAnalysisResultError(f"expected a mapping, got {type(data).__name__}")
    _check_schema_version(data)
    body = {k: v for k, v in data.items() if k != "schema_version"}
    return _reconstruct(body, AnalysisResult, path="AnalysisResult")


def analysis_result_from_json(data: str) -> AnalysisResult:
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        raise InvalidAnalysisResultError(f"malformed JSON: {exc}") from exc
    return analysis_result_from_dict(parsed)
