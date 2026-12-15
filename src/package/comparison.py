"""Validate and execute same-day multi-observatory sunspot comparisons."""

from __future__ import annotations

import base64
import copy
import csv
import io
import json
import logging
import math
import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from src.main import process_image
from src.package import limb_darking_resolution as ldr
from src.package import utils
from src.package.config import PROJECT_ROOT
from src.package.qt_orientation import (
    OrientationEntry,
    ReferenceOverlay,
    edit_orientations,
)
from src.package.qt_preview import show_comparison_final_previews
from src.package.run_logger import RunLogger
from src.package.solar_coordinates import (
    Orientation,
    SolarGeometry,
    SolarTransform,
    normalized_to_heliographic,
)

LOGGER = logging.getLogger("sunspot.comparison")
IMAGE_SUFFIXES = {".tif", ".tiff", ".fits", ".fit", ".fts"}
MATCH_TOLERANCE_NORMALIZED = 0.025
ANGULAR_RADIUS_WARNING_MIN_ARCSEC = 900.0
ANGULAR_RADIUS_WARNING_MAX_ARCSEC = 1000.0
COMPARISON_CSV_NAMES = (
    "sunspot_statistics.csv",
    "sunspot_exclusion_list.csv",
)
COMPARISON_STAGES = {
    "raw": "Raw image",
    "limb_corrected": "Limb-darkening corrected",
    "emphasized": "Emphasized image",
    "binary": "Binary extraction",
}
MATCHED_SUMMARY_FILENAME = "comparison_summary_matched.png"
MATCHED_SUMMARY_STAGE = "emphasized"
COMPARISON_KEYS = {"mask_template", "samples"}
SOURCE_KEYS = {
    "source_id",
    "display_name",
    "orientation_policy",
    "north_vector",
    "north_angle_deg",
    "flip_x",
    "offset_normalized",
}
SAMPLE_KEYS = {
    "source_id",
    "image",
    "pixel_scale_arcsec_per_pixel",
    "north_vector",
    "north_angle_deg",
    "flip_x",
    "offset_normalized",
}
ORIENTATION_OVERRIDES_FILENAME = "orientation_overrides.yaml"
ORIENTATION_OVERRIDE_KEYS = {"schema_version", "coordinate_system", "date", "overrides"}
ORIENTATION_OVERRIDE_SOURCE_KEYS = {
    "north_vector",
    "north_angle_deg",
    "flip_x",
    "offset_normalized",
    "updated_at",
}
MAX_OFFSET_NORMALIZED = 1.0
DEFAULT_ORIENTATION_PREVIEW_SIZE = 720
MIN_ORIENTATION_PREVIEW_SIZE = 240
MAX_ORIENTATION_PREVIEW_SIZE = 2000


class ComparisonInputError(ValueError):
    """Raised when the comparison set cannot be started safely."""


@dataclass(frozen=True, slots=True)
class PreparedSample:
    """One validated (or individually skippable) source sample."""

    source_id: str | None
    source_name: str | None
    image_path: Path | None
    pixel_scale: float | None
    orientation: Orientation | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ComparisonPlan:
    """Validated input files and source definitions for one comparison date."""

    date_folder: Path
    source_input_root: Path
    comparison_date: str
    sources: tuple[dict[str, Any], ...]
    samples: tuple[PreparedSample, ...]
    mask_template_path: Path | None
    normalized_polygons: tuple[list[list[float]], ...] | None
    base_orientations: dict[str, Orientation]
    orientation_overrides: dict[str, Orientation]
    orientation_overrides_path: Path


def _load_comparison_settings(config: dict[str, Any]) -> dict[str, float]:
    """設定ファイルから比較モードの距離・角半径しきい値を読み込む。"""
    section = config.get("Comparison", {}) or {}
    if not isinstance(section, dict):
        raise ValueError("Comparison は YAML mapping にしてください。")
    matching = section.get("matching", {}) or {}
    angular = section.get("angular_radius_warning_arcsec", {}) or {}
    heliographic = section.get("heliographic", {}) or {}
    if (
        not isinstance(matching, dict)
        or not isinstance(angular, dict)
        or not isinstance(heliographic, dict)
    ):
        raise ValueError(
            "Comparison.matching / angular_radius_warning_arcsec / heliographic は mapping にしてください。"
        )

    raw_values = {
        "matching_tolerance_normalized": matching.get(
            "tolerance_normalized", MATCH_TOLERANCE_NORMALIZED
        ),
        "angular_radius_warning_min_arcsec": angular.get(
            "min", ANGULAR_RADIUS_WARNING_MIN_ARCSEC
        ),
        "angular_radius_warning_max_arcsec": angular.get(
            "max", ANGULAR_RADIUS_WARNING_MAX_ARCSEC
        ),
        "heliographic_b0_deg": heliographic.get("b0_deg", 0.0),
    }
    values: dict[str, float] = {}
    for name, raw_value in raw_values.items():
        if isinstance(raw_value, bool):
            raise ValueError(f"Comparison.{name} は数値にしてください。")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Comparison.{name} は数値にしてください。") from error
        if not math.isfinite(value):
            raise ValueError(f"Comparison.{name} は有限値にしてください。")
        values[name] = value

    if values["matching_tolerance_normalized"] <= 0:
        raise ValueError("Comparison.matching.tolerance_normalized は正の値にしてください。")
    if (
        values["angular_radius_warning_min_arcsec"] < 0
        or values["angular_radius_warning_max_arcsec"]
        < values["angular_radius_warning_min_arcsec"]
    ):
        raise ValueError("角半径警告範囲の min / max を確認してください。")
    if not -90.0 <= values["heliographic_b0_deg"] <= 90.0:
        raise ValueError("Comparison.heliographic.b0_deg は -90～90 の範囲で指定してください。")
    return values


def _load_yaml(path: Path) -> object:
    """Load YAML while converting parser errors into contextual input errors."""
    try:
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as error:
        raise ComparisonInputError(f"{path.name} を読み込めません: {error}") from error


def _parse_north_vector(value: object) -> tuple[float, float]:
    """Validate and normalize a YAML north-vector mapping."""
    if not isinstance(value, dict) or set(value) != {"x", "y"}:
        raise ValueError("north_vector は x と y を持つ辞書で指定してください。")
    try:
        x, y = float(value["x"]), float(value["y"])
    except (TypeError, ValueError) as error:
        raise ValueError("north_vector の x と y は数値にしてください。") from error
    if not math.isfinite(x) or not math.isfinite(y) or math.hypot(x, y) == 0:
        raise ValueError("north_vector は有限の非ゼロベクトルにしてください。")
    return x, y


def _parse_north_angle(value: object) -> tuple[float, float]:
    """Convert a Cartesian polar angle in degrees into a north unit vector.

    The angle starts at +X (right), increases counter-clockwise, and accepts
    the inclusive range 0..360. 360 degrees is equivalent to 0 degrees.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("north_angle_deg は数値で指定してください。")
    angle = float(value)
    if not math.isfinite(angle) or not 0.0 <= angle <= 360.0:
        raise ValueError("north_angle_deg は 0～360 の有限値にしてください。")
    normalized_angle = angle % 360.0
    radians = math.radians(normalized_angle)
    x = math.cos(radians)
    y = math.sin(radians)
    if math.isclose(x, 0.0, abs_tol=1e-12):
        x = 0.0
    if math.isclose(y, 0.0, abs_tol=1e-12):
        y = 0.0
    return x, y


def _parse_offset(value: object) -> tuple[float, float]:
    """Validate an optional normalized translation mapping.

    Values are solar-radius fractions on the common coordinate plane: +X is
    right and +Y is north. ``None`` means "no translation" and returns zeros.
    """
    if value is None:
        return (0.0, 0.0)
    if not isinstance(value, dict) or set(value) != {"x", "y"}:
        raise ValueError("offset_normalized は x と y を持つ辞書で指定してください。")
    try:
        x, y = float(value["x"]), float(value["y"])
    except (TypeError, ValueError) as error:
        raise ValueError("offset_normalized の x と y は数値にしてください。") from error
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("offset_normalized は有限値にしてください。")
    if abs(x) > MAX_OFFSET_NORMALIZED or abs(y) > MAX_OFFSET_NORMALIZED:
        raise ValueError(
            "offset_normalized は太陽半径の -1～1 の範囲にしてください。"
        )
    return x, y


def _parse_orientation(value: dict[str, Any]) -> Orientation:
    """Create an orientation from either a Cartesian vector or a 0..360° angle."""
    has_vector = "north_vector" in value
    has_angle = "north_angle_deg" in value
    if has_vector == has_angle:
        raise ValueError(
            "north_vector または north_angle_deg のどちらか一方と flip_x を指定してください。"
        )
    if "flip_x" not in value:
        raise ValueError("flip_x を指定してください。")
    if not isinstance(value["flip_x"], bool):
        raise ValueError("flip_x は true または false にしてください。")
    north_vector = (
        _parse_north_vector(value["north_vector"])
        if has_vector
        else _parse_north_angle(value["north_angle_deg"])
    )
    return Orientation(
        north_vector=north_vector,
        flip_x=value["flip_x"],
        offset=_parse_offset(value.get("offset_normalized")),
    )


def _load_orientation_overrides(
    path: Path,
    registered_source_ids: set[str],
) -> dict[str, Orientation]:
    """Load the optional per-date orientation overrides written by the editor.

    The overrides file is a separate YAML document so that ``sources.yaml``
    (which stores the authoritative fixed orientation) is never rewritten by
    the application. Overrides take precedence over both ``sources.yaml`` and
    ``comparison.yaml`` for the matching source.
    """
    if not path.is_file():
        return {}
    document = _load_yaml(path)
    if not isinstance(document, dict):
        raise ComparisonInputError(
            f"{path.name} のルートは YAML mapping にしてください。"
        )
    unknown = set(document) - ORIENTATION_OVERRIDE_KEYS
    if unknown:
        raise ComparisonInputError(
            f"{path.name} に未対応のキーがあります: "
            f"{', '.join(sorted(str(key) for key in unknown))}"
        )
    raw_overrides = document.get("overrides")
    if not isinstance(raw_overrides, dict):
        raise ComparisonInputError(
            f"{path.name} の overrides は mapping にしてください。"
        )
    overrides: dict[str, Orientation] = {}
    for source_id, row in raw_overrides.items():
        if not isinstance(source_id, str) or source_id not in registered_source_ids:
            raise ComparisonInputError(
                f"{path.name} に未登録の source_id があります: {source_id}"
            )
        if not isinstance(row, dict):
            raise ComparisonInputError(
                f"{path.name} の {source_id} の値は mapping にしてください。"
            )
        unknown_source_keys = set(row) - ORIENTATION_OVERRIDE_SOURCE_KEYS
        if unknown_source_keys:
            raise ComparisonInputError(
                f"{path.name} の {source_id} に未対応のキーがあります: "
                f"{', '.join(sorted(str(key) for key in unknown_source_keys))}"
            )
        try:
            overrides[source_id] = _parse_orientation(row)
        except ValueError as error:
            raise ComparisonInputError(
                f"{path.name} の {source_id}: {error}"
            ) from error
    return overrides


def _write_orientation_overrides(
    path: Path,
    comparison_date: str,
    overrides: dict[str, Orientation],
) -> None:
    """Persist manual orientation changes as a separate YAML file.

    This deliberately never touches ``sources.yaml``. When no override differs
    from the configured orientation, any stale overrides file is removed so the
    YAML configuration becomes authoritative again.
    """
    if not overrides:
        if path.is_file():
            path.unlink()
        return
    document = {
        "schema_version": 1,
        "coordinate_system": "solar_disk_normalized",
        "date": comparison_date,
        "overrides": {
            source_id: {
                "north_angle_deg": round(orientation.north_angle_deg, 4),
                "flip_x": bool(orientation.flip_x),
                "offset_normalized": {
                    "x": round(orientation.offset_x, 6),
                    "y": round(orientation.offset_y, 6),
                },
            }
            for source_id, orientation in overrides.items()
        },
    }
    path.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _orientation_delta_deg(first: Orientation, second: Orientation) -> float:
    """Return the smallest absolute difference between two north angles."""
    difference = (first.north_angle_deg - second.north_angle_deg) % 360.0
    return min(difference, 360.0 - difference)


def _orientations_equivalent(
    first: Orientation,
    second: Orientation,
    tolerance_deg: float = 1e-4,
    tolerance_offset: float = 1e-6,
) -> bool:
    """Compare two orientations, treating 0° and 360° as equal."""
    return (
        first.flip_x == second.flip_x
        and _orientation_delta_deg(first, second) <= tolerance_deg
        and abs(first.offset_x - second.offset_x) <= tolerance_offset
        and abs(first.offset_y - second.offset_y) <= tolerance_offset
    )


def _load_orientation_editor_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Validate ``Comparison.orientation_editor`` configuration."""
    section = config.get("Comparison", {}) or {}
    if not isinstance(section, dict):
        raise ValueError("Comparison は YAML mapping にしてください。")
    editor = section.get("orientation_editor", {}) or {}
    if not isinstance(editor, dict):
        raise ValueError("Comparison.orientation_editor は mapping にしてください。")

    allowed = {"enabled", "reference_source_id", "preview_size"}
    unknown = set(editor) - allowed
    if unknown:
        raise ValueError(
            "Comparison.orientation_editor に未対応のキーがあります: "
            f"{', '.join(sorted(str(key) for key in unknown))}"
        )

    enabled = editor.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            "Comparison.orientation_editor.enabled は true / false で指定してください。"
        )

    reference_source_id = editor.get("reference_source_id")
    if reference_source_id is not None and (
        not isinstance(reference_source_id, str) or not reference_source_id.strip()
    ):
        raise ValueError(
            "Comparison.orientation_editor.reference_source_id は "
            "空でない文字列または null にしてください。"
        )

    preview_size = editor.get("preview_size", DEFAULT_ORIENTATION_PREVIEW_SIZE)
    if isinstance(preview_size, bool) or not isinstance(preview_size, int):
        raise ValueError(
            "Comparison.orientation_editor.preview_size は整数にしてください。"
        )
    if not MIN_ORIENTATION_PREVIEW_SIZE <= preview_size <= MAX_ORIENTATION_PREVIEW_SIZE:
        raise ValueError(
            "Comparison.orientation_editor.preview_size は "
            f"{MIN_ORIENTATION_PREVIEW_SIZE}～{MAX_ORIENTATION_PREVIEW_SIZE} にしてください。"
        )

    return {
        "enabled": enabled,
        "reference_source_id": reference_source_id,
        "preview_size": preview_size,
    }


def _load_mask_template(path: Path) -> tuple[list[list[list[float]]], dict[str, Any]]:
    """Validate a normalized-coordinate polygon template."""
    try:
        template = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonInputError(f"マスクテンプレートを読み込めません: {error}") from error

    if not isinstance(template, dict):
        raise ComparisonInputError("マスクテンプレートのルートは JSON object にしてください。")
    if template.get("schema_version") != 1:
        raise ComparisonInputError("未対応のマスクテンプレート schema_version です。")
    if template.get("coordinate_system") != "solar_disk_normalized":
        raise ComparisonInputError("マスクテンプレートの座標系が solar_disk_normalized ではありません。")
    regions = template.get("regions")
    if not isinstance(regions, list):
        raise ComparisonInputError("マスクテンプレートの regions は配列にしてください。")

    polygons: list[list[list[float]]] = []
    for index, region in enumerate(regions, start=1):
        if not isinstance(region, dict) or not isinstance(region.get("vertices"), list):
            raise ComparisonInputError(f"マスク領域 {index} の vertices がありません。")
        vertices = region["vertices"]
        if len(vertices) < 3:
            raise ComparisonInputError(f"マスク領域 {index} は3頂点以上必要です。")
        polygon: list[list[float]] = []
        for point in vertices:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ComparisonInputError(f"マスク領域 {index} の頂点形式が不正です。")
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError) as error:
                raise ComparisonInputError(f"マスク領域 {index} の頂点は数値にしてください。") from error
            if not math.isfinite(x) or not math.isfinite(y):
                raise ComparisonInputError(f"マスク領域 {index} の頂点には有限値が必要です。")
            polygon.append([x, y])
        polygons.append(polygon)
    return polygons, template


def prepare_comparison(date_folder: str | Path) -> ComparisonPlan:
    """Validate all comparison-level inputs before creating a run session.

    Invalid individual sample rows are retained as skippable entries. A missing
    profile, invalid date directory, or invalid shared mask template aborts setup.
    """
    selected_folder = Path(date_folder).expanduser()
    if not selected_folder.is_absolute():
        selected_folder = PROJECT_ROOT / selected_folder
    selected_folder = selected_folder.resolve()

    if not selected_folder.is_dir():
        raise ComparisonInputError(f"日付フォルダーがありません: {selected_folder}")
    # The data root is the parent of the selected YYYY-MM-DD folder. It may
    # live outside the repository (for example, on a separate data drive).
    source_root = selected_folder.parent.resolve()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", selected_folder.name) is None:
        raise ComparisonInputError("日付フォルダー名は YYYY-MM-DD 形式にしてください。")
    try:
        comparison_date = date.fromisoformat(selected_folder.name).isoformat()
    except ValueError as date_error:
        raise ComparisonInputError("日付フォルダー名は実在する YYYY-MM-DD にしてください。") from date_error

    sources_path = source_root / "sources.yaml"
    if not sources_path.is_file():
        raise ComparisonInputError(
            f"{sources_path} がありません。docs/templates/sources.example.yaml をコピーしてください。"
        )
    sources_document = _load_yaml(sources_path)
    if not isinstance(sources_document, dict) or set(sources_document) != {"sources"}:
        raise ComparisonInputError("sources.yaml には sources のみを指定してください。")
    raw_sources = sources_document["sources"]
    if not isinstance(raw_sources, list) or len(raw_sources) != 4:
        raise ComparisonInputError("sources.yaml にはちょうど4観測所を登録してください。")

    sources: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    for index, raw_source in enumerate(raw_sources, start=1):
        if not isinstance(raw_source, dict):
            raise ComparisonInputError(f"sources.yaml の {index} 番目の観測所設定が不正です。")
        unknown = set(raw_source) - SOURCE_KEYS
        if unknown:
            raise ComparisonInputError(
                f"sources.yaml に未対応のキーがあります: {', '.join(sorted(unknown))}"
            )
        source_id = raw_source.get("source_id")
        display_name = raw_source.get("display_name")
        policy = raw_source.get("orientation_policy")
        if (
            not isinstance(source_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source_id) is None
        ):
            raise ComparisonInputError(
                f"{index} 番目の観測所 source_id は英数字・ハイフン・アンダースコアで指定してください。"
            )
        if source_id in source_ids:
            raise ComparisonInputError(f"source_id が重複しています: {source_id}")
        source_ids.add(source_id)
        if not isinstance(display_name, str) or not display_name.strip():
            raise ComparisonInputError(f"{source_id} の display_name が必要です。")
        if policy not in ("fixed", "per_sample"):
            raise ComparisonInputError(f"{source_id} の orientation_policy が不正です。")

        normalized_source = dict(raw_source)
        normalized_source["source_id"] = source_id
        normalized_source["display_name"] = display_name
        if policy == "per_sample" and (
            "north_vector" in raw_source
            or "north_angle_deg" in raw_source
            or "flip_x" in raw_source
            or "offset_normalized" in raw_source
        ):
            raise ComparisonInputError(
                f"{source_id}: per_sample の方向・平行移動は comparison.yaml に指定してください。"
            )
        if policy == "fixed":
            try:
                orientation = _parse_orientation(raw_source)
            except ValueError as orientation_error:
                raise ComparisonInputError(f"{source_id}: {orientation_error}") from orientation_error
            normalized_source.pop("north_angle_deg", None)
            normalized_source["north_vector"] = {
                "x": orientation.north_vector[0],
                "y": orientation.north_vector[1],
            }
            normalized_source["flip_x"] = orientation.flip_x
            normalized_source["offset_normalized"] = {
                "x": orientation.offset_x,
                "y": orientation.offset_y,
            }
        sources.append(normalized_source)

    orientation_overrides_path = selected_folder / ORIENTATION_OVERRIDES_FILENAME
    orientation_overrides = _load_orientation_overrides(
        orientation_overrides_path,
        source_ids,
    )

    comparison_path = selected_folder / "comparison.yaml"
    if not comparison_path.is_file():
        raise ComparisonInputError(f"{comparison_path} がありません。")
    comparison_document = _load_yaml(comparison_path)
    if not isinstance(comparison_document, dict):
        raise ComparisonInputError("comparison.yaml のルートは YAML mapping にしてください。")
    # 追加項目（メモ・撮影条件など）は許容し、無視する。綴り間違いに気付けるよう警告だけ出す。
    unknown_top_level = set(comparison_document) - COMPARISON_KEYS
    if unknown_top_level:
        LOGGER.warning(
            "comparison.yaml の追加トップレベル項目は使用されず無視します: %s",
            ", ".join(sorted(str(key) for key in unknown_top_level)),
        )
    raw_samples = comparison_document.get("samples")
    if not isinstance(raw_samples, list) or not 1 <= len(raw_samples) <= len(sources):
        raise ComparisonInputError(
            f"samples には1～{len(sources)}観測所を指定してください。"
        )

    image_files = [
        path
        for path in selected_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if len(raw_samples) != len(image_files):
        raise ComparisonInputError(
            "日付フォルダー内の対応画像数 "
            f"({len(image_files)}) と comparison.yaml の samples 件数 "
            f"({len(raw_samples)}) が一致しません。"
        )

    mask_template_value = comparison_document.get("mask_template")
    mask_template_path: Path | None = None
    normalized_polygons: tuple[list[list[float]], ...] | None = None
    if mask_template_value is not None:
        if not isinstance(mask_template_value, str) or not mask_template_value.strip():
            raise ComparisonInputError("mask_template は相対パス文字列にしてください。")
        candidate_template = Path(mask_template_value)
        if candidate_template.is_absolute():
            raise ComparisonInputError("mask_template は日付フォルダーからの相対パスにしてください。")
        mask_template_path = (selected_folder / candidate_template).resolve()
        if not mask_template_path.is_relative_to(source_root):
            raise ComparisonInputError("mask_template は入力データルート配下を指定してください。")
        if not mask_template_path.is_file():
            raise ComparisonInputError(f"mask_template がありません: {mask_template_path}")
        polygons, _template = _load_mask_template(mask_template_path)
        normalized_polygons = tuple(polygons)

    source_map = {source["source_id"]: source for source in sources}
    for index, raw_sample in enumerate(raw_samples, start=1):
        if isinstance(raw_sample, dict):
            source_id = raw_sample.get("source_id")
            if not isinstance(source_id, str) or source_id not in source_map:
                raise ComparisonInputError(
                    f"comparison.yaml の samples {index} に未登録の source_id "
                    f"があります: {source_id}"
                )

    raw_ids = [
        row.get("source_id")
        for row in raw_samples
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    ]
    duplicate_ids = {source_id for source_id in raw_ids if raw_ids.count(source_id) > 1}
    prepared_samples: list[PreparedSample] = []
    base_orientations: dict[str, Orientation] = {}

    for index, raw_sample in enumerate(raw_samples, start=1):
        if not isinstance(raw_sample, dict):
            prepared_samples.append(
                PreparedSample(None, None, None, None, None, f"samples の {index} 番目は mapping にしてください。")
            )
            continue

        source_id = raw_sample.get("source_id")
        source = source_map.get(source_id) if isinstance(source_id, str) else None
        source_name = source["display_name"] if source else None
        error: str | None = None

        unknown_sample_keys = set(raw_sample) - SAMPLE_KEYS
        if unknown_sample_keys:
            LOGGER.warning(
                "comparison.yaml の samples %d 番目の追加項目は使用されず無視します: %s",
                index,
                ", ".join(sorted(str(key) for key in unknown_sample_keys)),
            )
        if not isinstance(source_id, str) or source is None:
            error = f"未登録の source_id です: {source_id}"
        elif source_id in duplicate_ids:
            error = f"source_id が同じ日付内で重複しています: {source_id}"
        elif not isinstance(raw_sample.get("image"), str) or not raw_sample["image"].strip():
            error = "image に日付フォルダーからの相対パスが必要です。"

        image_path: Path | None = None
        if error is None:
            relative_image = Path(raw_sample["image"])
            if relative_image.is_absolute():
                error = "image は日付フォルダーからの相対パスにしてください。"
            else:
                resolved_image = (selected_folder / relative_image).resolve()
                if not resolved_image.is_relative_to(selected_folder):
                    error = "image が日付フォルダーの外を参照しています。"
                elif resolved_image.suffix.lower() not in IMAGE_SUFFIXES:
                    error = "対応形式は tif / tiff / fits / fit / fts です。"
                elif not resolved_image.is_file():
                    error = f"画像ファイルがありません: {raw_sample['image']}"
                else:
                    image_path = resolved_image
                    try:
                        probe_image = utils.loadImage(resolved_image)
                        if probe_image.ndim != 2:
                            error = "比較モードでは2次元グレースケール画像のみ対応します。"
                        del probe_image
                    except Exception as image_error:
                        error = f"画像を読み込めません: {image_error}"

        pixel_scale: float | None = None
        if error is None:
            try:
                pixel_scale = float(raw_sample["pixel_scale_arcsec_per_pixel"])
            except (KeyError, TypeError, ValueError):
                error = "pixel_scale_arcsec_per_pixel に正の数値が必要です。"
            else:
                if not math.isfinite(pixel_scale) or pixel_scale <= 0:
                    error = "pixel_scale_arcsec_per_pixel に正の有限値が必要です。"

        orientation: Orientation | None = None
        if error is None and source is not None:
            if source["orientation_policy"] == "fixed":
                if (
                    "north_vector" in raw_sample
                    or "north_angle_deg" in raw_sample
                    or "flip_x" in raw_sample
                ):
                    error = (
                        "fixed の観測所では日付別の north_vector / north_angle_deg / "
                        "flip_x を指定できません。"
                    )
                else:
                    orientation = _parse_orientation(source)
                    # Translation is observation-time dependent, so a date
                    # specific value is allowed even for a fixed source.
                    if "offset_normalized" in raw_sample:
                        try:
                            sample_offset = _parse_offset(
                                raw_sample["offset_normalized"]
                            )
                        except ValueError as offset_error:
                            error = str(offset_error)
                        else:
                            orientation = Orientation(
                                orientation.north_vector,
                                orientation.flip_x,
                                sample_offset,
                            )
            else:
                try:
                    orientation = _parse_orientation(raw_sample)
                except ValueError as orientation_error:
                    error = str(orientation_error)

        if isinstance(source_id, str) and orientation is not None:
            base_orientations[source_id] = orientation
            # Manual overrides from the orientation editor take precedence
            # over both sources.yaml (fixed) and comparison.yaml (per_sample).
            orientation = orientation_overrides.get(source_id, orientation)

        prepared_samples.append(
            PreparedSample(
                source_id if isinstance(source_id, str) else None,
                source_name,
                image_path,
                pixel_scale,
                orientation,
                error,
            )
        )

    return ComparisonPlan(
        selected_folder,
        source_root,
        comparison_date,
        tuple(sources),
        tuple(prepared_samples),
        mask_template_path,
        normalized_polygons,
        base_orientations,
        orientation_overrides,
        orientation_overrides_path,
    )


def _write_mask_template(
    plan: ComparisonPlan,
    source_id: str,
    image_path: Path,
    geometry: SolarGeometry,
    orientation: Orientation,
    polygons: list[list[list[float]]],
) -> Path:
    """Persist the selected base-image mask in normalized solar coordinates."""
    target_folder = plan.source_input_root / "mask_templates"
    target_folder.mkdir(parents=True, exist_ok=True)
    target_path = target_folder / f"{plan.comparison_date}_{source_id}.json"
    document = {
        "schema_version": 1,
        "coordinate_system": "solar_disk_normalized",
        "created_from": {
            "date": plan.comparison_date,
            "source_id": source_id,
            "image": image_path.name,
            "solar_geometry": {
                "center_x_px": geometry.center[0],
                "center_y_px": geometry.center[1],
                "solar_radius_px": geometry.radius,
            },
            "north_vector": {
                "x": orientation.north_vector[0],
                "y": orientation.north_vector[1],
            },
            "north_angle_deg": orientation.north_angle_deg,
            "flip_x": orientation.flip_x,
            "offset_normalized": {
                "x": orientation.offset_x,
                "y": orientation.offset_y,
            },
        },
        "regions": [
            {"id": index, "vertices": polygon}
            for index, polygon in enumerate(polygons, start=1)
        ],
    }
    target_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target_path


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read one UTF-8-BOM CSV while preserving its header and row values."""
    if not path.is_file():
        raise FileNotFoundError(f"解析結果 CSV がありません: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    """Write a UTF-8-BOM CSV and create its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_common_coordinate_csv(
    image_coordinate_path: Path,
    common_coordinate_path: Path,
    transform: SolarTransform,
    *,
    b0_deg: float = 0.0,
) -> None:
    """Convert centroid and bounding-box columns into normalized Cartesian coordinates."""
    fieldnames, rows = _read_csv(image_coordinate_path)
    pixel_columns = {
        "centroid_x_px",
        "centroid_y_px",
        "bbox_x_px",
        "bbox_y_px",
        "bbox_width_px",
        "bbox_height_px",
    }
    common_columns = [
        "centroid_x_common",
        "centroid_y_common",
        "bbox_x_common",
        "bbox_y_common",
        "bbox_width_common",
        "bbox_height_common",
        "centroid_latitude_deg",
        "centroid_longitude_deg",
    ]
    output_fields = [name for name in fieldnames if name not in pixel_columns]
    output_fields.extend(name for name in common_columns if name not in output_fields)

    for row in rows:
        try:
            pixel_x = float(row["centroid_x_px"])
            pixel_y = float(row["centroid_y_px"])
            common_x, common_y = transform.pixel_to_normalized(pixel_x, pixel_y)
            box_x = float(row["bbox_x_px"])
            box_y = float(row["bbox_y_px"])
            box_width = float(row["bbox_width_px"])
            box_height = float(row["bbox_height_px"])
            corners = [
                (box_x - 0.5, box_y - 0.5),
                (box_x + box_width - 0.5, box_y - 0.5),
                (box_x + box_width - 0.5, box_y + box_height - 0.5),
                (box_x - 0.5, box_y + box_height - 0.5),
            ]
            normalized_corners = transform.pixel_points_to_normalized(corners)
            x_values = [point[0] for point in normalized_corners]
            y_values = [point[1] for point in normalized_corners]
            minimum_x, maximum_x = min(x_values), max(x_values)
            minimum_y, maximum_y = min(y_values), max(y_values)
            row["centroid_x_common"] = f"{common_x:.6f}"
            row["centroid_y_common"] = f"{common_y:.6f}"
            row["bbox_x_common"] = f"{minimum_x:.6f}"
            row["bbox_y_common"] = f"{minimum_y:.6f}"
            row["bbox_width_common"] = f"{maximum_x - minimum_x:.6f}"
            row["bbox_height_common"] = f"{maximum_y - minimum_y:.6f}"
            heliographic = normalized_to_heliographic(common_x, common_y, b0_deg=b0_deg)
            if heliographic is None:
                row["centroid_latitude_deg"] = ""
                row["centroid_longitude_deg"] = ""
            else:
                latitude_deg, longitude_deg = heliographic
                row["centroid_latitude_deg"] = f"{latitude_deg:.6f}"
                row["centroid_longitude_deg"] = f"{longitude_deg:.6f}"
        except (KeyError, TypeError, ValueError):
            for column in common_columns:
                row[column] = ""

    _write_csv(common_coordinate_path, output_fields, rows)


def _write_coordinate_outputs(
    session_dir: Path,
    sources: list[dict[str, Any]],
    *,
    b0_deg: float = 0.0,
) -> None:
    """Move pixel CSVs into their coordinate folder and create common-coordinate copies."""
    for source in sources:
        source_id = str(source["source_id"])
        source_output = Path(source["output_dir"])
        transform = source["transform"]
        for file_name in COMPARISON_CSV_NAMES:
            original_path = source_output / file_name
            image_path = session_dir / "image_coordinates" / source_id / file_name
            common_path = session_dir / "common_coordinates" / source_id / file_name
            image_path.parent.mkdir(parents=True, exist_ok=True)
            original_path.replace(image_path)
            _write_common_coordinate_csv(
                image_path,
                common_path,
                transform,
                b0_deg=b0_deg,
            )


def _auto_match_common_spots(
    session_dir: Path,
    sources: list[dict[str, Any]],
    tolerance: float = MATCH_TOLERANCE_NORMALIZED,
) -> dict[str, Any]:
    """Match detections across observatories using one-to-one nearest assignments.

    Pairwise assignments use the Hungarian algorithm. Their edges are joined into
    multi-source groups only when no group contains two detections from one source.
    """
    detections: list[dict[str, Any]] = []
    by_source: dict[str, list[int]] = {}
    for source in sources:
        source_id = str(source["source_id"])
        path = (
            session_dir
            / "common_coordinates"
            / source_id
            / "sunspot_statistics.csv"
        )
        _fields, rows = _read_csv(path)
        by_source[source_id] = []
        for row in rows:
            try:
                x = float(row["centroid_x_common"])
                y = float(row["centroid_y_common"])
                label = str(row["label"])
            except (KeyError, TypeError, ValueError):
                continue
            index = len(detections)
            detections.append(
                {"source_id": source_id, "label": label, "x": x, "y": y}
            )
            by_source[source_id].append(index)

    edges: list[tuple[float, int, int]] = []
    source_ids = list(by_source)
    for first_index, first_source in enumerate(source_ids):
        for second_source in source_ids[first_index + 1 :]:
            first_nodes = by_source[first_source]
            second_nodes = by_source[second_source]
            if not first_nodes or not second_nodes:
                continue
            first_points = np.asarray(
                [[detections[index]["x"], detections[index]["y"]] for index in first_nodes],
                dtype=np.float64,
            )
            second_points = np.asarray(
                [[detections[index]["x"], detections[index]["y"]] for index in second_nodes],
                dtype=np.float64,
            )
            distances = np.linalg.norm(
                first_points[:, np.newaxis, :] - second_points[np.newaxis, :, :],
                axis=2,
            )
            # A plain distance-minimizing assignment can sacrifice a valid
            # in-tolerance pair to reduce the total cost of an out-of-range pair.
            # Penalize invalid edges enough to maximize the number of valid matches
            # first, then minimize distance among assignments with that cardinality.
            assignment_count = min(distances.shape)
            invalid_penalty = (assignment_count + 1) * (tolerance + 1.0)
            assignment_costs = np.where(
                distances <= tolerance,
                distances,
                invalid_penalty,
            )
            assigned_first, assigned_second = linear_sum_assignment(assignment_costs)
            for row_index, column_index in zip(assigned_first, assigned_second, strict=True):
                distance = float(distances[row_index, column_index])
                if distance <= tolerance:
                    edges.append(
                        (
                            distance,
                            first_nodes[int(row_index)],
                            second_nodes[int(column_index)],
                        )
                    )

    parents = list(range(len(detections)))
    members = {index: [index] for index in range(len(detections))}
    source_sets = {
        index: {str(detection["source_id"])}
        for index, detection in enumerate(detections)
    }

    def find(index: int) -> int:
        """Find a disjoint-set root with path compression."""
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for _distance, first_node, second_node in sorted(edges):
        first_root = find(first_node)
        second_root = find(second_node)
        if first_root == second_root:
            continue
        if source_sets[first_root].intersection(source_sets[second_root]):
            continue
        combined = members[first_root] + members[second_root]
        coordinates = np.asarray(
            [[detections[index]["x"], detections[index]["y"]] for index in combined],
            dtype=np.float64,
        )
        if len(coordinates) > 1:
            maximum_separation = float(
                np.max(
                    np.linalg.norm(
                        coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :],
                        axis=2,
                    )
                )
            )
            if maximum_separation > tolerance:
                continue
        parents[second_root] = first_root
        members[first_root] = combined
        source_sets[first_root].update(source_sets[second_root])
        members.pop(second_root)
        source_sets.pop(second_root)

    groups = [
        group
        for group in members.values()
        if len(group) >= 2
    ]
    groups.sort(
        key=lambda group: (
            -float(np.mean([detections[index]["y"] for index in group])),
            float(np.mean([detections[index]["x"] for index in group])),
        )
    )

    assignments: dict[tuple[str, str], dict[str, str]] = {}
    for group_index, group in enumerate(groups, start=1):
        common_id = f"CS{group_index:04d}"
        matched_count = str(len(group))
        for index in group:
            detection = detections[index]
            assignments[(str(detection["source_id"]), str(detection["label"]))] = {
                "common_sunspot_id": common_id,
                "matched_source_count": matched_count,
                "match_status": "matched",
            }

    matching_columns = [
        "common_sunspot_id",
        "matched_source_count",
        "match_status",
    ]
    for coordinate_folder in ("common_coordinates", "image_coordinates"):
        for source in sources:
            source_id = str(source["source_id"])
            path = session_dir / coordinate_folder / source_id / "sunspot_statistics.csv"
            fieldnames, rows = _read_csv(path)
            for column in matching_columns:
                if column not in fieldnames:
                    fieldnames.append(column)
            for row in rows:
                match = assignments.get((source_id, str(row.get("label", ""))))
                row.update(
                    match
                    or {
                        "common_sunspot_id": "",
                        "matched_source_count": "1",
                        "match_status": "unmatched",
                    }
                )
            _write_csv(path, fieldnames, rows)

    return {
        "algorithm": "pairwise_hungarian_with_unique_source_clustering",
        "tolerance_normalized": tolerance,
        "matched_group_count": len(groups),
        "matched_detection_count": sum(len(group) for group in groups),
        "unmatched_detection_count": len(detections)
        - sum(len(group) for group in groups),
    }


def _combine_coordinate_csv(
    session_dir: Path,
    coordinate_folder: str,
    file_name: str,
    sources: list[dict[str, Any]],
) -> None:
    """Combine per-source CSVs within one coordinate-specific output folder."""
    source_rows: list[tuple[dict[str, Any], dict[str, str]]] = []
    fieldnames = ["source_id", "source_name", "image"]
    for source in sources:
        source_file = (
            session_dir
            / coordinate_folder
            / str(source["source_id"])
            / file_name
        )
        current_fields, rows = _read_csv(source_file)
        for field in current_fields:
            if field not in fieldnames:
                fieldnames.append(field)
        source_rows.extend((source, row) for row in rows)

    output_path = session_dir / coordinate_folder / f"comparison_{file_name}"
    combined_rows = [
        {
            "source_id": str(source["source_id"]),
            "source_name": str(source["source_name"]),
            "image": str(source["image"]),
            **row,
        }
        for source, row in source_rows
    ]
    _write_csv(output_path, fieldnames, combined_rows)


def _display_stage_image(
    image: np.ndarray,
    transform: SolarTransform,
    *,
    binary: bool,
    output_size: int = 640,
) -> np.ndarray:
    """Normalize and rotate one processing stage into the common Cartesian view."""
    values = np.asarray(image, dtype=np.float32)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        display = np.zeros(values.shape, dtype=np.uint8)
    elif binary:
        display = np.clip(values, 0.0, 255.0).astype(np.uint8)
    else:
        low, high = np.percentile(finite_values, [1.0, 99.0])
        if high <= low:
            high = low + 1.0
        display = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(
            np.uint8
        )

    matrix = transform.common_view_matrix(output_size, radius_fraction=0.43)
    return cv2.warpAffine(
        display,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255 if binary else 0,
    )


def _registered_source_slots(
    sources: list[dict[str, Any]],
    registered_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> list[dict[str, Any] | None]:
    """登録順に成功済み観測所を並べ、未処理スロットを None にする。"""
    available = {str(source["source_id"]): source for source in sources}
    return [available.get(str(item["source_id"])) for item in registered_sources]


def _save_comparison_stage_summaries(
    session_dir: Path,
    sources: list[dict[str, Any]],
    registered_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    slot_notes: dict[str, str] | None = None,
) -> list[str]:
    """Create four fixed registration-order tiles for every comparison stage.

    ``slot_notes`` maps a source_id to the short ASCII reason shown in an empty
    slot (for example "Not provided"); the default font cannot draw Japanese.
    """
    source_slots = (
        _registered_source_slots(sources, registered_sources)
        if registered_sources is not None
        else list(sources[:4]) + [None] * max(0, 4 - len(sources))
    )
    image_size = 640
    tile_size = 360
    sheet_width = tile_size * 4
    sheet_height = tile_size + 112
    output_names: list[str] = []

    for stage_name, stage_title in COMPARISON_STAGES.items():
        sheet = Image.new("RGB", (sheet_width, sheet_height), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), f"Comparison - {stage_title}", fill=(245, 245, 245))
        draw.text(
            (16, 38),
            "Common Cartesian view: +X right, +Y north",
            fill=(175, 175, 175),
        )

        for index in range(4):
            left = index * tile_size
            source = source_slots[index] if index < len(source_slots) else None
            if source is None:
                if registered_sources is not None and index < len(registered_sources):
                    missing_id = str(registered_sources[index]["source_id"])
                    draw.text((left + 12, 72), missing_id, fill=(245, 245, 245))
                    note = (slot_notes or {}).get(missing_id, "Not processed")
                else:
                    note = "Not processed"
                draw.text((left + 16, 100), note, fill=(150, 150, 150))
                continue
            source_id = str(source["source_id"])
            stage_path = (
                Path(source["output_dir"])
                / ".comparison_stages"
                / f"{stage_name}.npy"
            )
            if not stage_path.is_file():
                draw.text((left + 16, 100), "Stage image unavailable", fill=(220, 120, 120))
                continue
            stage_array = np.load(stage_path, allow_pickle=False)
            display = _display_stage_image(
                stage_array,
                source["transform"],
                binary=stage_name == "binary",
                output_size=image_size,
            )
            tile_image = Image.fromarray(display).convert("RGB")
            tile_image.thumbnail((tile_size - 24, tile_size - 24))
            draw.text(
                (left + 12, 72),
                f"{source_id}  |  {source.get('sunspot_count', '?')} spots",
                fill=(245, 245, 245),
            )
            paste_x = left + (tile_size - tile_image.width) // 2
            paste_y = 108 + (tile_size - 24 - tile_image.height) // 2
            sheet.paste(tile_image, (paste_x, paste_y))

        output_name = f"comparison_summary_{stage_name}.png"
        sheet.save(session_dir / output_name)
        output_names.append(output_name)

    return output_names


def _load_matched_detections(
    session_dir: Path,
    sources: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Load common-coordinate centroids and assigned common IDs per source."""
    detections_by_source: dict[str, list[dict[str, Any]]] = {}
    for source in sources:
        source_id = str(source["source_id"])
        path = (
            session_dir
            / "common_coordinates"
            / source_id
            / "sunspot_statistics.csv"
        )
        items: list[dict[str, Any]] = []
        if path.is_file():
            _fields, rows = _read_csv(path)
            for row in rows:
                try:
                    x = float(row["centroid_x_common"])
                    y = float(row["centroid_y_common"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not np.isfinite(x) or not np.isfinite(y):
                    continue
                common_id = str(row.get("common_sunspot_id") or "").strip()
                items.append(
                    {
                        "x": x,
                        "y": y,
                        "common_id": common_id,
                        "matched": bool(common_id),
                    }
                )
        detections_by_source[source_id] = items
    return detections_by_source


def _build_matched_overlays(
    detections: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    output_size: int,
    radius_fraction: float,
    measure_text: Any,
) -> list[dict[str, Any]]:
    """Compute marker/label overlay primitives for one common-view tile."""
    center = (output_size - 1) / 2.0
    radius = output_size * radius_fraction
    scale = width / float(output_size)
    occupied: list[tuple[float, float, float, float]] = []
    overlays: list[dict[str, Any]] = []
    matched_placements: list[dict[str, Any]] = []

    for detection in detections:
        pixel_x = (center + radius * float(detection["x"])) * scale
        pixel_y = (center - radius * float(detection["y"])) * scale
        if not (0.0 <= pixel_x < width and 0.0 <= pixel_y < height):
            continue
        if not detection["matched"]:
            overlays.append(
                {"kind": "unmatched", "x": pixel_x, "y": pixel_y, "r": 1.5}
            )
            continue

        marker_radius = 4.0
        occupied.append(
            (
                pixel_x - marker_radius - 1,
                pixel_y - marker_radius - 1,
                pixel_x + marker_radius + 1,
                pixel_y + marker_radius + 1,
            )
        )
        label = str(detection["common_id"])
        text_width, text_height = measure_text(label)
        text_x, text_y = _place_label(
            width,
            height,
            pixel_x,
            pixel_y,
            text_width,
            text_height,
            occupied,
        )
        rect = (
            text_x - 1,
            text_y - 1,
            text_x + text_width + 1,
            text_y + text_height + 1,
        )
        occupied.append(rect)
        matched_placements.append(
            {
                "kind": "matched",
                "x": pixel_x,
                "y": pixel_y,
                "r": marker_radius,
                "label": label,
                "label_x": text_x,
                "label_y": text_y,
                "text_width": text_width,
                "text_height": text_height,
            }
        )

    for placement in matched_placements:
        marker_x = float(placement["x"])
        marker_y = float(placement["y"])
        left = float(placement["label_x"])
        top = float(placement["label_y"])
        right = left + float(placement["text_width"])
        bottom = top + float(placement["text_height"])
        target_x = min(max(marker_x, left), right)
        target_y = min(max(marker_y, top), bottom)
        distance = ((target_x - marker_x) ** 2 + (target_y - marker_y) ** 2) ** 0.5
        leader = None
        if distance > 10:
            start_x = marker_x + (target_x - marker_x) * (5.0 / distance)
            start_y = marker_y + (target_y - marker_y) * (5.0 / distance)
            leader = (start_x, start_y, target_x, target_y)
        placement["leader"] = leader
        overlays.append(placement)
    return overlays


def _draw_overlays_on_image(
    image: Image.Image,
    overlays: list[dict[str, Any]],
    *,
    font: ImageFont.ImageFont,
) -> None:
    draw = ImageDraw.Draw(image)
    for item in overlays:
        if item["kind"] == "unmatched":
            r = float(item["r"])
            x = float(item["x"])
            y = float(item["y"])
            draw.ellipse((x - r, y - r, x + r, y + r), outline=(170, 170, 170), width=1)
            continue

        x = float(item["x"])
        y = float(item["y"])
        r = float(item["r"])
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(255, 220, 80), width=1)
        leader = item.get("leader")
        if leader is not None:
            draw.line(leader, fill=(210, 190, 60), width=1)
        label = str(item["label"])
        box = draw.textbbox((0, 0), label, font=font, stroke_width=1)
        draw.text(
            (float(item["label_x"]) - box[0], float(item["label_y"]) - box[1]),
            label,
            font=font,
            fill=(255, 235, 120),
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )


def _draw_matched_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    output_size: int,
    radius_fraction: float,
    font: ImageFont.ImageFont,
) -> None:
    """Draw matched common IDs and unmatched detections on one common-view tile."""
    draw = ImageDraw.Draw(image)

    def measure_text(label: str) -> tuple[int, int]:
        box = draw.textbbox((0, 0), label, font=font, stroke_width=1)
        return box[2] - box[0], box[3] - box[1]

    overlays = _build_matched_overlays(
        detections,
        width=image.width,
        height=image.height,
        output_size=output_size,
        radius_fraction=radius_fraction,
        measure_text=measure_text,
    )
    _draw_overlays_on_image(image, overlays, font=font)


def _place_label(
    width: int,
    height: int,
    marker_x: float,
    marker_y: float,
    text_width: int,
    text_height: int,
    occupied: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Find a free label position near a marker using growing rings."""
    candidates: list[tuple[float, int, float, float]] = []
    for ring_index, ring in enumerate((9.0, 14.0, 20.0, 28.0, 38.0, 50.0, 64.0, 80.0, 98.0)):
        for direction in range(16):
            angle = 2.0 * math.pi * direction / 16.0
            center_x = marker_x + ring * math.cos(angle)
            center_y = marker_y + ring * math.sin(angle)
            text_x = min(
                max(2.0, center_x - text_width / 2.0),
                max(2.0, width - text_width - 2.0),
            )
            text_y = min(
                max(2.0, center_y - text_height / 2.0),
                max(2.0, height - text_height - 2.0),
            )
            rect = (
                text_x - 1,
                text_y - 1,
                text_x + text_width + 1,
                text_y + text_height + 1,
            )
            overlap = sum(_rectangle_overlap(rect, other) for other in occupied)
            if overlap <= 0.0:
                return text_x, text_y
            candidates.append((overlap, ring_index, text_x, text_y))
    best = min(candidates, key=lambda item: (item[0], item[1]))
    return best[2], best[3]


def _rectangle_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return the intersection area of two axis-aligned rectangles."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    return (right - left) * (bottom - top)


def _save_matched_tile_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _save_matched_tile_svg(
    image: Image.Image,
    path: Path,
    *,
    title: str,
    overlays: list[dict[str, Any]],
) -> None:
    """Save one matched tile as SVG with an embedded raster background and vector overlays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    width, height = image.size
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"',
        f'     width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"  <title>{_svg_escape(title)}</title>",
        f'  <image x="0" y="0" width="{width}" height="{height}" href="data:image/png;base64,{encoded}" />',
        '  <g id="matched-overlays" fill="none" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for item in overlays:
        if item["kind"] == "unmatched":
            parts.append(
                f'    <circle cx="{item["x"]:.2f}" cy="{item["y"]:.2f}" r="{item["r"]:.2f}" '
                'fill="none" stroke="#A8A8A8" stroke-width="0.8" />'
            )
            continue
        parts.append(
            f'    <circle cx="{item["x"]:.2f}" cy="{item["y"]:.2f}" r="{item["r"]:.2f}" '
            'fill="none" stroke="#FFDC50" stroke-width="0.9" />'
        )
        leader = item.get("leader")
        if leader is not None:
            x1, y1, x2, y2 = leader
            parts.append(
                f'    <line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                'stroke="#D2BE3C" stroke-width="0.8" />'
            )
        label = _svg_escape(str(item["label"]))
        x = float(item["label_x"])
        y = float(item["label_y"]) + float(item["text_height"]) * 0.85
        parts.append(
            f'    <text x="{x:.2f}" y="{y:.2f}" font-size="10" font-family="monospace" '
            'fill="#FFEB78" stroke="#000000" stroke-width="0.6" paint-order="stroke fill">'
            f"{label}</text>"
        )
    parts.append("  </g>")
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _save_comparison_matched_summary(
    session_dir: Path,
    sources: list[dict[str, Any]],
    registered_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> str | None:
    """Save a summary image with matched common sunspot IDs plotted on each tile."""
    if not sources:
        return None
    source_slots = (
        _registered_source_slots(sources, registered_sources)
        if registered_sources is not None
        else list(sources[:4]) + [None] * max(0, 4 - len(sources))
    )
    detections_by_source = _load_matched_detections(session_dir, sources)
    image_size = 800
    radius_fraction = 0.43
    tile_size = 440
    header_height = 110
    sheet = Image.new("RGB", (tile_size * 4, tile_size + header_height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    header_font = ImageFont.load_default(size=13)
    draw.text(
        (16, 12),
        "Comparison - Matched sunspots",
        fill=(245, 245, 245),
        font=header_font,
    )
    draw.text(
        (16, 36),
        "Yellow circle / CSxxxx = matched common ID. Gray dot = unmatched.",
        fill=(175, 175, 175),
        font=font,
    )
    tiles_dir = session_dir / "comparison_summary_matched_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    for index in range(4):
        left = index * tile_size
        source = source_slots[index] if index < len(source_slots) else None
        if source is None:
            if registered_sources is not None and index < len(registered_sources):
                draw.text(
                    (left + 12, 72),
                    str(registered_sources[index]["source_id"]),
                    fill=(245, 245, 245),
                    font=font,
                )
            draw.text(
                (left + 16, 96),
                "Not processed",
                fill=(150, 150, 150),
                font=font,
            )
            continue

        source_id = str(source["source_id"])
        stages_folder = Path(source["output_dir"]) / ".comparison_stages"
        stage_path = stages_folder / f"{MATCHED_SUMMARY_STAGE}.npy"
        if not stage_path.is_file():
            stage_path = stages_folder / "raw.npy"
        if not stage_path.is_file():
            draw.text(
                (left + 16, 96),
                "Stage image unavailable",
                fill=(220, 120, 120),
                font=font,
            )
            continue

        stage_array = np.load(stage_path, allow_pickle=False)
        display = _display_stage_image(
            stage_array,
            source["transform"],
            binary=False,
            output_size=image_size,
        )
        base_full = Image.fromarray(display).convert("RGB")
        detections = detections_by_source.get(source_id, [])
        matched_count = sum(1 for item in detections if item["matched"])

        tile_label = (
            f"{source_id}  |  {source.get('source_name', '')}  |  "
            f"{len(detections)} spots  |  matched {matched_count}"
        )

        # SVG: full-resolution raster background + vector overlays.
        measure_full = ImageDraw.Draw(base_full)
        def _measure_full(label: str, _draw: ImageDraw.ImageDraw = measure_full) -> tuple[int, int]:
            box = _draw.textbbox((0, 0), label, font=font, stroke_width=1)
            return box[2] - box[0], box[3] - box[1]
        overlays_full = _build_matched_overlays(
            detections,
            width=base_full.width,
            height=base_full.height,
            output_size=image_size,
            radius_fraction=radius_fraction,
            measure_text=_measure_full,
        )
        _save_matched_tile_svg(
            base_full,
            tiles_dir / f"{source_id}.svg",
            title=tile_label,
            overlays=overlays_full,
        )

        # PNG/sheet: draw overlays at thumbnail size so thin lines remain visible.
        tile_image = base_full.copy()
        tile_image.thumbnail((tile_size - 24, tile_size - 24))
        measure_tile = ImageDraw.Draw(tile_image)
        def _measure_tile(label: str, _draw: ImageDraw.ImageDraw = measure_tile) -> tuple[int, int]:
            box = _draw.textbbox((0, 0), label, font=font, stroke_width=1)
            return box[2] - box[0], box[3] - box[1]
        overlays_tile = _build_matched_overlays(
            detections,
            width=tile_image.width,
            height=tile_image.height,
            output_size=image_size,
            radius_fraction=radius_fraction,
            measure_text=_measure_tile,
        )
        _draw_overlays_on_image(tile_image, overlays_tile, font=font)
        _save_matched_tile_image(tile_image, tiles_dir / f"{source_id}.png")
        draw.text(
            (left + 12, 72),
            f"{source_id}  |  {len(detections)} spots  |  matched {matched_count}",
            fill=(245, 245, 245),
            font=header_font,
        )
        paste_x = left + (tile_size - tile_image.width) // 2
        paste_y = 108 + (tile_size - 24 - tile_image.height) // 2
        sheet.paste(tile_image, (paste_x, paste_y))

    output_path = session_dir / MATCHED_SUMMARY_FILENAME
    sheet.save(output_path)
    return output_path.name


def _run_orientation_editor(
    plan: ComparisonPlan,
    preview_cache: dict[
        str,
        tuple[np.ndarray, tuple[tuple[float, float], float], SolarGeometry, SolarTransform],
    ],
    preview_slots_by_source: dict[
        str,
        tuple[str, np.ndarray | None, SolarTransform | None],
    ],
    active_overrides: dict[str, Orientation],
    editor_settings: dict[str, Any],
    run_logger: RunLogger,
) -> tuple[dict[str, Orientation] | None, dict[str, Orientation]]:
    """Show the optional manual orientation dialog and persist its result.

    Returns the adjusted orientations (``None`` when the dialog was skipped or
    cancelled) and the overrides that are currently persisted. Cancelling keeps
    the configured YAML orientation, which is the least surprising behaviour for
    a non-interactive fallback.
    """
    provided_ids = [
        sample.source_id
        for sample in plan.samples
        if sample.error is None and sample.source_id is not None
    ]
    available_ids = [source_id for source_id in provided_ids if source_id in preview_cache]
    if len(available_ids) < 2:
        LOGGER.warning(
            "向き調整ダイアログには2観測所以上の有効な画像が必要です。YAML の向きで続行します。"
        )
        return None, active_overrides

    reference_id = editor_settings["reference_source_id"]
    if reference_id not in available_ids:
        if reference_id is not None:
            LOGGER.warning(
                "reference_source_id=%s は利用できません。先頭の観測所を基準にします。",
                reference_id,
            )
        reference_id = available_ids[0]

    display_names = {
        str(source["source_id"]): str(source["display_name"])
        for source in plan.sources
    }
    reference_image, _reference_geometry_tuple, reference_geometry, reference_transform = (
        preview_cache[reference_id]
    )
    reference = ReferenceOverlay(
        source_id=reference_id,
        source_name=display_names.get(reference_id, reference_id),
        image=reference_image,
        geometry=reference_geometry,
        orientation=reference_transform.orientation,
    )

    entries = [
        OrientationEntry(
            source_id=source_id,
            source_name=display_names.get(source_id, source_id),
            image=preview_cache[source_id][0],
            geometry=preview_cache[source_id][2],
            orientation=preview_cache[source_id][3].orientation,
            base_orientation=plan.base_orientations.get(
                source_id,
                preview_cache[source_id][3].orientation,
            ),
        )
        for source_id in available_ids
        if source_id != reference_id
    ]
    if not entries:
        LOGGER.warning("向き調整の対象がありません。YAML の向きで続行します。")
        return None, active_overrides

    try:
        adjusted = edit_orientations(
            reference,
            entries,
            int(editor_settings["preview_size"]),
        )
    except Exception:
        LOGGER.exception(
            "向き調整ダイアログを表示できませんでした。YAML の向きで続行します。"
        )
        return None, active_overrides
    if adjusted is None:
        LOGGER.info("向き調整はキャンセルされました。YAML の向きで続行します。")
        return None, active_overrides

    for source_id, orientation in adjusted.items():
        cached = preview_cache.get(source_id)
        if cached is None:
            continue
        image, geometry_tuple, geometry, _previous_transform = cached
        transform = SolarTransform(geometry, orientation)
        preview_cache[source_id] = (image, geometry_tuple, geometry, transform)
        preview_slots_by_source[source_id] = (
            f"{source_id} / {display_names.get(source_id, source_id)}",
            image,
            transform,
        )

    # Keep overrides for sources that were not part of this dialog so that a
    # partially supplied day does not silently discard another day's values.
    saved_overrides = dict(active_overrides)
    for source_id, orientation in adjusted.items():
        base_orientation = plan.base_orientations.get(source_id)
        if base_orientation is None:
            continue
        if _orientations_equivalent(orientation, base_orientation):
            saved_overrides.pop(source_id, None)
        else:
            saved_overrides[source_id] = orientation
    try:
        _write_orientation_overrides(
            plan.orientation_overrides_path,
            plan.comparison_date,
            saved_overrides,
        )
    except OSError:
        LOGGER.exception(
            "向きの上書き設定を保存できませんでした: %s",
            plan.orientation_overrides_path,
        )
        return adjusted, active_overrides

    run_logger.record_event(
        "comparison_orientation_overrides_saved",
        {
            "path": str(plan.orientation_overrides_path),
            "override_count": len(saved_overrides),
            "overrides": {
                source_id: {
                    "north_angle_deg": round(orientation.north_angle_deg, 4),
                    "flip_x": bool(orientation.flip_x),
                    "offset_normalized": {
                        "x": round(orientation.offset_x, 6),
                        "y": round(orientation.offset_y, 6),
                    },
                }
                for source_id, orientation in saved_overrides.items()
            },
        },
    )
    return adjusted, saved_overrides


def run_comparison(
    plan: ComparisonPlan,
    base_config: dict[str, Any],
    run_logger: RunLogger,
) -> dict[str, Any]:
    """Process available source images and create the combined comparison outputs."""
    comparison_settings = _load_comparison_settings(base_config)
    matching_tolerance = comparison_settings["matching_tolerance_normalized"]
    angular_min = comparison_settings["angular_radius_warning_min_arcsec"]
    angular_max = comparison_settings["angular_radius_warning_max_arcsec"]
    b0_deg = comparison_settings["heliographic_b0_deg"]
    editor_settings = _load_orientation_editor_settings(base_config)
    active_overrides = dict(plan.orientation_overrides)
    effective_orientations = {
        sample.source_id: sample.orientation
        for sample in plan.samples
        if sample.source_id is not None and sample.orientation is not None
    }

    result_rows: list[dict[str, Any]] = []
    successful_sources: list[dict[str, Any]] = []
    final_previews: list[dict[str, Any]] = []
    supplied_ids = {
        sample.source_id for sample in plan.samples if sample.source_id is not None
    }
    source_map = {source["source_id"]: source for source in plan.sources}
    normalized_polygons = (
        [list(map(list, polygon)) for polygon in plan.normalized_polygons]
        if plan.normalized_polygons is not None
        else None
    )
    generated_mask_path: Path | None = None

    for source_id, source in source_map.items():
        if source_id not in supplied_ids:
            result_rows.append(
                {
                    "source_id": source_id,
                    "source_name": source["display_name"],
                    "status": "not_provided",
                    "reason": "comparison.yaml にサンプルがありません。",
                }
            )

    preview_cache: dict[
        str,
        tuple[np.ndarray, tuple[tuple[float, float], float], SolarGeometry, SolarTransform],
    ] = {}
    preview_slots_by_source: dict[str, tuple[str, np.ndarray | None, SolarTransform | None]] = {}
    for candidate in plan.samples:
        if (
            candidate.error is not None
            or candidate.source_id is None
            or candidate.source_name is None
            or candidate.image_path is None
            or candidate.orientation is None
        ):
            continue
        try:
            preview_image = utils.loadImage(candidate.image_path)
            if preview_image.ndim != 2:
                continue
            preview_geometry_tuple = ldr.find_solar_geometry(
                preview_image,
                min2_config=base_config.get("MIN2"),
                image_path=candidate.image_path,
            )
            preview_geometry = SolarGeometry(
                preview_geometry_tuple[0],
                preview_geometry_tuple[1],
            )
            preview_transform = SolarTransform(
                preview_geometry,
                candidate.orientation,
            )
            preview_cache[candidate.source_id] = (
                preview_image,
                preview_geometry_tuple,
                preview_geometry,
                preview_transform,
            )
            preview_slots_by_source[candidate.source_id] = (
                f"{candidate.source_id} / {candidate.source_name}",
                preview_image,
                preview_transform,
            )
        except Exception:
            LOGGER.debug(
                "マスク画面用プレビューを準備できませんでした: %s",
                candidate.source_id,
                exc_info=True,
            )

    if editor_settings["enabled"] and preview_cache:
        adjusted, active_overrides = _run_orientation_editor(
            plan,
            preview_cache,
            preview_slots_by_source,
            active_overrides,
            editor_settings,
            run_logger,
        )
        if adjusted is not None:
            effective_orientations.update(adjusted)

    for sample_index, sample in enumerate(plan.samples, start=1):
        if sample.error is not None:
            result_rows.append(
                {
                    "source_id": sample.source_id,
                    "source_name": sample.source_name,
                    "status": "skipped_invalid_input",
                    "reason": sample.error,
                }
            )
            run_logger.record_event(
                "comparison_sample_skipped",
                {"sample_index": sample_index, "source_id": sample.source_id, "reason": sample.error},
            )
            continue

        assert sample.source_id is not None
        assert sample.source_name is not None
        assert sample.image_path is not None
        assert sample.pixel_scale is not None
        assert sample.orientation is not None

        source_output = run_logger.session_dir / sample.source_id
        source_output.mkdir(parents=True, exist_ok=True)
        source_started_event_count = len(run_logger.data["events"])

        try:
            cached_preview = preview_cache.get(sample.source_id)
            if cached_preview is None:
                image = utils.loadImage(sample.image_path)
                if image.ndim != 2:
                    raise ValueError("比較モードでは2次元グレースケール画像のみ対応します。")
                geometry_tuple = ldr.find_solar_geometry(
                    image,
                    min2_config=base_config.get("MIN2"),
                    image_path=sample.image_path,
                )
                geometry = SolarGeometry(geometry_tuple[0], geometry_tuple[1])
                effective_orientation = effective_orientations.get(
                    sample.source_id,
                    sample.orientation,
                )
                transform = SolarTransform(geometry, effective_orientation)
            else:
                image, geometry_tuple, geometry, transform = cached_preview
            preview_slots_by_source[sample.source_id] = (
                f"{sample.source_id} / {sample.source_name}",
                image,
                transform,
            )
            angular_radius = geometry.radius * sample.pixel_scale
            angular_warning = not angular_min <= angular_radius <= angular_max
            if angular_warning:
                LOGGER.warning(
                    "%s の太陽角半径が暫定範囲外です: %.2f arcsec",
                    sample.source_id,
                    angular_radius,
                )

            sample_config = copy.deepcopy(base_config)
            sample_config["Paths"]["input_image"] = str(sample.image_path)
            sample_config["Display"] = dict(sample_config.get("Display") or {})

            pixel_polygons: list[np.ndarray] | None = None
            if normalized_polygons is not None:
                pixel_polygons = [
                    transform.normalized_points_to_pixel(polygon)
                    for polygon in normalized_polygons
                ]

            run_logger.record_event(
                "comparison_sample_started",
                {
                    "source_id": sample.source_id,
                    "source_name": sample.source_name,
                    "image": str(sample.image_path),
                    "pixel_scale_arcsec_per_pixel": sample.pixel_scale,
                    "solar_angular_radius_arcsec": angular_radius,
                    "angular_radius_warning": angular_warning,
                    "orientation": transform.as_dict(),
                    "mask_template": str(plan.mask_template_path or generated_mask_path)
                    if plan.mask_template_path or generated_mask_path
                    else None,
                },
            )

            dialog_previews = None
            editor_index = 0
            if normalized_polygons is None:
                dialog_previews = [
                    preview_slots_by_source.get(
                        str(registered_source["source_id"]),
                        (
                            f"{registered_source['source_id']} / "
                            f"{registered_source['display_name']}",
                            None,
                            None,
                        ),
                    )
                    for registered_source in plan.sources
                ]
                editor_index = next(
                    index
                    for index, registered_source in enumerate(plan.sources)
                    if registered_source["source_id"] == sample.source_id
                )

            spot_count = process_image(
                config=sample_config,
                run_logger=run_logger,
                output_dir=source_output,
                solar_geometry_override=geometry_tuple,
                mask_polygons=pixel_polygons,
                mask_preview_images=dialog_previews,
                mask_editor_transform=transform if normalized_polygons is None else None,
                mask_editor_index=editor_index,
                export_comparison_stages=True,
                final_preview_collector=final_previews,
                final_preview_label=f"{sample.source_id} / {sample.source_name}",
            )

            if normalized_polygons is None:
                selection_events = [
                    event
                    for event in run_logger.data["events"][source_started_event_count:]
                    if event["event"] == "mask_regions_selected"
                ]
                if not selection_events:
                    raise RuntimeError("基準画像の共通マスク選択イベントを取得できませんでした。")
                selected_regions = selection_events[-1]["details"].get("regions", [])
                normalized_polygons = [
                    transform.rectangle_to_normalized_polygon(
                        (
                            float(region["x"]),
                            float(region["y"]),
                            float(region["width"]),
                            float(region["height"]),
                        )
                    )
                    for region in selected_regions
                ]
                generated_mask_path = _write_mask_template(
                    plan,
                    sample.source_id,
                    sample.image_path,
                    geometry,
                    transform.orientation,
                    normalized_polygons,
                )
                run_logger.record_event(
                    "comparison_mask_template_created",
                    {
                        "source_id": sample.source_id,
                        "path": str(generated_mask_path),
                        "region_count": len(normalized_polygons),
                    },
                )

            successful_sources.append(
                {
                    "source_id": sample.source_id,
                    "source_name": sample.source_name,
                    "image": sample.image_path.name,
                    "image_path": str(sample.image_path),
                    "pixel_scale_arcsec_per_pixel": sample.pixel_scale,
                    "solar_geometry": {
                        "center_x_px": geometry.center[0],
                        "center_y_px": geometry.center[1],
                        "radius_px": geometry.radius,
                        "angular_radius_arcsec": angular_radius,
                    },
                    "orientation": transform.as_dict(),
                    "transform": transform,
                    "output_dir": str(source_output),
                    "sunspot_count": int(spot_count),
                    "mask_region_count": len(normalized_polygons or []),
                    "mask_template": str(plan.mask_template_path or generated_mask_path)
                    if plan.mask_template_path or generated_mask_path
                    else None,
                }
            )
            result_rows.append(
                {
                    "source_id": sample.source_id,
                    "source_name": sample.source_name,
                    "status": "success",
                    "sunspot_count": int(spot_count),
                    "output_dir": str(source_output),
                    "solar_angular_radius_arcsec": angular_radius,
                    "angular_radius_warning": angular_warning,
                }
            )
            run_logger.record_event(
                "comparison_sample_completed",
                {"source_id": sample.source_id, "sunspot_count": int(spot_count)},
            )
        except Exception as error:
            LOGGER.exception("比較サンプル %s の処理に失敗しました。", sample.source_id)
            result_rows.append(
                {
                    "source_id": sample.source_id,
                    "source_name": sample.source_name,
                    "status": "failed_processing",
                    "reason": str(error),
                }
            )
            run_logger.record_event(
                "comparison_sample_failed",
                {
                    "source_id": sample.source_id,
                    "error_type": type(error).__name__,
                    "reason": str(error),
                },
            )

    successful_ids = {source["source_id"] for source in successful_sources}
    all_success = len(successful_ids) == 4
    if all_success:
        overall_status = "success"
    elif successful_sources:
        overall_status = "partial_success"
    else:
        overall_status = "failed"

    summary_images: list[str] = []
    matching_summary: dict[str, Any] = {
        "algorithm": "pairwise_hungarian_with_unique_source_clustering",
        "tolerance_normalized": matching_tolerance,
        "matched_group_count": 0,
        "matched_detection_count": 0,
        "unmatched_detection_count": 0,
    }
    if successful_sources:
        status_notes = {
            "not_provided": "Not provided",
            "skipped_invalid_input": "Skipped (invalid input)",
            "failed_processing": "Failed (see log)",
        }
        slot_notes = {
            str(row["source_id"]): status_notes[row["status"]]
            for row in result_rows
            if row.get("source_id") and row["status"] in status_notes
        }
        summary_images = _save_comparison_stage_summaries(
            run_logger.session_dir,
            successful_sources,
            plan.sources,
            slot_notes,
        )
        _write_coordinate_outputs(
            run_logger.session_dir,
            successful_sources,
            b0_deg=b0_deg,
        )
        matching_summary = _auto_match_common_spots(
            run_logger.session_dir,
            successful_sources,
            tolerance=matching_tolerance,
        )
        run_logger.record_event("comparison_sunspots_matched", matching_summary)
        for coordinate_folder in ("image_coordinates", "common_coordinates"):
            for csv_name in COMPARISON_CSV_NAMES:
                _combine_coordinate_csv(
                    run_logger.session_dir,
                    coordinate_folder,
                    csv_name,
                    successful_sources,
                )
        matched_summary_image = _save_comparison_matched_summary(
            run_logger.session_dir,
            successful_sources,
            plan.sources,
        )
        if matched_summary_image is not None:
            summary_images.append(matched_summary_image)
            run_logger.record_event(
                "comparison_matched_summary_saved",
                {
                    "path": str(run_logger.session_dir / matched_summary_image),
                    "stage": MATCHED_SUMMARY_STAGE,
                },
            )
        for source in successful_sources:
            shutil.rmtree(
                Path(source["output_dir"]) / ".comparison_stages",
                ignore_errors=True,
            )
            source.pop("transform", None)

    summary = {
        "comparison_date": plan.comparison_date,
        "registered_sources": [
            {
                "source_id": source["source_id"],
                "display_name": source["display_name"],
                "orientation_policy": source["orientation_policy"],
            }
            for source in plan.sources
        ],
        "samples": result_rows,
        "successful_sources": successful_sources,
        "mask_template": str(plan.mask_template_path or generated_mask_path)
        if plan.mask_template_path or generated_mask_path
        else None,
        "matching": matching_summary,
        "comparison_settings": {
            "matching": {
                "tolerance_normalized": matching_tolerance,
                "tolerance_unit": "solar_radius_fraction",
            },
            "angular_radius_warning_arcsec": {
                "min": angular_min,
                "max": angular_max,
                "unit": "arcsec",
            },
            "heliographic": {
                "b0_deg": b0_deg,
                "longitude_convention": "stonyhurst",
                "latitude_unit": "deg",
                "longitude_unit": "deg",
            },
            "orientation_editor": {
                "enabled": bool(editor_settings["enabled"]),
                "reference_source_id": editor_settings["reference_source_id"],
                "preview_size": editor_settings["preview_size"],
            },
        },
        "orientation_overrides": {
            "path": str(plan.orientation_overrides_path)
            if plan.orientation_overrides_path.is_file()
            else None,
            "applied": {
                source_id: {
                    "north_angle_deg": orientation.north_angle_deg,
                    "flip_x": bool(orientation.flip_x),
                    "offset_normalized": {
                        "x": orientation.offset_x,
                        "y": orientation.offset_y,
                    },
                }
                for source_id, orientation in active_overrides.items()
            },
        },
        "comparison_summary_images": summary_images,
        "coordinate_csv_directories": {
            "image_coordinates": str(run_logger.session_dir / "image_coordinates"),
            "common_coordinates": str(run_logger.session_dir / "common_coordinates"),
        },
        "overall_status": overall_status,
        "output_directory": str(run_logger.session_dir),
    }
    summary_path = run_logger.session_dir / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    run_logger.record_event(
        "comparison_completed",
        {
            "overall_status": overall_status,
            "successful_sample_count": len(successful_sources),
            "sample_count": len(plan.samples),
            "summary_path": str(summary_path),
        },
    )
    if final_previews:
        show_comparison_final_previews(final_previews)
    return summary
