"""Batch processing for solar images (full/lightweight modes)."""

from __future__ import annotations

import copy
import csv
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.main import process_image
from src.package.run_logger import RunLogger

LOGGER = logging.getLogger("sunspot.batch")
SUPPORTED_IMAGE_SUFFIXES = frozenset({".tif", ".tiff", ".fits", ".fit", ".fts"})
SUMMARY_CSV_NAME = "batch_summary.csv"
SUMMARY_FIELDS = [
    "file_name",
    "file_path",
    "file_type",
    "status",
    "image_width_px",
    "image_height_px",
    "image_dtype",
    "sunspot_count",
    "excluded_sunspot_count",
    "statistics_csv",
    "exclusion_list_csv",
    "output_directory",
    "error",
]
MAX_WORKERS = 8
CSV_UPDATE_INTERVAL = 10


class BatchInputError(ValueError):
    """Raised when a folder does not contain supported image files."""


def discover_batch_images(folder: str | Path) -> list[Path]:
    """Return supported image files directly inside a selected folder."""
    input_folder = Path(folder).expanduser().resolve()
    if not input_folder.is_dir():
        raise BatchInputError(f"選択したフォルダーが存在しません: {input_folder}")
    image_files = sorted(
        (
            p
            for p in input_folder.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda p: (p.name.casefold(), p.name),
    )
    if not image_files:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise BatchInputError(
            f"フォルダー内に対応画像がありません: {input_folder} (対応拡張子: {supported})"
        )
    return image_files


def _count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return sum(1 for _ in csv.DictReader(file))


def _image_dimensions(events: list[dict[str, Any]]) -> tuple[int | None, int | None, str | None]:
    for event in reversed(events):
        if event.get("event") != "input_image_metadata":
            continue
        details = event.get("details", {})
        array_info = details.get("array", {}) if isinstance(details, dict) else {}
        width, height, dtype = (
            array_info.get("width_px"),
            array_info.get("height_px"),
            array_info.get("dtype"),
        )
        return (
            int(width) if width is not None else None,
            int(height) if height is not None else None,
            str(dtype) if dtype is not None else None,
        )
    return None, None, None


def _safe_output_stem(stem: str) -> str:
    value = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
    return value or "image"


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _analyze_single_image(
    index: int, image_path: Path, config: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    image_config = copy.deepcopy(config)
    image_config.setdefault("Paths", {})["input_image"] = str(image_path)
    try:
        count = int(process_image(config=image_config, run_logger=None, save_statistics_csv=False))
        return index, {
            "file_name": image_path.name,
            "sunspot_count": count,
            "status": "success",
            "error": "",
        }
    except Exception as error:
        return index, {
            "file_name": image_path.name,
            "sunspot_count": "",
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }


def _run_batch_lightweight(
    image_files: list[Path], config: dict[str, Any], run_logger: RunLogger
) -> dict[str, Any]:
    if not image_files:
        raise BatchInputError("一括解析する画像ファイルがありません。")
    image_files = [p.resolve() for p in image_files]
    summary_path = run_logger.session_dir / SUMMARY_CSV_NAME
    total = len(image_files)
    workers = min(MAX_WORKERS, total)
    rows: list[dict[str, Any] | None] = [None] * total
    LOGGER.info("軽量一括解析開始: %d 枚 / %d プロセス", total, workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_analyze_single_image, i, path, config): path
            for i, path in enumerate(image_files)
        }
        for future in as_completed(futures):
            path = futures[future]
            try:
                index, row = future.result()
            except Exception as error:
                index = image_files.index(path)
                row = {
                    "file_name": path.name,
                    "sunspot_count": "",
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            rows[index] = row
            done = sum(item is not None for item in rows)
            if row["status"] == "success":
                LOGGER.info(
                    "解析完了 [%d/%d]: %s | 黒点数=%d",
                    done,
                    total,
                    row["file_name"],
                    row["sunspot_count"],
                )
            else:
                LOGGER.error(
                    "解析失敗 [%d/%d]: %s | %s", done, total, row["file_name"], row["error"]
                )
            if done % CSV_UPDATE_INTERVAL == 0 or done == total:
                _write_summary(
                    summary_path,
                    [item for item in rows if item is not None],
                )
    final_rows = [item for item in rows if item is not None]
    success = sum(item["status"] == "success" for item in final_rows)
    failed = len(final_rows) - success
    status = "failed" if success == 0 else "partial_success" if failed else "success"
    return {
        "overall_status": status,
        "total_image_count": total,
        "successful_image_count": success,
        "failed_image_count": failed,
        "summary_csv": str(summary_path),
        "images": final_rows,
    }


def _run_batch_full(
    image_files: list[Path], config: dict[str, Any], run_logger: RunLogger
) -> dict[str, Any]:
    if not image_files:
        raise BatchInputError("一括解析する画像ファイルがありません。")

    image_output_root = run_logger.session_dir / "images"
    image_output_root.mkdir(parents=True, exist_ok=True)
    summary_path = run_logger.session_dir / SUMMARY_CSV_NAME
    rows: list[dict[str, Any]] = []

    run_logger.record_event(
        "batch_analysis_started",
        {
            "input_folder": str(image_files[0].parent.resolve()),
            "image_count": len(image_files),
            "supported_extensions": sorted(SUPPORTED_IMAGE_SUFFIXES),
            "recursive": False,
            "summary_csv": str(summary_path),
        },
    )

    for index, image_path in enumerate(image_files, start=1):
        image_path = image_path.resolve()
        output_dir = image_output_root / f"{index:04d}_{_safe_output_stem(image_path.stem)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        image_config = copy.deepcopy(config)
        image_config.setdefault("Paths", {})["input_image"] = str(image_path)
        event_start = len(run_logger.data.get("events", []))
        LOGGER.info("一括解析 [%d/%d]: %s", index, len(image_files), image_path.name)
        try:
            count = int(
                process_image(config=image_config, run_logger=run_logger, output_dir=output_dir)
            )
            stats = output_dir / "sunspot_statistics.csv"
            exclusions = output_dir / "sunspot_exclusion_list.csv"
            if not stats.is_file() or not exclusions.is_file():
                missing = stats if not stats.is_file() else exclusions
                raise FileNotFoundError(f"解析CSVが出力されていません: {missing}")
            excluded_count = _count_csv_rows(exclusions)
            width, height, dtype = _image_dimensions(
                run_logger.data.get("events", [])[event_start:]
            )
            row = {
                "file_name": image_path.name,
                "file_path": str(image_path),
                "file_type": image_path.suffix.lower().lstrip(".").upper(),
                "status": "success",
                "image_width_px": width,
                "image_height_px": height,
                "image_dtype": dtype,
                "sunspot_count": count,
                "excluded_sunspot_count": excluded_count,
                "statistics_csv": str(stats),
                "exclusion_list_csv": str(exclusions),
                "output_directory": str(output_dir),
                "error": "",
            }
            run_logger.record_event("batch_image_completed", row)
            LOGGER.info(
                "一括解析完了: %s | 検出=%d | 除外=%d", image_path.name, count, excluded_count
            )
        except Exception as error:
            row = {
                "file_name": image_path.name,
                "file_path": str(image_path),
                "file_type": image_path.suffix.lower().lstrip(".").upper(),
                "status": "failed",
                "image_width_px": "",
                "image_height_px": "",
                "image_dtype": "",
                "sunspot_count": "",
                "excluded_sunspot_count": "",
                "statistics_csv": "",
                "exclusion_list_csv": "",
                "output_directory": str(output_dir),
                "error": f"{type(error).__name__}: {error}",
            }
            run_logger.record_event(
                "batch_image_failed",
                {
                    "file_name": image_path.name,
                    "file_path": str(image_path),
                    "output_directory": str(output_dir),
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            LOGGER.exception("一括解析失敗: %s", image_path.name)
        rows.append(row)
        _write_summary(summary_path, rows)

    success = sum(row["status"] == "success" for row in rows)
    failed = len(rows) - success
    status = "failed" if success == 0 else "partial_success" if failed else "success"
    summary = {
        "overall_status": status,
        "input_folder": str(image_files[0].parent.resolve()),
        "total_image_count": len(rows),
        "successful_image_count": success,
        "failed_image_count": failed,
        "summary_csv": str(summary_path),
        "images_directory": str(image_output_root),
        "images": rows,
    }
    run_logger.record_event(
        "batch_analysis_completed",
        {key: value for key, value in summary.items() if key != "images"},
    )
    return summary


def run_batch_analysis(
    image_files: list[Path], config: dict[str, Any], run_logger: RunLogger
) -> dict[str, Any]:
    """Select sequential full or parallel lightweight batch processing."""
    mode = config.get("Processing", {}).get("mode", "full")
    if mode == "lightweight":
        return _run_batch_lightweight(image_files, config, run_logger)
    if mode == "full":
        return _run_batch_full(image_files, config, run_logger)
    raise ValueError(f"Processing.mode は 'lightweight' または 'full' を指定してください: {mode}")
