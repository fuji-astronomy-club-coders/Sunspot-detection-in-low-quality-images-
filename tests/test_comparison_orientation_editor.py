"""Tests for the comparison-mode manual orientation editor integration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from src.package import comparison
from src.package.solar_coordinates import Orientation, SolarGeometry, SolarTransform


class OrientationEditorIntegrationTests(unittest.TestCase):
    """Verify dialog results update transforms and persist overrides."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source_root = self.root / "data"
        self.date_folder = self.source_root / "2026-11-02"
        self.date_folder.mkdir(parents=True)
        sources = [
            {
                "source_id": f"source_0{index}",
                "display_name": f"観測所{index}",
                "orientation_policy": "fixed",
                "north_vector": {"x": 0.0, "y": 1.0},
                "flip_x": False,
            }
            for index in range(1, 4)
        ]
        sources.append(
            {
                "source_id": "source_04",
                "display_name": "観測所4",
                "orientation_policy": "per_sample",
            }
        )
        (self.source_root / "sources.yaml").write_text(
            yaml.safe_dump({"sources": sources}, allow_unicode=True),
            encoding="utf-8",
        )
        for image_name, source_id in (
            ("source_01.tif", "source_01"),
            ("source_03.tif", "source_03"),
        ):
            (self.date_folder / image_name).write_bytes(b"placeholder")
        (self.date_folder / "comparison.yaml").write_text(
            yaml.safe_dump(
                {
                    "samples": [
                        {
                            "source_id": "source_01",
                            "image": "source_01.tif",
                            "pixel_scale_arcsec_per_pixel": 0.6,
                        },
                        {
                            "source_id": "source_03",
                            "image": "source_03.tif",
                            "pixel_scale_arcsec_per_pixel": 0.5,
                        },
                    ]
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        with patch.object(
            comparison.utils,
            "loadImage",
            return_value=np.zeros((32, 32), dtype=np.uint8),
        ):
            self.plan = comparison.prepare_comparison(self.date_folder)
        self.editor_settings = {
            "enabled": True,
            "reference_source_id": "source_03",
            "preview_size": 320,
        }
        self.image = np.zeros((32, 32), dtype=np.uint8)
        self.geometry = SolarGeometry((16.0, 16.0), 12.0)
        self.preview_cache = {
            "source_01": (
                self.image,
                ((16.0, 16.0), 12.0),
                self.geometry,
                SolarTransform(self.geometry, Orientation((0.0, 1.0))),
            ),
            "source_03": (
                self.image,
                ((16.0, 16.0), 12.0),
                self.geometry,
                SolarTransform(self.geometry, Orientation((0.0, 1.0))),
            ),
        }
        self.preview_slots = {
            source_id: (source_id, self.image, cached[3])
            for source_id, cached in self.preview_cache.items()
        }

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_confirmed_orientation_is_saved_and_applied_to_transform(self) -> None:
        adjusted = {
            "source_01": Orientation((-1.0, 0.0), flip_x=True, offset=(0.1, -0.2))
        }
        run_logger = MagicMock()

        with patch.object(comparison, "edit_orientations", return_value=adjusted):
            result, saved = comparison._run_orientation_editor(
                self.plan,
                self.preview_cache,
                self.preview_slots,
                {},
                self.editor_settings,
                run_logger,
            )

        self.assertIsNotNone(result)
        self.assertEqual(saved, adjusted)
        updated_transform = self.preview_cache["source_01"][3]
        self.assertAlmostEqual(updated_transform.orientation.north_angle_deg, 180.0)
        self.assertTrue(updated_transform.orientation.flip_x)
        self.assertAlmostEqual(updated_transform.orientation.offset_x, 0.1)
        self.assertAlmostEqual(updated_transform.orientation.offset_y, -0.2)
        self.assertEqual(
            self.preview_slots["source_01"][2].orientation.north_angle_deg,
            180.0,
        )

        override_path = self.date_folder / comparison.ORIENTATION_OVERRIDES_FILENAME
        self.assertTrue(override_path.is_file())
        document = yaml.safe_load(override_path.read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            document["overrides"]["source_01"]["north_angle_deg"],
            180.0,
        )
        self.assertTrue(document["overrides"]["source_01"]["flip_x"])
        self.assertAlmostEqual(
            document["overrides"]["source_01"]["offset_normalized"]["x"],
            0.1,
        )
        self.assertAlmostEqual(
            document["overrides"]["source_01"]["offset_normalized"]["y"],
            -0.2,
        )
        run_logger.record_event.assert_called()

    def test_cancel_keeps_yaml_orientation_and_writes_nothing(self) -> None:
        run_logger = MagicMock()

        with patch.object(comparison, "edit_orientations", return_value=None):
            result, saved = comparison._run_orientation_editor(
                self.plan,
                self.preview_cache,
                self.preview_slots,
                {},
                self.editor_settings,
                run_logger,
            )

        self.assertIsNone(result)
        self.assertEqual(saved, {})
        self.assertFalse(
            (self.date_folder / comparison.ORIENTATION_OVERRIDES_FILENAME).exists()
        )
        self.assertAlmostEqual(
            self.preview_cache["source_01"][3].orientation.north_angle_deg,
            90.0,
        )

    def test_reset_to_base_removes_stale_override(self) -> None:
        base = Orientation((0.0, 1.0))
        override_path = self.date_folder / comparison.ORIENTATION_OVERRIDES_FILENAME
        comparison._write_orientation_overrides(
            override_path,
            self.plan.comparison_date,
            {"source_01": base},
        )

        with patch.object(
            comparison,
            "edit_orientations",
            return_value={"source_01": base},
        ):
            result, saved = comparison._run_orientation_editor(
                self.plan,
                self.preview_cache,
                self.preview_slots,
                {"source_01": base},
                self.editor_settings,
                MagicMock(),
            )

        self.assertIsNotNone(result)
        self.assertEqual(saved, {})
        self.assertFalse(override_path.exists())


if __name__ == "__main__":
    unittest.main()
