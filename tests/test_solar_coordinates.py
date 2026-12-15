"""Tests for common solar-disk coordinate transforms."""

import unittest

import numpy as np

from src.package.solar_coordinates import (
    Orientation,
    SolarGeometry,
    SolarTransform,
    normalized_to_heliographic,
)


class SolarTransformTests(unittest.TestCase):
    """Verify cardinal directions, mirroring, and forward/inverse transforms."""

    def setUp(self) -> None:
        self.geometry = SolarGeometry(center=(100.0, 100.0), radius=50.0)

    def test_north_up_maps_image_right_to_positive_x(self) -> None:
        transform = SolarTransform(self.geometry, Orientation((0.0, 1.0)))
        self.assertEqual(transform.pixel_to_normalized(150.0, 100.0), (1.0, 0.0))
        self.assertEqual(transform.pixel_to_normalized(100.0, 50.0), (0.0, 1.0))

    def test_flip_x_reverses_only_horizontal_coordinate(self) -> None:
        transform = SolarTransform(
            self.geometry,
            Orientation((0.0, 1.0), flip_x=True),
        )
        self.assertEqual(transform.pixel_to_normalized(150.0, 100.0), (-1.0, 0.0))
        self.assertEqual(transform.pixel_to_normalized(100.0, 50.0), (0.0, 1.0))

    def test_north_right_rotates_the_common_basis(self) -> None:
        transform = SolarTransform(self.geometry, Orientation((1.0, 0.0)))
        self.assertEqual(transform.pixel_to_normalized(100.0, 150.0), (1.0, 0.0))
        self.assertEqual(transform.pixel_to_normalized(150.0, 100.0), (0.0, 1.0))

    def test_forward_and_inverse_transforms_are_consistent(self) -> None:
        transform = SolarTransform(
            SolarGeometry((213.5, 188.0), 97.0),
            Orientation((0.6, -0.8), flip_x=True),
        )
        point = (245.25, 144.75)
        normalized = transform.pixel_to_normalized(*point)
        restored = transform.normalized_to_pixel(*normalized)
        np.testing.assert_allclose(restored, point, atol=1e-10)

    def test_cartesian_north_angles_follow_counter_clockwise_convention(self) -> None:
        expected = (
            (0.0, (1.0, 0.0)),
            (90.0, (0.0, 1.0)),
            (180.0, (-1.0, 0.0)),
            (270.0, (0.0, -1.0)),
            (360.0, (1.0, 0.0)),
        )
        for angle, vector in expected:
            with self.subTest(angle=angle):
                radians = np.deg2rad(angle % 360.0)
                orientation = Orientation(
                    (
                        float(np.cos(radians)) if not np.isclose(np.cos(radians), 0.0) else 0.0,
                        float(np.sin(radians)) if not np.isclose(np.sin(radians), 0.0) else 0.0,
                    )
                )
                np.testing.assert_allclose(orientation.north_vector, vector, atol=1e-12)
                expected_angle = 0.0 if angle == 360.0 else angle
                self.assertAlmostEqual(orientation.north_angle_deg, expected_angle)

    def test_zero_north_vector_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Orientation((0.0, 0.0))

    def test_offset_translates_common_coordinates(self) -> None:
        transform = SolarTransform(
            self.geometry,
            Orientation((0.0, 1.0), offset=(0.25, -0.1)),
        )
        self.assertEqual(transform.pixel_to_normalized(150.0, 100.0), (1.25, -0.1))
        self.assertEqual(transform.pixel_to_normalized(100.0, 50.0), (0.25, 0.9))
        restored = transform.normalized_to_pixel(1.25, -0.1)
        np.testing.assert_allclose(restored, (150.0, 100.0), atol=1e-12)

    def test_common_view_matrix_applies_offset_translation(self) -> None:
        offset = (0.25, -0.1)
        transform = SolarTransform(self.geometry, Orientation((0.0, 1.0), offset=offset))
        matrix = transform.common_view_matrix(output_size=101, radius_fraction=0.4)
        affine = np.vstack([matrix, [0.0, 0.0, 1.0]])

        mapped = affine @ np.array([100.0, 100.0, 1.0])
        target_radius = 101 * 0.4
        self.assertAlmostEqual(mapped[0], 50.0 + target_radius * offset[0])
        self.assertAlmostEqual(mapped[1], 50.0 - target_radius * offset[1])

    def test_common_view_matrix_maps_center_and_disk_edge(self) -> None:
        transform = SolarTransform(self.geometry, Orientation((0.0, 1.0)))
        matrix = transform.common_view_matrix(output_size=101, radius_fraction=0.4)
        affine = np.vstack([matrix, [0.0, 0.0, 1.0]])

        def warp(x: float, y: float) -> tuple[float, float]:
            mapped = affine @ np.array([x, y, 1.0])
            return float(mapped[0]), float(mapped[1])

        center_x, center_y = warp(100.0, 100.0)
        self.assertAlmostEqual(center_x, 50.0)
        self.assertAlmostEqual(center_y, 50.0)

        # North up: image-right is +X, image-up is +Y (north).
        edge_x, edge_y = warp(150.0, 100.0)
        self.assertAlmostEqual(edge_x, 90.4)
        self.assertAlmostEqual(edge_y, 50.0)
        north_x, north_y = warp(100.0, 50.0)
        self.assertAlmostEqual(north_x, 50.0)
        self.assertAlmostEqual(north_y, 9.6)



class NormalizedToHeliographicTests(unittest.TestCase):
    def test_center_with_zero_b0(self) -> None:
        result = normalized_to_heliographic(0.0, 0.0, b0_deg=0.0)
        self.assertIsNotNone(result)
        lat, lon = result
        self.assertAlmostEqual(lat, 0.0, places=6)
        self.assertAlmostEqual(lon, 0.0, places=6)

    def test_west_and_north_are_positive(self) -> None:
        lat, lon = normalized_to_heliographic(0.5, 0.2, b0_deg=0.0)
        self.assertGreater(lon, 0.0)
        self.assertGreater(lat, 0.0)

    def test_outside_disk_returns_none(self) -> None:
        self.assertIsNone(normalized_to_heliographic(1.2, 0.0, b0_deg=0.0))

    def test_b0_shifts_latitude(self) -> None:
        lat0, _ = normalized_to_heliographic(0.0, 0.0, b0_deg=0.0)
        lat7, _ = normalized_to_heliographic(0.0, 0.0, b0_deg=7.16)
        self.assertAlmostEqual(lat0, 0.0, places=6)
        self.assertAlmostEqual(lat7, 7.16, places=2)


if __name__ == "__main__":
    unittest.main()
