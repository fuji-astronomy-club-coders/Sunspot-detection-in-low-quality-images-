"""Solar-disk normalized coordinate transforms for multi-observatory comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SolarGeometry:
    """MIN2 geometry for one solar image."""

    center: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        center_x, center_y = self.center
        if not np.isfinite(center_x) or not np.isfinite(center_y):
            raise ValueError("太陽中心は有限値である必要があります。")
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("太陽半径は正の有限値である必要があります。")


@dataclass(frozen=True, slots=True)
class Orientation:
    """Solar north and manual translation in Cartesian image-plane coordinates.

    ``north_vector`` and ``flip_x`` describe the rotation/mirror used to build
    the common coordinate basis. ``offset`` is an additional translation in
    normalized solar-radius units (+X right, +Y north). It is used as a manual
    approximation for displacements such as solar rotation between observation
    times; the origin of the common coordinates moves by this amount.
    """

    north_vector: tuple[float, float]
    flip_x: bool = False
    offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        north_x, north_y = self.north_vector
        if not np.isfinite(north_x) or not np.isfinite(north_y):
            raise ValueError("north_vector は有限値である必要があります。")
        if np.hypot(north_x, north_y) == 0:
            raise ValueError("north_vector にゼロベクトルは指定できません。")
        offset_x, offset_y = self.offset
        if not np.isfinite(offset_x) or not np.isfinite(offset_y):
            raise ValueError("offset は有限値である必要があります。")

    @property
    def north_angle_deg(self) -> float:
        """Return the Cartesian polar angle from +X, normalized to [0, 360)."""
        angle = float(np.degrees(np.arctan2(self.north_vector[1], self.north_vector[0])) % 360.0)
        return 0.0 if np.isclose(angle, 360.0) or np.isclose(angle, 0.0) else angle

    @property
    def offset_x(self) -> float:
        """Return the horizontal translation in solar-radius units."""
        return float(self.offset[0])

    @property
    def offset_y(self) -> float:
        """Return the vertical (north-positive) translation in solar-radius units."""
        return float(self.offset[1])


@dataclass(frozen=True, slots=True)
class SolarTransform:
    """Bidirectional transform between image pixels and normalized solar coordinates."""

    geometry: SolarGeometry
    orientation: Orientation

    @property
    def _basis(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # north_vector is expressed in a Cartesian image-plane basis:
        # +X points right and +Y points up. Pixel coordinates have +Y down,
        # so convert the vector before constructing the image-space basis.
        north_cartesian = np.asarray(self.orientation.north_vector, dtype=np.float64)
        north_cartesian /= np.linalg.norm(north_cartesian)
        north = np.array(
            [north_cartesian[0], -north_cartesian[1]],
            dtype=np.float64,
        )
        positive_x = np.array([-north[1], north[0]], dtype=np.float64)
        if self.orientation.flip_x:
            positive_x *= -1.0
        return positive_x, north

    def pixel_to_normalized(self, x: float, y: float) -> tuple[float, float]:
        """Convert one zero-based pixel coordinate to solar-radius units."""
        positive_x, north = self._basis
        displacement = np.asarray(
            [x - self.geometry.center[0], y - self.geometry.center[1]],
            dtype=np.float64,
        ) / self.geometry.radius
        return (
            float(np.dot(displacement, positive_x)) + self.orientation.offset_x,
            float(np.dot(displacement, north)) + self.orientation.offset_y,
        )

    def normalized_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Convert one normalized solar coordinate to image pixels."""
        positive_x, north = self._basis
        translated = np.asarray(
            [x - self.orientation.offset_x, y - self.orientation.offset_y],
            dtype=np.float64,
        )
        displacement = (
            translated[0] * positive_x
            + translated[1] * north
        ) * self.geometry.radius
        return (
            float(self.geometry.center[0] + displacement[0]),
            float(self.geometry.center[1] + displacement[1]),
        )

    def pixel_points_to_normalized(
        self,
        points: list[tuple[float, float]] | NDArray[np.floating[Any]],
    ) -> list[list[float]]:
        """Convert a sequence of image-space points to normalized coordinates."""
        return [list(self.pixel_to_normalized(float(x), float(y))) for x, y in points]

    def normalized_points_to_pixel(
        self,
        points: list[list[float]] | list[tuple[float, float]],
    ) -> NDArray[np.float64]:
        """Convert normalized polygon vertices to image-space coordinates."""
        return np.asarray(
            [self.normalized_to_pixel(float(x), float(y)) for x, y in points],
            dtype=np.float64,
        )

    def rectangle_to_normalized_polygon(
        self,
        rectangle: tuple[float, float, float, float],
    ) -> list[list[float]]:
        """Convert an image-space rectangle to a common-coordinate quadrilateral."""
        x, y, width, height = rectangle
        # Pixel coordinates identify pixel centers. Use half-pixel outer edges
        # so a selected width-by-height ROI maps to exactly those pixel cells.
        left, top = x - 0.5, y - 0.5
        right, bottom = x + width - 0.5, y + height - 0.5
        corners = [
            (left, top),
            (right, top),
            (right, bottom),
            (left, bottom),
        ]
        return self.pixel_points_to_normalized(corners)

    def common_view_matrix(
        self,
        output_size: int,
        radius_fraction: float = 0.43,
    ) -> NDArray[np.float64]:
        """Return a 2x3 affine matrix that warps image pixels into the common view.

        The common view is a square image with the solar center at the middle,
        +X right and +Y up, and the solar disk drawn with radius
        ``output_size * radius_fraction``. ``orientation.offset`` shifts the
        image inside that view. It is used for previews and the comparison
        summary tiles so both share identical geometry.
        """
        if output_size <= 0:
            raise ValueError("output_size は正の整数にしてください。")
        if not np.isfinite(radius_fraction) or radius_fraction <= 0:
            raise ValueError("radius_fraction は正の有限値にしてください。")
        positive_x, north = self._basis
        center_x, center_y = self.geometry.center
        offset_x, offset_y = self.orientation.offset
        target_center = (output_size - 1) / 2.0
        target_radius = output_size * radius_fraction
        scale = target_radius / self.geometry.radius
        return np.asarray(
            [
                [
                    scale * positive_x[0],
                    scale * positive_x[1],
                    target_center
                    - scale * (positive_x[0] * center_x + positive_x[1] * center_y)
                    + target_radius * offset_x,
                ],
                [
                    -scale * north[0],
                    -scale * north[1],
                    target_center
                    + scale * (north[0] * center_x + north[1] * center_y)
                    - target_radius * offset_y,
                ],
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the effective transform inputs for reproducibility logs."""
        positive_x, north = self._basis
        center_x, center_y = self.geometry.center
        radius = self.geometry.radius
        matrix = [
            [float(positive_x[0] / radius), float(positive_x[1] / radius)],
            [float(north[0] / radius), float(north[1] / radius)],
        ]
        offset = [
            float(-(positive_x[0] * center_x + positive_x[1] * center_y) / radius)
            + self.orientation.offset_x,
            float(-(north[0] * center_x + north[1] * center_y) / radius)
            + self.orientation.offset_y,
        ]
        return {
            "coordinate_system": "solar_disk_normalized",
            "direction_coordinate_system": "cartesian_xy",
            "north_angle_deg": self.orientation.north_angle_deg,
            "positive_x": "right",
            "positive_y": "up",
            "matrix": matrix,
            "offset": offset,
            "center_x_px": float(center_x),
            "center_y_px": float(center_y),
            "solar_radius_px": float(radius),
            "north_vector": {
                "x": float(self.orientation.north_vector[0]),
                "y": float(self.orientation.north_vector[1]),
            },
            "flip_x": bool(self.orientation.flip_x),
            "offset_normalized": {
                "x": self.orientation.offset_x,
                "y": self.orientation.offset_y,
                "unit": "solar_radius_fraction",
            },
        }


def normalized_to_heliographic(
    x: float,
    y: float,
    b0_deg: float = 0.0,
) -> tuple[float, float] | None:
    """Convert normalized solar-disk coordinates to heliographic latitude/longitude.

    Parameters
    ----------
    x, y:
        Normalized Cartesian coordinates where solar radius is 1.
        +X is solar west (right in the common view) and +Y is solar north.
    b0_deg:
        Solar B0 angle in degrees.

    Returns
    -------
    tuple[float, float] | None
        ``(latitude_deg, longitude_deg)`` in Stonyhurst coordinates, or
        ``None`` when the point is outside the visible solar disk.
    """
    radius_squared = x * x + y * y
    if not np.isfinite(radius_squared):
        return None
    if radius_squared > 1.0:
        if radius_squared <= 1.000001:
            # Keep points on/just outside the limb numerically stable.
            scale = 1.0 / math.sqrt(radius_squared)
            x *= scale
            y *= scale
            radius_squared = 1.0
        else:
            return None

    z = math.sqrt(max(0.0, 1.0 - radius_squared))
    b0 = math.radians(b0_deg)
    sin_latitude = y * math.cos(b0) + z * math.sin(b0)
    sin_latitude = max(-1.0, min(1.0, sin_latitude))
    latitude = math.degrees(math.asin(sin_latitude))
    longitude = math.degrees(math.atan2(x, z * math.cos(b0) - y * math.sin(b0)))
    return latitude, longitude
