"""Display and input coordinate mapping."""

from math import inf, isfinite, nextafter
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

Bounds = tuple[int, int, int, int]
Size = tuple[int, int]


class ModelGeometry(BaseModel):
    """The coordinate space shown to a model and its corresponding input space."""

    NORMALIZED_MAX: ClassVar[int] = 1000
    model_config = ConfigDict(frozen=True)
    input_size: Size | None = None
    model_size: Size | None = None
    normalized: bool = False

    def _sizes(self) -> tuple[Size, Size]:
        if self.input_size is None or min(self.input_size) <= 0:
            raise ValueError("Screen input dimensions are unavailable")
        model = (
            (self.NORMALIZED_MAX, self.NORMALIZED_MAX)
            if self.normalized
            else self.model_size or self.input_size
        )
        return self.input_size, model

    def to_device(self, x: float, y: float) -> tuple[int, int]:
        """Convert a model point to device coordinates, rejecting out-of-screen input."""
        (width, height), (cols, rows) = self._sizes()
        if not (0 <= x <= cols and 0 <= y <= rows) or (
            not self.normalized and (x >= cols or y >= rows)
        ):
            raise ValueError("Point is outside the model coordinate space")
        if self.normalized:
            # Undo float roundoff at pixel boundaries without rounding arbitrary points up.
            return min(width - 1, int(nextafter(x * width / cols, inf))), min(
                height - 1, int(nextafter(y * height / rows, inf))
            )
        return min(width - 1, round(x * width / cols)), min(
            height - 1, round(y * height / rows)
        )

    def from_device(self, x: float, y: float) -> tuple[float, float]:
        """Convert an in-screen native point without rounding."""
        (width, height), (cols, rows) = self._sizes()
        if not (isfinite(x) and isfinite(y) and 0 <= x < width and 0 <= y < height):
            raise ValueError("Point is outside the device coordinate space")
        return x * cols / width, y * rows / height

    def project_bounds(self, bounds: Bounds | None) -> Bounds | None:
        """Scale half-open bounds for display, including off-screen edges."""
        if bounds is None or self.input_size is None:
            return bounds
        (width, height), (cols, rows) = self._sizes()
        left, top, right, bottom = bounds
        quantize = int if self.normalized else round
        return (
            quantize(left * cols / width),
            quantize(top * rows / height),
            quantize(right * cols / width),
            quantize(bottom * rows / height),
        )
