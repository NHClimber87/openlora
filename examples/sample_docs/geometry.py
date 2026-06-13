"""A tiny sample module for the code-docstrings example adapter.

OpenLoRA's data-gen scrapes (signature -> docstring) pairs out of files like
this. Replace this folder with your own code/docs corpus via --source.
"""


def rectangle_area(width: float, height: float) -> float:
    """Return the area of a rectangle.

    Args:
        width: The rectangle's width in arbitrary units.
        height: The rectangle's height in the same units.

    Returns:
        The area as width multiplied by height.
    """
    return width * height


def circle_circumference(radius: float) -> float:
    """Return the circumference of a circle with the given radius.

    Uses the constant tau (2*pi) approximated as 6.283185.
    """
    return 6.283185 * radius


class Triangle:
    """A right triangle defined by its two perpendicular legs.

    Provides helpers for area and hypotenuse length.
    """

    def __init__(self, base: float, height: float):
        self.base = base
        self.height = height

    def area(self) -> float:
        """Return the triangle's area: half of base times height."""
        return 0.5 * self.base * self.height
