from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional, Tuple


# ==============
# Basic Geometry
# ==============

@dataclass(frozen=True)
class Point:
    """Represents a point in 2D coordinate geometry."""
    x: float
    y: float

    def distance_to(self, other: "Point") -> float:
        """Distance between this point and another point."""
        return math.hypot(other.x - self.x, other.y - self.y)

    def __repr__(self) -> str:
        return f"Point({self.x}, {self.y})"


class Line:
    """
    Represents a line in 2D as: a*x + b*y + c = 0
    """

    def __init__(self, a: float, b: float, c: float) -> None:
        if a == 0 and b == 0:
            raise ValueError("At least one of a or b must be non-zero for a valid line.")
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)

    @classmethod
    def from_points(cls, p1: Point, p2: Point) -> "Line":
        """Construct a line passing through two distinct points."""
        if p1 == p2:
            raise ValueError("Two distinct points are required to define a line.")
        # a = y1 - y2, b = x2 - x1, c = x1*y2 - x2*y1
        a = p1.y - p2.y
        b = p2.x - p1.x
        c = p1.x * p2.y - p2.x * p1.y
        return cls(a, b, c)

    @classmethod
    def from_slope_intercept(cls, m: float, c: float) -> "Line":
        """Construct line: y = m*x + c."""
        # Rewrite as: m*x - y + c = 0  => a=m, b=-1, c=c
        return cls(m, -1, c)

    def slope(self) -> Optional[float]:
        """Return slope m, or None if line is vertical."""
        if self.b == 0:
            return None  # vertical line
        return -self.a / self.b

    def is_vertical(self) -> bool:
        return self.b == 0

    def is_horizontal(self) -> bool:
        return self.a == 0

    def x_intercept(self) -> Optional[float]:
        """x-intercept (y=0). Returns None if line is parallel to x-axis and doesn't cut x-axis."""
        if self.a == 0:
            return None  # no x-intercept OR all x if line is y=0
        return -self.c / self.a

    def y_intercept(self) -> Optional[float]:
        """y-intercept (x=0). Returns None if line is parallel to y-axis and doesn't cut y-axis."""
        if self.b == 0:
            return None
        return -self.c / self.b

    def contains(self, p: Point, eps: float = 1e-9) -> bool:
        """Check if a point lies on the line."""
        return abs(self.a * p.x + self.b * p.y + self.c) <= eps

    def distance_to_point(self, p: Point) -> float:
        """Perpendicular distance from a point to the line."""
        return abs(self.a * p.x + self.b * p.y + self.c) / math.hypot(self.a, self.b)

    def is_parallel_to(self, other: "Line", eps: float = 1e-9) -> bool:
        """Check if two lines are parallel."""
        return abs(self.a * other.b - other.a * self.b) <= eps

    def is_perpendicular_to(self, other: "Line", eps: float = 1e-9) -> bool:
        """Check if two lines are perpendicular."""
        # a1*a2 + b1*b2 = 0 for perpendicular lines
        return abs(self.a * other.a + self.b * other.b) <= eps

    def intersection(self, other: "Line") -> Optional[Point]:
        """Intersection point of two non-parallel lines. Returns None if parallel."""
        det = self.a * other.b - other.a * self.b
        if abs(det) < 1e-12:
            return None  # parallel or coincident
        x = (self.b * other.c - other.b * self.c) / det * -1
        y = (self.c * other.a - other.c * self.a) / det * -1
        return Point(x, y)

    def angle_with(self, other: "Line") -> float:
        """
        Angle between two lines in degrees (0 to 90).
        Uses tan(theta) = |(m1 - m2) / (1 + m1*m2)|
        Handles vertical lines.
        """
        m1 = self.slope()
        m2 = other.slope()

        if m1 is None and m2 is None:
            return 0.0
        if m1 is None or m2 is None:
            return 90.0

        tan_theta = abs((m1 - m2) / (1 + m1 * m2))
        return math.degrees(math.atan(tan_theta))

    def distance_to_parallel_line(self, other: "Line") -> float:
        """
        Distance between two parallel lines.
        Assumes they are parallel.
        """
        if not self.is_parallel_to(other):
            raise ValueError("Lines are not parallel.")
        # For parallel lines a x + b y + c1 = 0, a x + b y + c2 = 0
        # Distance = |c1 - c2| / sqrt(a^2 + b^2)
        return abs(self.c - other.c) / math.hypot(self.a, self.b)

    def __repr__(self) -> str:
        return f"Line({self.a}x + {self.b}y + {self.c} = 0)"


# =========
# Parabola
# =========

class Parabola:
    """
    Represents a standard parabola aligned with axes:

    Vertical:   (x - h)^2 = 4*a*(y - k)
    Horizontal: (y - k)^2 = 4*a*(x - h)

    a > 0 => opens upwards (vertical) or right (horizontal)
    a < 0 => opens downwards (vertical) or left (horizontal)
    """

    def __init__(self, vertex: Point, a: float, orientation: str = "vertical") -> None:
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("orientation must be 'vertical' or 'horizontal'")
        if a == 0:
            raise ValueError("Parameter 'a' cannot be zero for a parabola.")
        self.vertex = vertex
        self.a = float(a)
        self.orientation = orientation

    def focus(self) -> Point:
        """Return focus of the parabola."""
        h, k = self.vertex.x, self.vertex.y
        if self.orientation == "vertical":
            # (x - h)^2 = 4a(y - k), focus = (h, k + a)
            return Point(h, k + self.a)
        else:
            # (y - k)^2 = 4a(x - h), focus = (h + a, k)
            return Point(h + self.a, k)

    def directrix(self) -> Line:
        """Return directrix as a Line object."""
        h, k = self.vertex.x, self.vertex.y
        if self.orientation == "vertical":
            # y = k - a  ->  0*x + 1*y + (a - k) = 0
            return Line(0.0, 1.0, self.a - k)
        else:
            # x = h - a  ->  1*x + 0*y + (a - h) = 0
            return Line(1.0, 0.0, self.a - h)

    def latus_rectum_length(self) -> float:
        """Length of the latus rectum = |4a|."""
        return abs(4 * self.a)

    def contains(self, p: Point, eps: float = 1e-9) -> bool:
        """Check if point lies on the parabola."""
        h, k = self.vertex.x, self.vertex.y
        x, y = p.x, p.y
        if self.orientation == "vertical":
            lhs = (x - h) ** 2
            rhs = 4 * self.a * (y - k)
        else:
            lhs = (y - k) ** 2
            rhs = 4 * self.a * (x - h)
        return abs(lhs - rhs) <= eps

    def __repr__(self) -> str:
        ori = "vertical" if self.orientation == "vertical" else "horizontal"
        return f"Parabola(vertex={self.vertex}, a={self.a}, orientation='{ori}')"


# =======
# Ellipse
# =======

class Ellipse:
    """
    Represents an axis-aligned ellipse:

        (x - h)^2 / a^2 + (y - k)^2 / b^2 = 1

    where a >= b > 0.
    Major axis: along x if a > b, along y if b > a.
    """

    def __init__(self, center: Point, a: float, b: float) -> None:
        if a <= 0 or b <= 0:
            raise ValueError("a and b must be positive for an ellipse.")
        # Ensure a >= b
        if b > a:
            a, b = b, a
        self.center = center
        self.a = float(a)  # semi-major axis
        self.b = float(b)  # semi-minor axis

    def is_circle(self, eps: float = 1e-9) -> bool:
        """Check if ellipse is actually a circle."""
        return abs(self.a - self.b) <= eps

    def major_axis_length(self) -> float:
        return 2 * self.a

    def minor_axis_length(self) -> float:
        return 2 * self.b

    def c(self) -> float:
        """Distance from center to each focus: c = sqrt(a^2 - b^2)."""
        return math.sqrt(self.a ** 2 - self.b ** 2)

    def eccentricity(self) -> float:
        """Eccentricity e = c / a."""
        return self.c() / self.a

    def foci(self) -> Tuple[Point, Point]:
        """Return the two foci of the ellipse."""
        h, k = self.center.x, self.center.y
        c = self.c()
        # Major axis along x-axis
        f1 = Point(h + c, k)
        f2 = Point(h - c, k)
        return f1, f2

    def contains(self, p: Point, eps: float = 1e-9) -> bool:
        """Check if point lies on the ellipse."""
        h, k = self.center.x, self.center.y
        x, y = p.x, p.y
        val = ((x - h) ** 2) / (self.a ** 2) + ((y - k) ** 2) / (self.b ** 2)
        return abs(val - 1.0) <= eps

    def __repr__(self) -> str:
        return f"Ellipse(center={self.center}, a={self.a}, b={self.b})"


# ======================
# Helper / Utility Class
# ======================

class CoordinateGeometry:
    """
    A convenience class that groups common coordinate geometry operations
    as static methods. Uses Point, Line, Parabola, Ellipse classes internally.
    """

    @staticmethod
    def distance_between_points(p1: Point, p2: Point) -> float:
        return p1.distance_to(p2)

    @staticmethod
    def section_formula(
        p1: Point, p2: Point, m: float, n: float
    ) -> Point:
        """
        Internal division of line segment joining p1(x1,y1) and p2(x2,y2)
        in ratio m:n (m, n > 0).

        Formula:
            x = (m*x2 + n*x1) / (m + n)
            y = (m*y2 + n*y1) / (m + n)
        """
        if m + n == 0:
            raise ValueError("m + n cannot be zero in section formula.")
        x = (m * p2.x + n * p1.x) / (m + n)
        y = (m * p2.y + n * p1.y) / (m + n)
        return Point(x, y)

    @staticmethod
    def distance_point_to_line(p: Point, line: Line) -> float:
        return line.distance_to_point(p)

    @staticmethod
    def angle_between_lines(l1: Line, l2: Line) -> float:
        """Angle between two lines in degrees (0 to 90)."""
        return l1.angle_with(l2)

    @staticmethod
    def distance_between_parallel_lines(l1: Line, l2: Line) -> float:
        """Distance between two parallel lines."""
        return l1.distance_to_parallel_line(l2)

    @staticmethod
    def intersection_of_lines(l1: Line, l2: Line) -> Optional[Point]:
        return l1.intersection(l2)

    @staticmethod
    def are_lines_parallel(l1: Line, l2: Line) -> bool:
        return l1.is_parallel_to(l2)

    @staticmethod
    def are_lines_perpendicular(l1: Line, l2: Line) -> bool:
        return l1.is_perpendicular_to(l2)
