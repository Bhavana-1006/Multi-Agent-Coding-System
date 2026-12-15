"""Headless visual output helpers (turtle SVG shim and SVG extraction) for sandboxed scripts."""

import ast
import re
from typing import Optional, Tuple

_SVG_BLOCK_RE = re.compile(r"(<svg\b[^>]*>.*?</svg>)", re.IGNORECASE | re.DOTALL)
_FUNC_SIG_RE = re.compile(
    r"(?:\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(|\b(?:python\s+)?(?:function|method)\b|\bclass\s+[A-Za-z_])",
    re.IGNORECASE,
)
_VISUAL_RE = re.compile(
    r"\b(draw|visualize|visuali[sz]ation|animate|animated|animation|illustrate|"
    r"simulate|simulation|bounc(?:e|ing)|ball|physics|particle|particles|pendulum|orbit|"
    r"sketch|paint|render|rangoli|mandala|spiral|fractal|pixel(?:\s*-?\s*art)?|"
    r"pop\s*up|popup|square|circle|circular|triangle|triangular|rectangl(?:e|ular)|"
    r"polygon|ellipse|star|stars|crescent|moon|night\s*sky|solar\s*system|planet|planets|"
    r"flower|petal|petals|butterfly|wings|peacock|fish(?:\s*tank)?|heart|rainbow|"
    r"house|tree|clock|geometric|shape|shapes|pattern|chart|plot|graph|diagram|"
    r"visual|graphic|graphical|canvas|svg|turtle|matplotlib|histogram|scatter|"
    r"pie\s*chart|bar\s*chart|bars|line\s*chart|symmetrical|colorful|art|scene)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_GUI_MODULES = {
    "tkinter", "_tkinter", "pygame", "PyQt5", "PyQt6", "PySide2", "PySide6",
    "wx", "kivy", "pyglet", "arcade", "curses", "ursina",
}


def is_function_signature_requirement(requirement: str) -> bool:
    """Return True when a prompt explicitly specifies a Python function/method/class contract."""
    if not requirement or not requirement.strip():
        return False
    return bool(_FUNC_SIG_RE.search(requirement))


def is_visual_requirement(requirement: str) -> bool:
    """Return True when a prompt clearly requests a graphical/visual drawing, chart, or simulation."""
    if not requirement or is_function_signature_requirement(requirement):
        return False
    return bool(_VISUAL_RE.search(requirement))


def is_visual_or_standalone_requirement(requirement: str) -> bool:
    """Return True for any natural-language prompt that is not an explicit function/class contract."""
    if not requirement or not requirement.strip():
        return False
    return not is_function_signature_requirement(requirement)


def detect_unsupported_graphics_library(code: str) -> Optional[str]:
    """Return the first unsupported interactive/desktop GUI module imported in code, or None."""
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _UNSUPPORTED_GUI_MODULES:
                    return root_mod
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in _UNSUPPORTED_GUI_MODULES:
                return root_mod
    return None


def is_standalone_script(code: str) -> bool:
    """Return True if Python code is meant to execute directly as a standalone script."""
    if not code or not code.strip():
        return False
    if "if __name__" in code or "<svg" in code.lower():
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"turtle", "matplotlib"}:
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in {"turtle", "matplotlib"}:
                return True
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            return True
        elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            # Top-level expression call (e.g., print(...), draw_square(), main())
            return True
    return False


def extract_svg_from_text(text: str) -> Tuple[Optional[str], str]:
    """Extract the first/combined SVG block from stdout and return (svg, remaining_text)."""
    if not text:
        return None, ""
    matches = _SVG_BLOCK_RE.findall(text)
    if not matches:
        return None, text.strip()
    remaining = _SVG_BLOCK_RE.sub("", text).strip()
    svg = "\n".join(m.strip() for m in matches if m.strip())
    return svg or None, remaining


_TURTLE_SHIM_CODE = r'''
import atexit
import html as _html
import math
import os


class _TurtleScene:
    def __init__(self):
        self.elements = []
        self.bg_color = None
        self.color_mode = 1.0
        self.min_x = float("inf")
        self.min_y = float("inf")
        self.max_x = float("-inf")
        self.max_y = float("-inf")
        self._flushed = False

    def _track_point(self, x: float, y: float, pad: float = 2.0):
        sx = x
        sy = -y
        self.min_x = min(self.min_x, sx - pad)
        self.min_y = min(self.min_y, sy - pad)
        self.max_x = max(self.max_x, sx + pad)
        self.max_y = max(self.max_y, sy + pad)

    def add_line(self, x1: float, y1: float, x2: float, y2: float, color: str, width: float):
        self._track_point(x1, y1, width)
        self._track_point(x2, y2, width)
        self.elements.append(
            f'<line x1="{x1:.2f}" y1="{-y1:.2f}" x2="{x2:.2f}" y2="{-y2:.2f}" '
            f'stroke="{_html.escape(color)}" stroke-width="{width:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round" />'
        )

    def add_polygon(self, points, fill: str, stroke: str, width: float):
        if len(points) < 3:
            return
        for px, py in points:
            self._track_point(px, py, width)
        pts_str = " ".join(f"{px:.2f},{-py:.2f}" for px, py in points)
        self.elements.append(
            f'<polygon points="{pts_str}" fill="{_html.escape(fill)}" '
            f'stroke="{_html.escape(stroke)}" stroke-width="{width:.2f}" '
            f'stroke-linejoin="round" />'
        )

    def add_dot(self, x: float, y: float, diameter: float, color: str):
        r = max(0.5, diameter / 2.0)
        self._track_point(x, y, r + 2.0)
        self.elements.append(
            f'<circle cx="{x:.2f}" cy="{-y:.2f}" r="{r:.2f}" '
            f'fill="{_html.escape(color)}" />'
        )

    def add_text(self, x: float, y: float, text: str, color: str, font_size: int = 14, align: str = "left"):
        self._track_point(x, y, font_size)
        anchor = {"left": "start", "center": "middle", "right": "end"}.get(align, "start")
        self.elements.append(
            f'<text x="{x:.2f}" y="{-y:.2f}" fill="{_html.escape(color)}" '
            f'font-size="{font_size}" text-anchor="{anchor}" font-family="sans-serif">'
            f'{_html.escape(str(text))}</text>'
        )

    def to_svg(self) -> str:
        if not self.elements and not self.bg_color:
            return ""
        if self.min_x == float("inf"):
            vx, vy, vw, vh = -200.0, -150.0, 400.0, 300.0
        else:
            pad = 24.0
            vx = self.min_x - pad
            vy = self.min_y - pad
            vw = max(120.0, (self.max_x - self.min_x) + 2 * pad)
            vh = max(120.0, (self.max_y - self.min_y) + 2 * pad)

        bg_rect = ""
        if self.bg_color:
            bg_rect = (
                f'<rect x="{vx:.2f}" y="{vy:.2f}" width="{vw:.2f}" height="{vh:.2f}" '
                f'fill="{_html.escape(self.bg_color)}" />'
            )
        body = "\n  ".join([bg_rect] + self.elements if bg_rect else self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}" '
            f'width="100%" style="max-width:560px;height:auto;display:block;margin:0 auto;">\n'
            f'  {body}\n'
            f'</svg>'
        )

    def flush(self):
        svg = self.to_svg()
        if svg:
            with open("_turtle_output.svg", "w", encoding="utf-8") as f:
                f.write(svg)
        self._flushed = True


_SCENE = _TurtleScene()
atexit.register(_SCENE.flush)


def _format_color(c, mode: float = 1.0) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, (tuple, list)) and len(c) == 3:
        r, g, b = c
        if mode == 255 or any(isinstance(v, int) and v > 1 for v in (r, g, b)) or max(r, g, b) > 1.0:
            return f"rgb({int(r)},{int(g)},{int(b)})"
        return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"
    return "black"


class Screen:
    def bgcolor(self, *args):
        if not args:
            return _SCENE.bg_color or "white"
        c = args[0] if len(args) == 1 else args
        _SCENE.bg_color = _format_color(c, _SCENE.color_mode)

    def title(self, titlestring):
        pass

    def setup(self, width=0.5, height=0.75, startx=None, starty=None):
        pass

    def screensize(self, canvwidth=None, canvheight=None, bg=None):
        if bg is not None:
            self.bgcolor(bg)

    def colormode(self, cmode=None):
        if cmode is None:
            return _SCENE.color_mode
        _SCENE.color_mode = cmode

    def tracer(self, n=None, delay=None):
        pass

    def update(self):
        pass

    def clear(self):
        _SCENE.elements.clear()

    clearscreen = clear

    def reset(self):
        _SCENE.elements.clear()

    def exitonclick(self):
        _SCENE.flush()

    def bye(self):
        _SCENE.flush()

    def mainloop(self):
        _SCENE.flush()


class Turtle:
    def __init__(self, shape="classic", undobuffersize=1000, visible=True):
        self._x = 0.0
        self._y = 0.0
        self._heading = 0.0
        self._pen_down = True
        self._pen_color = "black"
        self._fill_color = "black"
        self._pen_size = 1.0
        self._filling = False
        self._fill_points = []
        self._recording_poly = False
        self._poly = []
        self._stamp_id = 0
        self._visible = visible
        self.screen = _DEFAULT_SCREEN

    def getscreen(self):
        return self.screen

    def speed(self, speed=None):
        pass

    def hideturtle(self):
        self._visible = False
    ht = hideturtle

    def showturtle(self):
        self._visible = True
    st = showturtle

    def shape(self, name=None):
        pass

    def shapesize(self, *args, **kwargs):
        pass
    turtlesize = shapesize

    def penup(self):
        self._pen_down = False
    pu = up = penup

    def pendown(self):
        self._pen_down = True
    pd = down = pendown

    def isdown(self):
        return self._pen_down

    def pensize(self, width=None):
        if width is None:
            return self._pen_size
        self._pen_size = float(width)
    width = pensize

    def pencolor(self, *args):
        if not args:
            return self._pen_color
        c = args[0] if len(args) == 1 else args
        self._pen_color = _format_color(c, _SCENE.color_mode)

    def fillcolor(self, *args):
        if not args:
            return self._fill_color
        c = args[0] if len(args) == 1 else args
        self._fill_color = _format_color(c, _SCENE.color_mode)

    def color(self, *args):
        if not args:
            return (self._pen_color, self._fill_color)
        if len(args) == 1:
            c = _format_color(args[0], _SCENE.color_mode)
            self._pen_color = c
            self._fill_color = c
        elif len(args) == 2:
            self._pen_color = _format_color(args[0], _SCENE.color_mode)
            self._fill_color = _format_color(args[1], _SCENE.color_mode)
        elif len(args) == 3:
            c = _format_color(args, _SCENE.color_mode)
            self._pen_color = c
            self._fill_color = c

    def begin_fill(self):
        self._filling = True
        self._fill_points = [(self._x, self._y)]

    def end_fill(self):
        if self._filling and len(self._fill_points) >= 3:
            _SCENE.add_polygon(self._fill_points, self._fill_color, self._pen_color, self._pen_size)
        self._filling = False
        self._fill_points = []

    def _move_to(self, nx: float, ny: float):
        if self._pen_down:
            _SCENE.add_line(self._x, self._y, nx, ny, self._pen_color, self._pen_size)
        self._x = nx
        self._y = ny
        if self._filling:
            self._fill_points.append((self._x, self._y))
        if self._recording_poly:
            self._poly.append((self._x, self._y))

    def forward(self, distance):
        rad = math.radians(self._heading)
        self._move_to(self._x + distance * math.cos(rad), self._y + distance * math.sin(rad))
    fd = forward

    def backward(self, distance):
        self.forward(-distance)
    bk = back = backward

    def right(self, angle):
        self._heading = (self._heading - angle) % 360.0
    rt = right

    def left(self, angle):
        self._heading = (self._heading + angle) % 360.0
    lt = left

    def setheading(self, to_angle):
        self._heading = float(to_angle) % 360.0
    seth = setheading

    def heading(self):
        return self._heading

    def goto(self, x, y=None):
        if y is None and isinstance(x, (tuple, list)):
            nx, ny = float(x[0]), float(x[1])
        else:
            nx, ny = float(x), float(y)
        self._move_to(nx, ny)
    setpos = setposition = goto

    def setx(self, x):
        self._move_to(float(x), self._y)

    def sety(self, y):
        self._move_to(self._x, float(y))

    def home(self):
        self._move_to(0.0, 0.0)
        self._heading = 0.0

    def xcor(self):
        return self._x

    def ycor(self):
        return self._y

    def position(self):
        return (self._x, self._y)
    pos = position

    def distance(self, x, y=None):
        if y is None and isinstance(x, (tuple, list)):
            tx, ty = float(x[0]), float(x[1])
        else:
            tx, ty = float(x), float(y)
        return math.hypot(tx - self._x, ty - self._y)

    def towards(self, x, y=None):
        if y is None and isinstance(x, (tuple, list)):
            tx, ty = float(x[0]), float(x[1])
        else:
            tx, ty = float(x), float(y)
        return math.degrees(math.atan2(ty - self._y, tx - self._x)) % 360.0

    def begin_poly(self):
        self._recording_poly = True
        self._poly = [(self._x, self._y)]

    def end_poly(self):
        self._recording_poly = False

    def get_poly(self):
        return tuple(self._poly)

    def stamp(self):
        self._stamp_id += 1
        rad = math.radians(self._heading)
        size = 10.0
        tip = (self._x + size * math.cos(rad), self._y + size * math.sin(rad))
        left = (self._x + size * 0.6 * math.cos(rad + 2.4), self._y + size * 0.6 * math.sin(rad + 2.4))
        right = (self._x + size * 0.6 * math.cos(rad - 2.4), self._y + size * 0.6 * math.sin(rad - 2.4))
        _SCENE.add_polygon([tip, left, right], self._fill_color, self._pen_color, max(1.0, self._pen_size * 0.8))
        return self._stamp_id

    def dot(self, size=None, *color):
        d = float(size) if size is not None else max(self._pen_size + 4.0, 2.0 * self._pen_size)
        if color:
            c = _format_color(color[0] if len(color) == 1 else color, _SCENE.color_mode)
        else:
            c = self._pen_color
        _SCENE.add_dot(self._x, self._y, d, c)

    def circle(self, radius, extent=None, steps=None):
        ext = 360.0 if extent is None else float(extent)
        n = int(steps) if steps is not None else max(16, int(abs(ext) / 6.0))
        step_angle = ext / n
        # Arc length formula: step_len = 2 * r * sin(step_angle / 2)
        step_len = 2.0 * radius * math.sin(math.radians(abs(step_angle) / 2.0))
        if radius < 0:
            step_angle = -step_angle
            step_len = abs(step_len)
        for _ in range(n):
            self.left(step_angle / 2.0)
            self.forward(step_len)
            self.left(step_angle / 2.0)

    def write(self, arg, move=False, align="left", font=("Arial", 8, "normal")):
        font_size = font[1] if isinstance(font, (tuple, list)) and len(font) > 1 else 14
        _SCENE.add_text(self._x, self._y, str(arg), self._pen_color, int(font_size), align)

    def clear(self):
        _SCENE.elements.clear()

    def reset(self):
        self.__init__()

    def clone(self):
        t = Turtle()
        t._x, t._y, t._heading = self._x, self._y, self._heading
        t._pen_down, t._pen_color, t._fill_color, t._pen_size = (
            self._pen_down, self._pen_color, self._fill_color, self._pen_size
        )
        return t


Pen = RawTurtle = Turtle

_DEFAULT_SCREEN = Screen()
_DEFAULT_TURTLE = Turtle()


def _get_screen():
    return _DEFAULT_SCREEN


def _get_turtle():
    return _DEFAULT_TURTLE


for _name in (
    "forward", "fd", "backward", "bk", "back", "right", "rt", "left", "lt",
    "goto", "setpos", "setposition", "setx", "sety", "setheading", "seth",
    "home", "circle", "dot", "penup", "pu", "up", "pendown", "pd", "down",
    "pensize", "width", "pencolor", "fillcolor", "color", "begin_fill", "end_fill",
    "hideturtle", "ht", "showturtle", "st", "speed", "shape", "shapesize",
    "turtlesize", "write", "xcor", "ycor", "position", "pos", "heading", "isdown",
    "distance", "towards", "stamp", "begin_poly", "end_poly", "get_poly", "getscreen",
):
    globals()[_name] = getattr(_DEFAULT_TURTLE, _name)

for _sname in ("bgcolor", "title", "setup", "screensize", "colormode", "tracer", "update", "exitonclick", "bye", "mainloop", "clearscreen"):
    globals()[_sname] = getattr(_DEFAULT_SCREEN, _sname)


def done():
    _SCENE.flush()


def clear():
    _SCENE.elements.clear()


def reset():
    _SCENE.elements.clear()
    _DEFAULT_TURTLE.reset()
'''
