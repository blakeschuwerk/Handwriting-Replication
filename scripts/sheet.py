"""A parametric model of the ruling on a photographed sheet of paper.

The whole point of this module is a parameter count. Fitting each ruled line
independently takes 3 numbers per line -- 84 for a 28-line page -- and measures
4.40px mean error against the real ink. One global sheet takes 7 and measures
2.74px. Fewer parameters, better fit.

That matters for more than tidiness. When detection is wrong it is now wrong
about a *frame*, not about 28 unrelated curves, so a user can correct it by
dragging four corners and letting the model re-solve against the ink. There is
no way to offer that on 84 independent parameters.

Coordinates
-----------
Page space is (u, v). ``v`` counts ruled lines, so v=3.0 is exactly on the
fourth rule. ``u`` runs along the lines, anchored at the red margin.

The scale of ``u`` is fixed so that one unit of u equals one unit of v -- the
map is a similarity at the page centre. This is load-bearing rather than
cosmetic: it makes a word's page-space width ``aspect * scale`` regardless of
which line the word sits on, which is what lets layout decide line breaks
before it knows what line anything landed on.

Model
-----
A homography carries image space to page space, and page-space curvature is
added on top::

    (u, v_persp) = H . (x, y)          # projective, 8 dof
    v            = v_persp + B(t)      # page bow, 2 dof
    B(t)         = c1 t(1-t) + c2 t(1-t)(2t-1)

``t`` is the normalised position across the writing area. The bow lives in
page-u rather than image-x so that both directions stay closed form, and the
two bubble functions are used because they vanish at both ends and are
therefore orthogonal to what the homography already expresses -- a plain cubic
in x is degenerate with H and the fit wanders.
"""

import json

import cv2
import numpy as np
from scipy.signal import find_peaks

VERSION = 1


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class Norm:
    """Pixels to a centred, unit-ish frame.

    Raw pixel coordinates reach ~4000 and the fit contains products like
    ``i * x``, which pushes design-matrix entries past 1e5 and destroys the
    conditioning. Everything is fitted in this frame instead.
    """

    __slots__ = ("w", "h", "s", "cx", "cy")

    def __init__(self, w, h):
        self.w, self.h = float(w), float(h)
        self.s = 2.0 / max(self.w, self.h)
        self.cx, self.cy = self.w / 2.0, self.h / 2.0

    def to(self, x, y):
        return (np.asarray(x, float) - self.cx) * self.s, (np.asarray(y, float) - self.cy) * self.s

    def back(self, xn, yn):
        return np.asarray(xn, float) / self.s + self.cx, np.asarray(yn, float) / self.s + self.cy


# ---------------------------------------------------------------------------
# The sheet
# ---------------------------------------------------------------------------

class Sheet:
    """Image <-> page mapping for one photographed sheet."""

    def __init__(self, M, c1, c2, u_left, u_right, i_first, n_lines,
                 size, spacing_hint=0.0, margin_x=None, crop=None,
                 from_corners=False, rows=None):
        self.M = np.asarray(M, float).reshape(3, 3)   # normalised image -> page
        self.Minv = np.linalg.inv(self.M)
        self.c1, self.c2 = float(c1), float(c2)
        self.u_left, self.u_right = float(u_left), float(u_right)
        self.i_first, self.n_lines = int(i_first), int(n_lines)
        self.size = (int(size[0]), int(size[1]))
        self.spacing_hint = float(spacing_hint)
        self.margin_x = None if margin_x is None else float(margin_x)
        self.norm = Norm(*self.size)
        # Four image-space corners, TL TR BR BL, placed by hand. The writing
        # area is normally a rectangle in page space, which under the homography
        # forces its left and right edges through one vanishing point. A printed
        # margin only lands on such an edge when the u axis happens to share its
        # direction, and the u shear is a free gauge choice -- so when the
        # margin search fails there is no value of u_left that will ever put the
        # guide on the printed line. It has the wrong direction, not the wrong
        # offset. A hand-placed quad sidesteps the gauge entirely.
        self.crop = None if crop is None else [[float(a), float(b)] for a, b in crop]
        # True when the page was defined by hand from its four corners rather
        # than inferred from ruling. There is no ink to score such a sheet
        # against, so the fit checks must not judge it.
        self.from_corners = bool(from_corners)
        # Writing lines at irregular heights, for a printed worksheet: each is
        # [v, u0, u1] in page space, top to bottom. A worksheet's answer blanks
        # sit wherever the questions put them, so no lattice describes them --
        # but they are still straight lines on one flat sheet, so a single
        # homography makes every one of them level. Line index k means rows[k];
        # past either end the rows carry on at one line height apart, which is
        # what lets "bottom +" add a line under the last blank.
        # None means the ordinary lattice, where line i is simply v = i.
        self.rows = None if not rows else [[float(a), float(b), float(c)]
                                           for a, b, c in rows]

    # -- line index <-> page v ----------------------------------------------
    # Everything that asks "where is line i" goes through these, so a sheet of
    # irregular rows and a ruled lattice look the same to the rest of the code.
    # Word geometry *around* a line (its height, its drift) stays in raw page
    # units either way, which is why a word on a worksheet blank is the same
    # size as one on ruled paper rather than stretched to the gap above it.

    def row_v(self, i):
        """Page v of line ``i``."""
        if not self.rows:
            return float(i)
        n = len(self.rows)
        k = int(np.clip(round(float(i)), 0, n - 1))
        return self.rows[k][0] + (float(i) - k)

    def line_frac(self, v):
        """Page v -> fractional line index: the inverse of row_v."""
        if not self.rows:
            return float(v)
        vs = np.array([r[0] for r in self.rows])
        k = int(np.argmin(np.abs(vs - float(v))))
        if k == 0 and v < vs[0]:
            return float(v) - vs[0]
        if k == len(vs) - 1 and v > vs[-1]:
            return k + float(v) - vs[-1]
        return k + (float(v) - vs[k])

    def line_of(self, v):
        """Page v -> the line it is on."""
        return int(round(self.line_frac(v)))

    # -- bow ---------------------------------------------------------------

    def _t(self, u):
        span = self.u_right - self.u_left
        if abs(span) < 1e-9:
            return np.zeros_like(np.asarray(u, float))
        return (np.asarray(u, float) - self.u_left) / span

    def _bow(self, u):
        # t is clamped because the bow is parameterised on the writing area,
        # which the user and _anchor can both move. If that span ever collapses,
        # t runs far outside [0,1] and this cubic explodes -- turning a merely
        # poor fit into residuals of tens of thousands of pixels. The bow is
        # only meaningful across the page, so extrapolating it wildly beyond the
        # edges is never right anyway.
        t = np.clip(self._t(u), -0.25, 1.25)
        return self.c1 * t * (1 - t) + self.c2 * t * (1 - t) * (2 * t - 1)

    # -- image -> page -----------------------------------------------------

    def uv(self, x, y):
        """Pixel -> (u, v). v is fractional line index."""
        xn, yn = self.norm.to(x, y)
        xn, yn = np.atleast_1d(xn), np.atleast_1d(yn)
        p = self.M @ np.stack([xn, yn, np.ones_like(xn)])
        w = np.where(np.abs(p[2]) < 1e-12, 1e-12, p[2])
        u, v = p[0] / w, p[1] / w
        return u, v + self._bow(u)

    # -- page -> image -----------------------------------------------------

    def xy(self, i, u):
        """(line index, u) -> pixel. Accepts scalars or arrays."""
        i = np.atleast_1d(np.asarray(i, float))
        u = np.atleast_1d(np.asarray(u, float))
        i, u = np.broadcast_arrays(i, u)
        v = i - self._bow(u)
        q = self.Minv @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        w = np.where(np.abs(q[2]) < 1e-12, 1e-12, q[2])
        x, y = self.norm.back(q[0] / w, q[1] / w)
        return x.reshape(u.shape), y.reshape(u.shape)

    def point(self, i, u):
        x, y = self.xy(i, u)
        return float(x[0]), float(y[0])

    # -- local quantities (these replace line_geometry) ---------------------

    def spacing_px(self, i, u):
        """Pixel distance to the next rule: the actual height budget here."""
        x0, y0 = self.xy(i, u)
        x1, y1 = self.xy(np.asarray(i, float) + 1.0, u)
        return float(np.hypot(x1 - x0, y1 - y0)[0])

    def tangent_deg(self, i, u, d=0.05):
        """Direction of the rule at this point, in degrees. Includes the bow."""
        xa, ya = self.xy(i, np.asarray(u, float) - d)
        xb, yb = self.xy(i, np.asarray(u, float) + d)
        return float(np.degrees(np.arctan2(yb - ya, xb - xa))[0])

    def polyline(self, i, n=24):
        return self.polyline_at(i, n)

    def crop_uv(self):
        """The hand-placed corners in page space, TL TR BR BL.

        A homography maps straight lines to straight lines, so an edge drawn
        straight on the photo is straight in page space too, give or take the
        bow -- which is small over one page.
        """
        if self.crop is None:
            return None
        out = []
        for x, y in self.crop:
            u, v = self.uv(float(x), float(y))
            out.append((float(u[0]), float(v[0])))
        return out

    def lines_in_crop(self):
        """Which whole ruled lines fit inside a hand-placed writing area.

        Blake's rule: a line is auto-included only if *all* of it is inside the
        four corners. On a slanted quad the bottom-left corner routinely cuts a
        rule that the bottom-right corner would still include, and half a line
        is not somewhere you can write.

        Both ends of the line have to land on the quad's own left and right
        edges, which for a convex quad is enough to put the whole span inside.
        Returns (i_first, n_lines), or None if there is no crop or nothing fits.
        Lines added by hand with top/bottom +- deliberately live outside this.
        """
        q = self.crop_uv()
        if q is None:
            return None
        (_, v_tl), (_, v_tr), (_, v_br), (_, v_bl) = q

        def whole_line_inside(i):
            i = self.row_v(i)
            for a, b in ((v_tl, v_bl), (v_tr, v_br)):   # left edge, right edge
                if abs(b - a) < 1e-9:
                    if abs(i - a) > 1e-9:
                        return False
                    continue
                t = (i - a) / (b - a)
                if t < -1e-9 or t > 1.0 + 1e-9:
                    return False
            return True

        vs = (v_tl, v_tr, v_br, v_bl)
        lo = int(np.floor(self.line_frac(min(vs)))) - 1
        hi = int(np.ceil(self.line_frac(max(vs)))) + 1
        ok = [i for i in range(lo, hi + 1) if whole_line_inside(i)]
        if not ok:
            return None
        return ok[0], len(ok)

    def u_range(self, i):
        """Where line ``i`` may hold text: the rule clipped to the writing area.

        The interpolation is clamped rather than culled, deliberately: lines
        added past the quad with top/bottom +- still have to be drawable and
        writable, and clamping gives them the sensible full width of the
        nearest edge. Which lines *exist* is decided by lines_in_crop().
        """
        q = self.crop_uv()
        if q is None:
            if self.rows:
                # Each printed blank starts and stops where it was printed.
                r = self.rows[int(np.clip(round(float(i)), 0, len(self.rows) - 1))]
                # The corner handles still narrow the writing area; they just
                # cannot widen a blank past where it was printed.
                lo, hi = max(r[1], self.u_left), min(r[2], self.u_right)
                return (lo, hi) if hi - lo > 1e-6 else (r[1], r[2])
            return self.u_left, self.u_right
        i = self.row_v(i)

        def cross(a, b, v):
            (u0, v0), (u1, v1) = a, b
            if abs(v1 - v0) < 1e-9:
                return u0
            t = (v - v0) / (v1 - v0)
            return u0 + (u1 - u0) * max(0.0, min(1.0, t))

        lo = cross(q[0], q[3], float(i))      # TL -> BL
        hi = cross(q[1], q[2], float(i))      # TR -> BR
        return (lo, hi) if hi > lo else (hi, lo)

    def polyline_at(self, i, n=24):
        lo, hi = self.u_range(i)
        u = np.linspace(lo, hi, n)
        x, y = self.xy(np.full(n, self.row_v(i)), u)
        return np.stack([x, y], 1)

    def line_bounds(self, i):
        """Pixel endpoints of one rule across the writing area."""
        lo, hi = self.u_range(i)
        v = self.row_v(i)
        x, y = self.xy(np.array([v, v]), np.array([lo, hi]))
        return (float(x[0]), float(y[0])), (float(x[1]), float(y[1]))

    def shift_u(self, d):
        """Slide the u origin. Used to put u=0 on the margin once it is found."""
        T = np.array([[1.0, 0.0, float(d)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.M = T @ self.M
        self.Minv = np.linalg.inv(self.M)
        self.u_left += d
        self.u_right += d
        if self.rows:
            for r in self.rows:
                r[1] += d
                r[2] += d
        return self

    def sample(self, img, i_grid, u_grid):
        """Bilinear-sample an image on a page-space grid. Returns (len(i), len(u))."""
        II, UU = np.meshgrid(np.asarray(i_grid, float), np.asarray(u_grid, float),
                             indexing="ij")
        x, y = self.xy(II.ravel(), UU.ravel())
        mx = x.reshape(II.shape).astype(np.float32)
        my = y.reshape(II.shape).astype(np.float32)
        return cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # -- serialisation -----------------------------------------------------

    def to_json(self):
        return {
            "version": VERSION,
            "M": self.M.ravel().tolist(),
            "bow": [self.c1, self.c2],
            "u_left": self.u_left, "u_right": self.u_right,
            "i_first": self.i_first, "n_lines": self.n_lines,
            "size": list(self.size),
            "spacing_hint": self.spacing_hint,
            "margin_x": self.margin_x,
            "crop": self.crop,
            "from_corners": self.from_corners,
            "rows": self.rows,
        }

    @staticmethod
    def from_json(d):
        return Sheet(d["M"], d["bow"][0], d["bow"][1], d["u_left"], d["u_right"],
                     d["i_first"], d["n_lines"], d["size"],
                     d.get("spacing_hint", 0.0), d.get("margin_x"), d.get("crop"),
                     d.get("from_corners", False), d.get("rows"))

    def __repr__(self):
        return (f"Sheet(lines={self.n_lines} from {self.i_first}, "
                f"u=[{self.u_left:.2f},{self.u_right:.2f}], "
                f"bow=({self.c1:+.3f},{self.c2:+.3f}))")


def sheet_from_corners(corners, size, rows=30.0, aspect=8.5 / 11.0):
    """Build a Sheet from the four corners of the page, with no ruling at all.

    Everything else in this module infers the page from its ruled lines, which
    is the right thing when there are ruled lines. A printed worksheet has none
    -- or worse, has printed rules at wildly uneven spacing that no lattice can
    describe -- yet it still sits at an angle and still needs handwriting to
    recede with it. Four corners are enough: a homography has eight degrees of
    freedom and four point correspondences supply exactly eight.

    Page space is defined so one unit is one line height, with the sheet
    ``rows`` units tall and ``rows * aspect`` wide (US Letter by default). That
    keeps u and v in the same units the rest of the code already assumes, so a
    sheet made this way is interchangeable with a detected one.

    ``corners`` is [TL, TR, BR, BL] in pixels. No page bow is fitted -- a loose
    sheet on a desk is flat enough, and there is no ruling here to measure a
    curl against.
    """
    if corners is None or len(corners) != 4:
        raise ValueError("need four page corners")
    W, H = int(size[0]), int(size[1])
    norm = Norm(W, H)
    src = np.array([norm.to(float(x), float(y)) for x, y in corners], np.float32)
    hv = float(rows)
    wu = hv * float(aspect)
    dst = np.array([[0.0, 0.0], [wu, 0.0], [wu, hv], [0.0, hv]], np.float32)
    M = cv2.getPerspectiveTransform(src.reshape(4, 1, 2), dst.reshape(4, 1, 2))
    # rows + 1 line indices, because 0..rows inclusive is what spans the sheet:
    # with n_lines = rows the last index is rows-1 and the bottom edge of the
    # page lands a whole row above the corner the user actually placed.
    sh = Sheet(M, 0.0, 0.0, 0.0, wu, 0, int(round(hv)) + 1, (W, H),
               from_corners=True)
    sh.spacing_hint = sh.spacing_px(hv / 2.0, wu / 2.0)
    return sh


def sheet_from_lines(lines, size, base, max_unit=1.6, rounds=5):
    """Fit a sheet to a worksheet's printed answer lines.

    The lines are what the paper actually says about its own perspective. They
    are all straight and all parallel on the real sheet, so the homography that
    makes every one of them level *is* the page's perspective -- which is the
    same inverse that ruled paper gets, just fitted to lines at irregular
    heights instead of a lattice.

    ``lines`` are dicts with pixel endpoints ``p0``/``p1`` (printed_lines).
    ``base`` is the sheet in use now; it only seeds each line's height, so the
    fit starts near the answer instead of having to find the gauge.

    The heights themselves are unknowns, not inputs: each round fits the
    homography with every line's height held fixed, then moves each height to
    where the new homography says that line is. Five rounds settle it.

    The line height is then set to the closest pair of blanks when they are
    close enough to be one answer's lines, so "size x line spacing" means the
    same thing it does on ruled paper. A sheet whose blanks are all far apart
    keeps the page-corners unit instead -- the gap there includes a question,
    and writing that tall would fill it.
    """
    if not lines:
        raise ValueError("no printed lines to fit")
    W, H = int(size[0]), int(size[1])
    nrm = Norm(W, H)
    xs, ys, lab = [], [], []
    for k, d in enumerate(lines):
        (x0, y0), (x1, y1) = d["p0"], d["p1"]
        t = np.linspace(0.0, 1.0, 24)
        xs.append(x0 + (x1 - x0) * t)
        ys.append(y0 + (y1 - y0) * t)
        lab.append(np.full(24, k))
    xs, ys, lab = np.concatenate(xs), np.concatenate(ys), np.concatenate(lab)
    xn, yn = nrm.to(xs, ys)
    n = len(lines)

    _, v0 = base.uv(xs, ys)
    heights = np.array([np.median(v0[lab == k]) for k in range(n)])
    p_v = None
    if n == 1:
        # One line fixes its own slope but not the perspective; keep the base
        # sheet's projective part and only level the line.
        h = base.M
        p_v = np.array([h[1, 0], h[1, 1], h[1, 2], h[2, 0], h[2, 1]]) / h[2, 2]
    for _ in range(rounds if n > 1 else 0):
        p_v, _r, _inl = _fit_v_row(xn, yn, heights[lab])
        pred = (p_v[0] * xn + p_v[1] * yn + p_v[2]) / (p_v[3] * xn + p_v[4] * yn + 1.0)
        heights = np.array([np.median(pred[lab == k]) for k in range(n)])

    # One line height: the tightest gap between consecutive blanks, if that
    # gap looks like two lines of one answer rather than a question between.
    order = np.argsort(heights)
    gaps = np.diff(heights[order])
    unit = 1.0
    if len(gaps) and 0.2 < gaps.min() < max_unit:
        unit = float(gaps.min())
    if n > 1:
        # rescale so v counts line heights from the first blank
        h0, h1, h2, h6, h7 = p_v
        v_top = float(heights[order[0]])
        p_v = np.array([(h0 - v_top * h6) / unit, (h1 - v_top * h7) / unit,
                        (h2 - v_top) / unit, h6, h7])
    M = _u_row(p_v, 0.0)
    sh = Sheet(M, 0.0, 0.0, 0.0, 1.0, 0, 1, (W, H), from_corners=True)
    rows = []
    for k in order:
        d = lines[int(k)]
        u, v = sh.uv(np.array([d["p0"][0], d["p1"][0]]),
                     np.array([d["p0"][1], d["p1"][1]]))
        rows.append([float(np.mean(v)), float(min(u)), float(max(u))])
    sh.rows = rows
    sh.u_left = min(r[1] for r in rows)
    sh.u_right = max(r[2] for r in rows)
    sh.i_first, sh.n_lines = 0, len(rows)
    mid = rows[len(rows) // 2]
    sh.spacing_hint = sh.spacing_px(mid[0], (mid[1] + mid[2]) / 2.0)
    return sh


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _fit_v_row(xn, yn, v, iters=6, spacing=1.0):
    """Robust fit of the two homography rows that produce v.

    v = (h0 x + h1 y + h2) / (h6 x + h7 y + 1), rearranged to be linear:
        h0 x + h1 y + h2 - v h6 x - v h7 y = v

    IRLS rather than plain least squares because spurious peaks (a shadow, the
    facing page) otherwise drag the whole sheet.
    """
    A = np.stack([xn, yn, np.ones_like(xn), -v * xn, -v * yn], 1)
    w = np.ones_like(v)
    p = None
    for _ in range(iters):
        Aw = A * w[:, None]
        p, *_ = np.linalg.lstsq(Aw, v * w, rcond=None)
        pred = (p[0] * xn + p[1] * yn + p[2]) / (p[3] * xn + p[4] * yn + 1.0)
        r = np.abs(pred - v)
        s = max(np.median(r) * 1.4826, 1e-4)
        w = 1.0 / (1.0 + (r / (3.0 * s)) ** 2)   # Cauchy
    resid = np.abs((p[0] * xn + p[1] * yn + p[2]) /
                   (p[3] * xn + p[4] * yn + 1.0) - v)
    inl = resid < 3.0 * max(np.median(resid) * 1.4826, 1e-4)
    return p, resid, inl


def _u_row(p_v, c):
    """Complete the homography with a u row.

    Only the v row is determined by the ruling; u has three degrees of freedom
    (offset, scale, shear) that no amount of looking at parallel lines can pin
    down. They are fixed by requiring the map to be a similarity at the page
    centre -- u perpendicular to v and at the same scale -- which is what makes
    one unit of u equal one line height. `c` slides the origin along u and is
    chosen so that u=0 lands on the margin.
    """
    h0, h1, h2, h6, h7 = p_v
    a = h0 - h2 * h6          # dv/dx at the page centre
    b = h1 - h2 * h7          # dv/dy
    # rotate grad(v) by -90 deg so u grows to the right
    h3 = b + c * h6
    h4 = -a + c * h7
    h5 = c
    return np.array([[h3, h4, h5],
                     [h0, h1, h2],
                     [h6, h7, 1.0]], float)


def _fit_bow(u, resid_v):
    """Least squares on the two bubble functions, in page-u."""
    lo, hi = np.percentile(u, [2, 98])
    span = max(hi - lo, 1e-9)
    t = (u - lo) / span
    B = np.stack([t * (1 - t), t * (1 - t) * (2 * t - 1)], 1)
    c, *_ = np.linalg.lstsq(B, resid_v, rcond=None)
    return float(c[0]), float(c[1]), float(lo), float(hi)


def fit_sheet(obs, size, spacing, margin_x=None, rounds=4):
    """Fit a Sheet to rule observations.

    obs: (N,3) array of (x, y, line_index) sampled from the real ink.

    Perspective and bow are alternated rather than fitted in one shot. The bow
    is defined over page-u, which does not exist until the perspective part is
    solved, so the first bow estimate is made against a slightly wrong u; two
    or three alternations converge and buy roughly 0.5px of mean error.
    """
    obs = np.asarray(obs, float)
    if len(obs) < 30:
        raise ValueError(f"need at least 30 rule observations, got {len(obs)}")
    nrm = Norm(*size)
    xn, yn = nrm.to(obs[:, 0], obs[:, 1])
    v = obs[:, 2]

    c1 = c2 = 0.0
    u_lo, u_hi = 0.0, 1.0
    p_v = resid = inl = None
    u0 = np.zeros_like(v)

    for _ in range(rounds):
        # perspective explains what the bow does not
        span = max(u_hi - u_lo, 1e-9)
        t = (u0 - u_lo) / span
        bow = c1 * t * (1 - t) + c2 * t * (1 - t) * (2 * t - 1)
        p_v, resid, inl = _fit_v_row(xn, yn, v - bow, spacing=spacing)

        M0 = _u_row(p_v, 0.0)
        q = M0 @ np.stack([xn, yn, np.ones_like(xn)])
        u0 = q[0] / q[2]
        v_persp = q[1] / q[2]
        c1, c2, u_lo, u_hi = _fit_bow(u0[inl], (v - v_persp)[inl])

    # anchor u=0 on the red margin when we have one, else on the left extent
    if margin_x is not None:
        mxn, myn = nrm.to(np.array([float(margin_x)]), np.array([nrm.cy]))
        qm = M0 @ np.stack([mxn, myn, np.ones_like(mxn)])
        shift = -float((qm[0] / qm[2])[0])
    else:
        shift = -u_lo

    # Writing starts at the margin when there is one -- that is what a margin
    # is for. The ink extent only tells us where the *rules* start, and on this
    # paper they run past the margin to the page edge.
    left = 0.0 if margin_x is not None else (u_lo + shift)
    M = _u_row(p_v, shift)
    sheet = Sheet(M, c1, c2, left, u_hi + shift,
                  int(np.floor(v[inl].min() + 0.5)),
                  int(round(v[inl].max() - v[inl].min())) + 1,
                  size, spacing_hint=spacing, margin_x=margin_x)
    return sheet, {"resid_v": resid, "inliers": inl}


def refit(sheet, obs, spacing=None):
    """Re-solve after the user has moved something. Keeps the writing area."""
    sp = spacing or sheet.spacing_hint
    new, info = fit_sheet(obs, sheet.size, sp, margin_x=sheet.margin_x)
    new.u_left, new.u_right = sheet.u_left, sheet.u_right
    new.i_first, new.n_lines = sheet.i_first, sheet.n_lines
    return new, info


def residuals_px(sheet, obs):
    """Per-observation error in pixels -- the number that actually matters."""
    obs = np.asarray(obs, float)
    _, v = sheet.uv(obs[:, 0], obs[:, 1])
    dv = v - obs[:, 2]
    mid = sheet.i_first + sheet.n_lines / 2.0
    sp = sheet.spacing_px(mid, (sheet.u_left + sheet.u_right) / 2.0)
    return np.abs(dv) * sp


def find_margin_u(sheet, red, search=(-8.0, 0.45), step=0.02):
    """Locate the printed margin in page space and return its u.

    Must be done in page space, not image space: perspective tilts the margin,
    so averaging fixed-x columns smears one sharp line across a hundred pixels
    and the peak both weakens and moves. Under the sheet the margin is straight
    and vertical, so a profile over u shows it cleanly.
    """
    lo = sheet.u_left + search[0]
    hi = sheet.u_left + search[1] * (sheet.u_right - sheet.u_left)
    us = np.arange(lo, hi, step)
    if len(us) < 20:
        return None
    lines = np.arange(sheet.i_first, sheet.i_first + sheet.n_lines, 0.5)
    grid = sheet.sample(red, lines, us)

    # Which of those samples actually landed on the photograph. On a close-up
    # the margin runs out of frame partway down the page, and counting those
    # off-image samples as "no margin here" pushed the continuity score below
    # its threshold -- so a margin that is plainly visible was rejected and the
    # guide was then drawn at an arbitrary u.
    II, UU = np.meshgrid(lines, us, indexing="ij")
    gx, gy = sheet.xy(II.ravel(), UU.ravel())
    H_, W_ = red.shape[:2]
    inside = ((gx >= 0) & (gx < W_) & (gy >= 0) & (gy < H_)).reshape(II.shape)

    prof = np.median(np.where(inside, grid, np.nan), axis=0)
    prof = np.nan_to_num(prof, nan=0.0)
    prof = prof - np.median(prof)
    if prof.std() < 1e-6:
        return None
    pk, props = find_peaks(prof, prominence=prof.std() * 2.0,
                           distance=max(3, int(0.25 / step)))
    if not len(pk):
        return None
    # Continuity: a real margin shows up on most lines, a smudge does not.
    # Measured against each line's own background rather than a global
    # threshold, which would be set by unrelated bright regions of the page.
    bg = np.nanmedian(np.where(inside, grid, np.nan), axis=1, keepdims=True)
    bg = np.nan_to_num(bg, nan=0.0)
    best, best_score = None, 0.0
    for k, x in enumerate(pk):
        ok = inside[:, x]
        # A candidate seen on only a sliver of the page is not the margin. On a
        # close-up the strongest red peak sat in the shadow at the page edge
        # with 10% of its samples on the photo, 73px from the real margin --
        # picking it would draw a confident red line in the wrong place, which
        # is worse than reporting that the margin was not found.
        if ok.sum() < 4 or ok.mean() < 0.40:
            continue
        # scored only over the lines where this u is actually on the photo
        frac = float(((grid[ok, x] - bg[ok, 0]) > 0.4 * prof[x]).mean())
        score = props["prominences"][k] * frac * ok.mean()
        if frac > 0.55 and score > best_score:
            best, best_score = us[x], score
    return None if best is None else float(best)


def find_extent_u(sheet, response, pad=0.3, keep=0.25):
    """Where the ruling starts and ends, in page space.

    One measurement for the whole sheet instead of one per rule. The per-rule
    version this replaces produced left endpoints spanning 924px on a page
    whose ruling starts at a single place -- that spread was measurement noise,
    and it is what made the drawn lines look ragged.
    """
    span = sheet.u_right - sheet.u_left
    us = np.arange(sheet.u_left - pad * span, sheet.u_right + pad * span, 0.05)
    lines = np.arange(sheet.i_first, sheet.i_first + sheet.n_lines, 1.0)
    prof = np.median(sheet.sample(response, lines, us), axis=0)
    if prof.max() <= 0:
        return sheet.u_left, sheet.u_right
    good = prof > prof.max() * keep
    idx = np.flatnonzero(good)
    if not len(idx):
        return sheet.u_left, sheet.u_right
    return float(us[idx[0]]), float(us[idx[-1]])


def line_response(sheet, response, i, n=48):
    """Mean ink response along one rule, including rules outside n_lines."""
    H, W = response.shape
    pts = sheet.polyline_at(i, n)
    x = pts[:, 0]
    y = pts[:, 1]
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if ok.sum() < n * 0.6:
        return None
    return float(response[y[ok].astype(int), x[ok].astype(int)].mean())


def snap_response(sheet, response, i, n=48, span=0.45, steps=19):
    """Best ink response near rule i, searching a fraction of a line either way.

    Extrapolating the fit past the observed rules drifts by a few pixels per
    line, which is enough to sample a candidate rule in the gap beside it and
    score it as blank. Searching a window finds the rule that is really there.
    """
    best_v, best_d = None, 0.0
    for d in np.linspace(-span, span, steps):
        v = line_response(sheet, response, i + d, n)
        if v is not None and (best_v is None or v > best_v):
            best_v, best_d = v, float(d)
    return best_v, best_d


def extend_lines(sheet, response, max_add=8, keep=0.35):
    """Grow the sheet onto rules the tracker missed.

    Detection loses rules where the page curls into shadow, so the fitted grid
    stops short of the real ruling. The model is parametric, so candidate rules
    above and below cost nothing to evaluate -- accept them while they still
    carry ink comparable to the rules we already trust.
    """
    base = [line_response(sheet, response, sheet.i_first + k)
            for k in range(sheet.n_lines)]
    base = [b for b in base if b is not None]
    if not base:
        return sheet, (0, 0)
    thr = float(np.median(base)) * keep

    up = 0
    while up < max_add:
        v, _ = snap_response(sheet, response, sheet.i_first - (up + 1))
        if v is None or v < thr:
            break
        up += 1
    down = 0
    while down < max_add:
        v, _ = snap_response(sheet, response, sheet.i_first + sheet.n_lines + down)
        if v is None or v < thr:
            break
        down += 1

    sheet.i_first -= up
    sheet.n_lines += up + down
    return sheet, (up, down)


def line_confidence(sheet, response, n=48):
    """How much more ink sits ON each rule than in the gap beside it.

    Contrast against the immediate neighbourhood, not the raw response. The
    flat-fielded blue channel goes negative where the page falls into shadow,
    so a raw reading scores a perfectly placed rule at the top of the page as
    zero -- which is exactly the false alarm that teaches a user to ignore the
    warning. Contrast is immune to that offset, and it measures the thing we
    actually care about: is there a rule here rather than half a line away.

    Normalised so 1.0 is a typical rule on this page.
    """
    H, W = response.shape

    def sample(i):
        pts = sheet.polyline(i, n)
        xs = np.clip(pts[:, 0], 0, W - 1).astype(int)
        ys = np.clip(pts[:, 1], 0, H - 1).astype(int)
        return response[ys, xs].mean()

    out = []
    for k in range(sheet.n_lines):
        i = sheet.i_first + k
        on = sample(i)
        gap = 0.5 * (sample(i - 0.5) + sample(i + 0.5))
        out.append(float(on - gap))
    a = np.array(out)
    pos = a[a > 0]
    med = np.median(pos) if pos.size else 1.0
    if med <= 0:
        med = 1.0
    return np.clip(a / med, 0.0, 1.5).tolist()
