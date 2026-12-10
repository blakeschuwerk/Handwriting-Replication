"""Find the printed lines on a worksheet: answer blanks, fill-in underlines.

The ruled-paper detector in ``paper.py`` looks for a *lattice* -- evenly spaced
blue rules across the whole page -- and a worksheet has no such thing. Its
lines are black, sit at whatever spacing the questions need, and stop short of
the page edges. So this looks for the lines themselves instead of a pattern:

1. A black-hat filter picks out thin dark strokes against the local paper
   brightness, so a page falling into shadow does not drown them.
2. A probabilistic Hough transform proposes straight pieces at any angle near
   horizontal. Perspective tilts each line a little differently, so there is no
   single angle to search at.
3. Pieces that lie on the same straight line are merged, then each merged line
   is re-measured against the ink: where it really starts and stops, and where
   its centre runs.

What separates a printed line from a row of text is that a line is *alone*:
there is ink on it and none just above or below. Text has letter bodies above
its baseline, and a Hough line through text is exactly that baseline. That test
is made per pixel along the line, which is also what stops a blank from
creeping left over the "Name:" label that sits right on its end.

``answer_lines`` then applies Blake's rule for telling answer blanks from
everything else: an answer line is about as long as the other answer lines on
the page. An underlined word or a short fill-in blank can share the slope, but
not the length.

Everything is measured on a copy scaled to ~1600px, which keeps it near 0.2s on
a 12-megapixel phone photo, and returned in full-resolution pixels.
"""

import cv2
import numpy as np

WORK_PX = 1600          # long side of the working copy
MAX_TILT_DEG = 25.0     # anything steeper is not a line you write along


def _union_find(n):
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def join(a, b):
        par[find(a)] = find(b)

    return find, join


def detect(bgr):
    """Every thin, straight, near-horizontal printed line on the photo.

    Returns a list of dicts, in full-resolution pixels::

        {"p0": [x, y], "p1": [x, y], "length": px, "angle": deg}

    ``p0`` is the left end. Lines are sorted top to bottom.
    """
    H, W = bgr.shape[:2]
    f = min(1.0, WORK_PX / float(max(H, W)))
    sm = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else bgr
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    h, w = g.shape

    # Dark-on-light strokes thinner than the kernel. The threshold is relative
    # to this photo: a printed line on a dim photo is far lighter than on a
    # bright scan, while the 92nd percentile tracks "how dark is ink here".
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    thr = max(18.0, float(np.percentile(bh, 92)))
    ink = (bh > thr).astype(np.uint8)

    segs = cv2.HoughLinesP(ink * 255, 1, np.pi / 720, 60,
                           minLineLength=int(w * 0.04), maxLineGap=5)
    if segs is None:
        return []
    S = []
    for x0, y0, x1, y1 in segs.reshape(-1, 4).astype(float):
        if x1 < x0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if abs(np.degrees(np.arctan2(y1 - y0, x1 - x0))) <= MAX_TILT_DEG:
            S.append((x0, y0, x1, y1))
    if not S:
        return []
    S = np.array(S)
    slope = (S[:, 3] - S[:, 1]) / np.maximum(S[:, 2] - S[:, 0], 1e-9)

    # Hough reports one thick line as several overlapping pieces, and a long
    # line as several end-to-end ones. Same slope, same height where they
    # overlap, and close enough end to end -> the same line.
    find, join = _union_find(len(S))
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if abs(slope[i] - slope[j]) > 0.03:
                continue
            if max(S[i, 0], S[j, 0]) - min(S[i, 2], S[j, 2]) > 25:
                continue
            xm = (max(S[i, 0], S[j, 0]) + min(S[i, 2], S[j, 2])) / 2.0
            yi = S[i, 1] + slope[i] * (xm - S[i, 0])
            yj = S[j, 1] + slope[j] * (xm - S[j, 0])
            if abs(yi - yj) < 4.0:
                join(i, j)
    groups = {}
    for i in range(len(S)):
        groups.setdefault(find(i), []).append(i)

    found = []
    for idx in groups.values():
        line = _measure(ink, S[idx])
        if line is not None:
            found.append(line)
    found = _dedupe(found)

    out = []
    for x0, x1, m, c in found:
        p0 = [x0 / f, (m * x0 + c) / f]
        p1 = [x1 / f, (m * x1 + c) / f]
        out.append({"p0": [round(p0[0], 1), round(p0[1], 1)],
                    "p1": [round(p1[0], 1), round(p1[1], 1)],
                    "length": round(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1),
                    "angle": round(float(np.degrees(np.arctan(m))), 3)})
    out.sort(key=lambda d: (d["p0"][1] + d["p1"][1]) / 2.0)
    return out


def _measure(ink, pieces):
    """Re-measure one merged line against the ink. Returns (x0, x1, m, c) or None.

    The Hough endpoints are only a proposal: they stop at the first gap the
    accumulator did not bridge and they include text baselines. Walking the
    line pixel by pixel finds where the stroke really runs, and the centroid of
    the ink across it gives a sub-pixel centre to fit.
    """
    h, w = ink.shape
    P = np.concatenate([pieces[:, :2], pieces[:, 2:]])
    L = np.hypot(pieces[:, 2] - pieces[:, 0], pieces[:, 3] - pieces[:, 1])
    wt = np.concatenate([L, L])
    A = np.stack([P[:, 0], np.ones(len(P))], 1)
    m, c = np.linalg.lstsq(A * wt[:, None], P[:, 1] * wt, rcond=None)[0]

    xs = np.arange(int(P[:, 0].min()) - 40, int(P[:, 0].max()) + 41)
    xs = xs[(xs >= 0) & (xs < w)]
    on = np.zeros(len(xs), bool)
    cy = np.full(len(xs), np.nan)
    off = np.arange(-3, 4)
    for k, x in enumerate(xs):
        yi = int(round(m * x + c))
        if yi < 10 or yi >= h - 10:
            continue
        col = ink[yi - 3:yi + 4, x]
        if not col.any():
            continue
        # Alone: nothing in a band just above. A text baseline always has
        # letter bodies above it, so this is what keeps a Hough line through a
        # row of type from passing as a blank -- and what trims a blank where
        # its own label ("Name:") runs into it.
        if ink[yi - 9:yi - 5, x].any():
            continue
        on[k] = True
        cy[k] = yi + float((off * col).sum()) / float(col.sum())

    # Longest run of ink, bridging small gaps (a dash of toner missing, a
    # crease) but not the space between a label and its blank.
    best, start, last = (0, 0, 0), None, None
    for k in np.flatnonzero(on):
        if start is None or k - last > 8:
            start = k
        last = k
        if last - start > best[0]:
            best = (last - start, start, last)
    if best[0] < w * 0.03:
        return None
    k0, k1 = best[1], best[2]
    xx = xs[k0:k1 + 1]
    yy = cy[k0:k1 + 1]
    ok = ~np.isnan(yy)
    # A line is solid. Text that slipped past the per-pixel test is not: it
    # lands at ~0.85-0.9 coverage, printed rules at 0.97 and above.
    if ok.mean() < 0.93 or ok.sum() < 10:
        return None
    m, c = np.polyfit(xx[ok], yy[ok], 1)
    resid = np.abs(yy[ok] - (m * xx[ok] + c))
    if np.median(resid) > 1.5:
        return None
    return float(xx[0]), float(xx[-1]), float(m), float(c)


def _dedupe(lines):
    """Drop pieces of a line that were measured twice.

    A slanted line can leave a short Hough piece the merge missed, because its
    endpoints sit at a different height from the long piece's. After
    re-measuring both describe the same ink, so the shorter one goes.
    """
    lines = sorted(lines, key=lambda t: -(t[1] - t[0]))
    keep = []
    for x0, x1, m, c in lines:
        dup = False
        for a0, a1, am, ac in keep:
            lo, hi = max(x0, a0), min(x1, a1)
            if hi <= lo:
                continue
            xm = (lo + hi) / 2.0
            if abs((m * xm + c) - (am * xm + ac)) < 4.0:
                dup = True
                break
        if not dup:
            keep.append((x0, x1, m, c))
    return keep


def answer_lines(lines, tol=0.3):
    """The lines that are answer blanks, by Blake's rule: similar length.

    The reference length is the typical length among the longer lines, so one
    stray short blank cannot drag it down and the title rule of a form cannot
    drag it up. A line within ``tol`` of that length either way is an answer
    line; an underlined word, a "Name: ____" blank or a stray Hough piece
    through a title is not.

    Slope is checked too, against the median of the long lines: perspective
    fans the lines out by a degree or two, but nothing that is really a writing
    line on the same sheet differs by more than a few.
    """
    if not lines:
        return []
    L = np.array([d["length"] for d in lines])
    long_ = L >= 0.5 * L.max()
    ref = float(np.median(L[long_]))
    ang = float(np.median([d["angle"] for d, k in zip(lines, long_) if k]))
    return [d for d in lines
            if (1 - tol) * ref <= d["length"] <= (1 + tol) * ref
            and abs(d["angle"] - ang) <= 4.0]


def y_at(line, x):
    """Height of a line at x, extrapolating past its ends."""
    (x0, y0), (x1, y1) = line["p0"], line["p1"]
    if abs(x1 - x0) < 1e-9:
        return (y0 + y1) / 2.0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def lines_for_box(lines, quad):
    """The printed line(s) a text box is meant to write on.

    People draw a box where the words should go, which is usually *above* the
    blank rather than around it -- the blank is the thing you write on, not
    inside. So this searches the box and a band underneath it, and a little way
    above in case the box was drawn just under its line:

    * lines that cross the inside of the box, all of them (a box drawn over a
      two-line answer should write on both lines, like the page does);
    * otherwise the nearest line just below the box;
    * otherwise the nearest line just above it.

    A line only counts if it runs under a good share of the box -- a box over
    "Name: ____" should not latch onto the "Date: ____" blank beside it.
    ``quad`` is the box's four pixel corners, TL TR BR BL.
    """
    q = np.asarray(quad, float)
    xl, xr = float(q[:, 0].min()), float(q[:, 0].max())
    bw = max(xr - xl, 1.0)
    xc = (xl + xr) / 2.0
    top = (q[0, 1] + q[1, 1]) / 2.0
    bot = (q[2, 1] + q[3, 1]) / 2.0
    bh = max(bot - top, 1.0)

    cands = []
    for d in lines:
        lx0, lx1 = d["p0"][0], d["p1"][0]
        over = min(xr, lx1) - max(xl, lx0)
        if over < 0.35 * min(bw, lx1 - lx0):
            continue
        # judged where the two overlap, so a long slanted line is measured at
        # the box and not at its far end
        xm = (max(xl, lx0) + min(xr, lx1)) / 2.0
        cands.append((d, y_at(d, xm), xm))

    def box_y(x, edge):
        # the box's top or bottom edge at x, which perspective can tilt
        a, b = (q[0], q[1]) if edge == "top" else (q[3], q[2])
        if abs(b[0] - a[0]) < 1e-9:
            return (a[1] + b[1]) / 2.0
        return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])

    inside = [d for d, y, x in cands if box_y(x, "top") <= y <= box_y(x, "bottom")]
    if inside:
        return inside
    reach = max(bh * 1.5, 60.0)
    below = [(y - box_y(x, "bottom"), d) for d, y, x in cands
             if 0 < y - box_y(x, "bottom") <= reach]
    if below:
        return [min(below, key=lambda t: t[0])[1]]
    above = [(box_y(x, "top") - y, d) for d, y, x in cands
             if 0 < box_y(x, "top") - y <= reach * 0.5]
    if above:
        return [min(above, key=lambda t: t[0])[1]]
    return []
