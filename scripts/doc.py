"""An editable page of handwriting.

Words stop being pixels burned into a photo and become records with stable
identities and positions in page space. That single change is what makes the
page editable -- dragging, deleting and reflowing are properties of the data
model, not of the rendering format, which is why none of this needs vectors.

Two rules the whole design rests on:

* **Identity is never positional.** ``scripts/boxstore.py`` learned this the
  hard way: when a crop's identity was its index in reading order, deleting one
  box silently re-pointed every later label at the wrong image. Words carry an
  opaque id for life and the cached PNG hangs off the record.

* **Positions are in page space**, ``(line, u)``, never pixels. The sheet can be
  refitted or hand-adjusted underneath a document and every word follows the
  paper. Since one unit of u is one line height, a word's width is
  ``aspect * scale`` on any line, so line breaking never has to know which line
  a word landed on before deciding.

Flow versus pinning
-------------------
Text operations behave like a word processor: delete a word and everything
after it flows back, cascading across line breaks. Dragging a word is not a
text operation -- it pins the word to a spot, and reflow packs around it. That
is the only way to have both "delete a word and the rest moves up" and "drag
two words without disturbing the paragraph", which a word processor cannot
actually do.
"""

import hashlib
import json
import re
import math
import os
import uuid

VERSION = 1

DEFAULTS = {
    "scale": 1.05,
    "space_em": 0.28,
    "tab_em": 0.6,
    "start_line": 0,
    "ink": "pencil",       # pencil | black | blue | red -- see render_page.INKS
    "humanize": 0.35,
}


def new_id():
    return uuid.uuid4().hex[:10]


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------

def new_doc(photo, sheet=None, seed=None):
    return {
        "version": VERSION,
        "photo": photo,
        "seed": int(seed if seed is not None else uuid.uuid4().int % 1_000_000),
        "sheet": sheet.to_json() if sheet is not None else None,
        "style": {"crop": None, "ckpt": "pretrained"},
        "opts": dict(DEFAULTS),
        # Text boxes, in page space. A page whose layout the program cannot
        # read -- a worksheet, a form -- is handled by letting the user say
        # where text goes instead of inferring it.
        "boxes": [],
        "words": [],
    }


def save(path, doc):
    """Atomic replace, so a crash mid-write cannot truncate the document."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)


def load(path):
    with open(path) as fh:
        d = json.load(fh)
    if d.get("version", 1) > VERSION:
        raise ValueError(f"document is version {d['version']}, this build reads {VERSION}")
    return d


def new_word(text, ord_, nl=0, tabs=0):
    return {
        "id": new_id(), "text": text, "ord": int(ord_),
        "nl": int(nl), "tabs": int(tabs),
        "png": None, "aspect": None, "scale": 1.0, "slant": 0.0, "dark": 1.0,
        "box": None,
        "pin": None, "placed": None, "overflow": False, "clipped": False,
        "gen": None,
    }


# ---------------------------------------------------------------------------
# Text <-> words
# ---------------------------------------------------------------------------

def parse_text(text):
    """Text -> [(word, newlines_before, tabs_before)], preserving structure.

    Tabs are counted wherever they appear, not only at the head of a line. An
    indent on a word in the middle of a line is real structure, and reading
    only the leading tabs is half of why one vanished on the round trip
    through the textarea -- the other half being that it was never written out.
    """
    out, pending_nl, pending_tabs = [], 0, 0
    for raw in text.split("\n"):
        if not raw.strip():
            pending_nl += 1
            continue
        for tok in re.findall(r"[^\s]+|[ \t]+", raw):
            if not tok.strip():
                pending_tabs += tok.count("\t")
                continue
            out.append((tok, pending_nl, pending_tabs))
            pending_nl, pending_tabs = 0, 0
        pending_nl, pending_tabs = 1, 0
    return out


def _lcs_pairs(a, b):
    """Indices of a longest common subsequence between two token lists."""
    n, m = len(a), len(b)
    if not n or not m:
        return []
    # rolling DP; documents here are hundreds of words, not millions
    prev = [0] * (m + 1)
    table = [prev]
    for i in range(n):
        cur = [0] * (m + 1)
        ai = a[i]
        for j in range(m):
            cur[j + 1] = prev[j] + 1 if ai == b[j] else max(cur[j], prev[j + 1])
        table.append(cur)
        prev = cur
    out, i, j = [], n, m
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and table[i][j] == table[i - 1][j - 1] + 1:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _regroup(doc):
    """Flowing words first, then each box's words in the order the boxes sit."""
    order = [b["id"] for b in (doc.get("boxes") or [])]
    def key(w):
        b = w.get("box")
        rank = 0 if not b else 1 + (order.index(b) if b in order else len(order))
        return (rank, w["ord"])
    ws = sorted(doc["words"], key=key)
    for k, w in enumerate(ws):
        w["ord"] = k
    doc["words"] = ws


def sync_text(doc, text, box=None):
    """Update the word list from edited text, keeping ids for words that stayed.

    Diffed rather than rebuilt: re-parsing into fresh ids would discard every
    pin and every cached image on each keystroke, so a single typo would
    regenerate the page and move everything the user had positioned by hand.
    """
    allw = sorted(doc["words"], key=lambda w: w["ord"])
    # Each box owns its own run of words, so a diff has to be scoped to that
    # run -- diffing a box's text against the whole page would match words from
    # somewhere else entirely and drag their images and pins across.
    old = [w for w in allw if (w.get("box") or None) == box]
    others = [w for w in allw if (w.get("box") or None) != box]
    tokens = parse_text(text)
    keep = dict(_lcs_pairs([w["text"] for w in old], [t[0] for t in tokens]))

    words, added, removed = [], 0, 0
    for j, (txt, nl, tabs) in enumerate(tokens):
        src = next((old[i] for i, jj in keep.items() if jj == j), None)
        if src is None:
            w = new_word(txt, j, nl, tabs)
            added += 1
        else:
            w = src
            w["ord"], w["nl"], w["tabs"] = j, nl, tabs
        w["box"] = box
        words.append(w)
    removed = len(old) - (len(words) - added)
    for k, w in enumerate(words):
        w["ord"] = k
    doc["words"] = others + words
    _regroup(doc)
    if box is None:
        doc["text"] = text
    else:
        for b in doc.get("boxes") or []:
            if b["id"] == box:
                b["text"] = text
    return {"added": added, "removed": max(0, removed), "total": len(words)}


# ---------------------------------------------------------------------------
# Deterministic per-word variation
# ---------------------------------------------------------------------------

def _unit(seed, key):
    """A stable number in [0,1) from a document seed and a key."""
    h = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2 ** 64


def word_unit(doc, wid, salt):
    return _unit(doc.get("seed", 0), f"{wid}:{salt}")


def humanize_params(h):
    """Map one slider to the four things that actually vary in handwriting.

    Ranges chosen so the top of the slider still reads as a person writing
    quickly rather than as a rendering fault; h**1.3 keeps the low end gentle.
    """
    hh = max(0.0, min(1.0, float(h))) ** 1.3
    return {
        "baseline": 0.02 + 0.06 * hh,   # line heights
        "space_sd": 0.06 + 0.18 * hh,
        "size_sd": 0.01 + 0.05 * hh,
        "slant_sd": 0.5 + 2.5 * hh,     # degrees
    }


BASELINE_FRAC = 0.907   # fallback, for words whose image has not been measured


def ink_baseline(path):
    """Where this word's own baseline sits, as a fraction of its image height.

    One constant for every word left most of them floating: the model puts the
    bottom of the letters anywhere from row 18 to row 31 of its 32, so "sepa"
    and "cumplen" hovered a third of a line above a blank that "pases" sat on.
    The baseline is where the letter bodies stop: a sharp fall in the row-by-row
    ink profile after which little ink is left. The sharpest fall alone is not
    enough -- round letters carry more ink at their top and bottom than their
    middle, so "mejor" and "trabajo" fell hardest halfway down the letters and
    sat six rows too low. Requiring the ink to have mostly run out picks the
    real foot; descenders are thin, so the fall below them is never chosen.
    """
    import numpy as _np
    from PIL import Image as _Image
    g = _np.asarray(_Image.open(path).convert("L"), _np.float32)
    h = g.shape[0]
    prof = _np.clip((200.0 - g) / 150.0, 0, 1).sum(axis=1)
    if prof.max() <= 0:
        return BASELINE_FRAC
    smooth = _np.convolve(prof, [1, 2, 3, 2, 1], "same") / 9.0
    d = _np.diff(smooth)
    deepest = d.min()
    falls = [r for r in range(1, len(d) - 1)
             if d[r] < d[r - 1] and d[r] <= d[r + 1] and d[r] <= 0.6 * deepest]
    ends = [r for r in falls if smooth[r + 1] <= 0.65 * smooth.max()]
    base = (ends[0] if ends else int(_np.argmin(d))) + 1
    return float(min(0.97, max(0.45, base / h)))


def word_quad(doc, sheet, w, o=None):
    """The four image-space corners of a word: top-left, top-right, bottom-right,
    bottom-left.

    This is the single definition of where a word sits on the photo. The
    compositor and the browser view both derive from it, so a preview and an
    export cannot disagree about geometry.

    It returns a quad rather than a point and an angle on purpose. A point and
    an angle can only place a word by translating, rotating and uniformly
    scaling it, which leaves the word flat while the page recedes behind it --
    measured at ~19px of shape error on a typical word, two thirds of an
    x-height, and three times that on a more steeply angled photo. Four corners
    carry the foreshortening and shear as well.
    """
    p = w.get("placed")
    if not p or w.get("overflow"):
        return None
    if o is None:
        o = dict(DEFAULTS)
        o.update(doc.get("opts") or {})
    hp = humanize_params(o["humanize"])

    line, u0 = p["line"], float(p["u"])
    size = 1.0 + (word_unit(doc, w["id"], "size") * 2 - 1) * hp["size_sd"]
    s = o["scale"] * float(w.get("scale", 1.0)) * size     # height, in line units
    wu = (w.get("aspect") or 3.0) * s                      # width, in u units

    # Drift and slant belong in page space. Applied in pixels after mapping they
    # would mean different amounts in different places -- the page runs 72 to 98
    # pixels per unit, so a fixed pixel drift is a third larger at one edge than
    # the other. Slant is a shear rather than a rotation: handwriting leans while
    # its baseline stays on the rule.
    dv = baseline_drift(doc, line, u0 + wu / 2, hp["baseline"]) * s
    slant = ((word_unit(doc, w["id"], "slant") * 2 - 1) * hp["slant_sd"]
             + float(w.get("slant", 0.0)))
    lean = math.tan(math.radians(slant)) * s   # how far the top edge leads the foot

    # A flowing word's line is a line index, which on a worksheet maps to the
    # printed blank it was assigned; a box word's line is already a page v.
    base = float(line) if w.get("box") else sheet.row_v(line)
    bf = float(w.get("base") or BASELINE_FRAC)
    v_top = base + dv - bf * s
    v_bot = base + dv + (1.0 - bf) * s
    corners = [(v_top, u0 + lean), (v_top, u0 + wu + lean),
               (v_bot, u0 + wu), (v_bot, u0)]

    # A box written on a printed line: the layout was done with that line
    # level, and this is the inverse -- turn the word back to the line's own
    # slope about a point on the line, so its baseline lands on the ink. The
    # slope is in page space, so the sheet's perspective still applies on top
    # exactly as it does to every other word.
    tilt = p.get("tilt")
    if tilt:
        pu = float(p.get("pu", u0))
        c = 1.0 / math.sqrt(1.0 + tilt * tilt)
        sn = tilt * c
        corners = [(base + (u - pu) * sn + (v - base) * c,
                    pu + (u - pu) * c - (v - base) * sn) for v, u in corners]
    return [list(sheet.point(v, u)) for v, u in corners]


def quad_ok(quad, img_w, img_h):
    """Reject a quad that a broken ruling fit would produce.

    A photo with no ruled paper in it still yields *a* sheet, and the quads that
    come out of one are inverted, degenerate or enormous. Warping into those
    writes garbage or allocates a huge buffer.

    The tests are deliberately absolute rather than relative to the sheet. An
    earlier version compared the quad's area against an expectation computed
    from ``spacing_px`` on the same sheet that produced the quad, so both sides
    scaled together and the ratio stayed near 1 however broken the fit was --
    the check could never fire.
    """
    if quad is None:
        return False
    pts = [(float(x), float(y)) for x, y in quad]
    if not all(math.isfinite(c) for p in pts for c in p):
        return False

    cross = []
    signed = 0.0
    for k in range(4):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % 4]
        cx, cy = pts[(k + 2) % 4]
        signed += ax * by - bx * ay
        cross.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    if min(cross) <= 0 < max(cross) or max(cross) <= 0:
        return False                       # not convex, or wound inside out
    signed /= 2.0
    if signed <= 0:
        return False                       # flipped: the foot sits above the head
    return 4.0 <= signed <= 0.25 * img_w * img_h


def baseline_drift(doc, line, u, amp):
    """Smooth drift along a line, as a function of position rather than of
    which words happen to be there.

    Real writing wanders off the rule gradually instead of hopping per word, so
    this interpolates value noise in u. Making it a function of u rather than of
    word index also means deleting a word does not change how its neighbours
    sit -- an index-based scheme quietly re-jitters the whole line.
    """
    i0 = math.floor(u)
    t = u - i0
    a = _unit(doc.get("seed", 0), f"drift:{line}:{i0}")
    b = _unit(doc.get("seed", 0), f"drift:{line}:{i0 + 1}")
    s = t * t * (3 - 2 * t)
    return ((a + (b - a) * s) * 2 - 1) * amp


# ---------------------------------------------------------------------------
# Reflow
# ---------------------------------------------------------------------------

def _free_intervals(sheet, blocked, line=None):
    """This line's usable span minus the pinned words sitting on it.

    Asks the sheet per line rather than using one global pair, because a
    hand-placed writing area is a quadrilateral: on a trapezoid every rule
    starts and ends somewhere different.
    """
    u0, u1 = sheet.u_range(line) if line is not None else (sheet.u_left, sheet.u_right)
    out, cur = [], u0
    for a, b in sorted(blocked):
        if a > cur:
            out.append((cur, min(a, u1)))
        cur = max(cur, b)
    if cur < u1:
        out.append((cur, u1))
    return [(a, b) for a, b in out if b - a > 1e-6]


def word_width(w, opts):
    return (w.get("aspect") or 3.0) * opts["scale"] * w.get("scale", 1.0)


def reflow_boxes(doc, sheet=None, opts=None):
    """Lay out each text box's words inside its own rectangle.

    A box is the answer to pages this program cannot read. Rather than infer
    where a worksheet wants writing -- which means understanding its layout, and
    getting it wrong -- the user draws a rectangle on the paper and the text
    wraps inside it. The rectangle lives in page space, so it sits square on the
    sheet and its handwriting recedes with the perspective exactly as text on a
    ruled line does.

    Rows step by the box's own text size rather than by the page's ruling, since
    there is no ruling here to follow.
    """
    o = dict(DEFAULTS)
    o.update(doc.get("opts") or {})
    o.update(opts or {})
    boxes = {b["id"]: b for b in (doc.get("boxes") or [])}
    if not boxes:
        return 0

    grouped = {}
    for w in sorted(doc["words"], key=lambda w: w["ord"]):
        bid = w.get("box")
        if bid in boxes:
            grouped.setdefault(bid, []).append(w)

    over = 0
    for bid, ws in grouped.items():
        b = boxes[bid]
        ob = dict(o)
        ob["scale"] = float(b.get("size") or o["scale"])
        step = ob["scale"]
        space = ob["space_em"] * ob["scale"]
        u0, u1 = sorted((float(b["u0"]), float(b["u1"])))
        v0, v1 = sorted((float(b["v0"]), float(b["v1"])))
        # First baseline one line-height below the top edge, so text starts at
        # the top of the box. A box drawn round a fill-in blank is thinner than
        # a whole line, though, and that put the very first baseline past the
        # bottom edge -- every word overflowed and the box came out empty. In
        # that case the text sits on the box's bottom edge instead, which is
        # exactly where a blank wants to be written on.
        rules = _box_rules(b, sheet, (u0 + u1) / 2.0) if sheet is not None else []
        if rules:
            # Written on the printed line(s) the box was drawn over. Each row is
            # one blank, levelled: its baseline is the blank's height at the
            # box centre and its words are tipped back onto the blank's slope
            # in word_quad. Text that outgrows the blanks carries on below the
            # last one at the box's own line height, on the same slope.
            def row(r):
                if r < len(rules):
                    return rules[r]
                vl, tl, lo, hi = rules[-1]
                return vl + (r - len(rules) + 1) * step, tl, lo, hi
            limit = max(v1, rules[-1][0])
        else:
            def row(r):
                # First baseline one line-height below the top edge, so text
                # starts at the top of the box. A box drawn round a fill-in
                # blank is thinner than a whole line, though, and that put the
                # very first baseline past the bottom edge -- every word
                # overflowed and the box came out empty. In that case the text
                # sits on the box's bottom edge instead, which is exactly where
                # a blank wants to be written on.
                return min(v0 + step, v1) + r * step, 0.0, u0, u1
            limit = v1
        pu = (u0 + u1) / 2.0

        r = 0
        v, tilt, lo, hi = row(r)
        u, first = lo, True
        for w in ws:
            if w["nl"] and not first:
                r += int(w["nl"])
                v, tilt, lo, hi = row(r)
                u = lo
            if w["tabs"]:
                u += int(w["tabs"]) * ob["tab_em"] * ob["scale"]
            first = False
            width = word_width(w, ob)
            if u > lo + 1e-9 and u + width > hi:
                r += 1
                v, tilt, lo, hi = row(r)
                u = lo
            if v > limit + 1e-6:
                w["placed"], w["overflow"] = None, True
                over += 1
                continue
            w["placed"] = {"line": v, "u": u}
            if tilt:
                w["placed"].update({"tilt": tilt, "pu": pu})
            w["overflow"] = False
            w["orphaned"] = False
            u += width + space
    return over


def _box_rules(box, sheet, uc):
    """The printed lines under a box, in page space, top to bottom.

    Stored on the box as pixel endpoints (``box["rules"]``), because pixels do
    not move when the sheet is refitted; converted here against whatever the
    sheet is now. Each comes back as (v at the box centre, slope dv/du, u where
    writing may start, u where it must stop), with the start and stop being
    the blank's own ends clipped to the box -- so a box drawn wider than its
    blank, over the "Name:" label say, still starts writing on the line.
    """
    out = []
    u0, u1 = sorted((float(box["u0"]), float(box["u1"])))
    for (xa, ya), (xb, yb) in box.get("rules") or []:
        ua, va = sheet.uv(float(xa), float(ya))
        ub, vb = sheet.uv(float(xb), float(yb))
        ua, va, ub, vb = float(ua[0]), float(va[0]), float(ub[0]), float(vb[0])
        if abs(ub - ua) < 1e-6:
            continue
        slope = (vb - va) / (ub - ua)
        # Distance along the line in the levelled frame is distance in u over
        # cos -- small, but it keeps the clip on the printed end.
        k = math.sqrt(1.0 + slope * slope)
        lo = max(u0, uc + (min(ua, ub) - uc) * k)
        hi = min(u1, uc + (max(ua, ub) - uc) * k)
        if hi - lo < 0.5:                   # barely overlaps: use the box
            lo, hi = u0, u1
        out.append((va + slope * (uc - ua), slope, lo, hi))
    out.sort(key=lambda t: t[0])
    return out


def reflow(doc, sheet, opts=None):
    """Place every unpinned word, packing around the pinned ones.

    Words that run past the last rule are kept and flagged rather than dropped;
    losing text silently is worse than showing it as overflow.
    """
    o = dict(DEFAULTS)
    o.update(doc.get("opts") or {})
    o.update(opts or {})
    hp = humanize_params(o["humanize"])
    space = o["space_em"] * o["scale"]

    words = [w for w in sorted(doc["words"], key=lambda w: w["ord"])
             if not w.get("box")]
    first_line = sheet.i_first + int(o["start_line"])
    last_line = sheet.i_first + sheet.n_lines - 1

    # pinned words hold their place and become obstacles
    blocked = {}
    for w in words:
        p = w.get("pin")
        if not p:
            continue
        w["placed"] = {"line": int(p["line"]), "u": float(p["u"])}
        w["overflow"] = not (first_line <= p["line"] <= last_line)
        w["orphaned"] = not (sheet.i_first <= p["line"] <= last_line)
        blocked.setdefault(int(p["line"]), []).append(
            (p["u"] - space * 0.5, p["u"] + word_width(w, o) + space * 0.5))

    li = first_line
    spans = _free_intervals(sheet, blocked.get(li, []), li)
    si = 0
    u = spans[0][0] if spans else sheet.u_range(li)[0]
    first = True
    overflow, clipped = [], []

    def next_line(n=1):
        nonlocal li, spans, si, u
        li += n
        spans = _free_intervals(sheet, blocked.get(li, []), li)
        si = 0
        u = spans[0][0] if spans else sheet.u_range(li)[0]

    for w in words:
        if w.get("pin"):
            first = False
            continue
        if w["nl"] and not first:
            next_line(w["nl"])
        if w["tabs"]:
            u += w["tabs"] * o["tab_em"] * o["scale"]

        width = word_width(w, o)
        # find a gap this word fits in, spilling across intervals then lines
        guard = 0
        while li <= last_line and guard < 400:
            guard += 1
            if si < len(spans):
                lo, hi = spans[si]
                if u < lo:
                    u = lo
                if u + width <= hi or (u <= lo + 1e-9 and si == len(spans) - 1
                                       and hi - lo >= width):
                    break
                if u + width <= hi:
                    break
                si += 1
                if si < len(spans):
                    u = spans[si][0]
                    continue
            if si >= len(spans):
                next_line()
                continue
        if li > last_line:
            w["placed"] = None
            w["overflow"] = True
            overflow.append(w["id"])
            first = False
            continue

        lo, hi = spans[si] if si < len(spans) else sheet.u_range(li)
        if width > hi - lo:
            w["clipped"] = True
            clipped.append(w["id"])
        else:
            w["clipped"] = False
        w["placed"] = {"line": int(li), "u": float(u)}
        w["overflow"] = False

        jitter = word_unit(doc, w["id"], "space") * 2 - 1
        u += width + space * (1 + jitter * hp["space_sd"])
        first = False

    return {"placed": sum(1 for w in words if w.get("placed") and not w["overflow"]),
            "total": len(words), "overflow": overflow, "clipped": clipped,
            "lines": (first_line, last_line)}


# ---------------------------------------------------------------------------
# Pinning
# ---------------------------------------------------------------------------

def pin(doc, ids, line, u, sheet=None, opts=None):
    """Pin a selection, keeping the words' spacing relative to each other."""
    o = dict(DEFAULTS)
    o.update(doc.get("opts") or {})
    o.update(opts or {})
    sel = [w for w in sorted(doc["words"], key=lambda w: w["ord"]) if w["id"] in set(ids)]
    if not sel:
        return 0
    group = new_id() if len(sel) > 1 else None
    # Keep the selection's shape. This used to lay every selected word out on
    # one line, so dragging a selection that spanned two lines silently
    # flattened it into one -- the same collapse as the keyboard ops, by a
    # different route. Words carry their own line and offset relative to the
    # one being dragged; only a word with no placement falls back to packing.
    base = sel[0].get("placed") or {}
    base_line, base_u = base.get("line"), base.get("u")
    cur = float(u)
    for w in sel:
        p = w.get("placed") or {}
        if base_line is not None and p.get("line") is not None:
            dl = int(p["line"]) - int(base_line)
            du = float(p.get("u", base_u)) - float(base_u)
            w["pin"] = {"line": int(line) + dl, "u": float(u) + du, "group": group}
        else:
            w["pin"] = {"line": int(line), "u": cur, "group": group}
            cur += word_width(w, o) + o["space_em"] * o["scale"]
    return len(sel)


def place_pins(doc):
    """Apply pins to positions without reflowing anything else.

    Dragging must not disturb the rest of the paragraph -- that is the whole
    point of dragging as opposed to editing text. Reflow is reserved for
    operations that change the text, where a word processor would reflow too.
    """
    n = 0
    for w in doc["words"]:
        p = w.get("pin")
        if p:
            w["placed"] = {"line": int(p["line"]), "u": float(p["u"])}
            w["overflow"] = False
            n += 1
    return n


def unpin(doc, ids):
    n = 0
    wanted = set(ids)
    for w in doc["words"]:
        if w["id"] in wanted and w.get("pin"):
            w["pin"] = None
            n += 1
    return n


def move_pins(doc, ids, dline, du):
    """Nudge already-pinned words; used by drag and by the arrow keys."""
    wanted = set(ids)
    for w in doc["words"]:
        if w["id"] in wanted and w.get("pin"):
            w["pin"]["line"] = int(w["pin"]["line"] + dline)
            w["pin"]["u"] = float(w["pin"]["u"] + du)


# ---------------------------------------------------------------------------
# Word images
# ---------------------------------------------------------------------------

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATE_PY = os.path.join(PROJECT, "scripts", "generate.py")
VENV_PYTHON = os.path.join(PROJECT, ".venv", "bin", "python3")


def word_seed(w):
    """A word's own seed, from its id and how many times it has been re-rolled.

    Derived rather than stored so it cannot drift out of step with the variant
    counter, and independent of neighbours so adding or deleting a word never
    changes how another word looks.
    """
    h = hashlib.blake2b(f"{w['id']}:{w.get('variant', 0)}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") % (2 ** 31)


def _cache_key(w, style, ckpt):
    sig = f"{w['text']}|{word_seed(w)}|{style or ''}|{ckpt or ''}"
    return hashlib.blake2b(sig.encode(), digest_size=10).hexdigest()


def reroll(doc, ids):
    """Ask the generator for a different rendering of these words."""
    wanted = set(ids)
    n = 0
    for w in doc["words"]:
        if w["id"] in wanted:
            w["variant"] = int(w.get("variant", 0)) + 1
            w["png"] = None
            n += 1
    return n


def ensure_words(doc, cache_dir, style=None, ckpt=None, device="mps", log=None):
    """Generate images only for words that do not have one cached.

    The cache is keyed on the word's text, its own seed, the style crop and the
    checkpoint -- so editing one word regenerates exactly that word. Generating
    the whole page instead would re-roll every other word too, because the model
    is stochastic, and the page would visibly change under the user on every
    keystroke.
    """
    import subprocess
    from glob import glob as _glob
    from PIL import Image as _Image

    os.makedirs(cache_dir, exist_ok=True)
    need = []
    for w in doc["words"]:
        key = _cache_key(w, style, ckpt)
        path = os.path.join(cache_dir, key + ".png")
        if os.path.exists(path):
            # A reroll or retext swaps the image under the same record, and the
            # new image has its own baseline, so measure whenever it changes.
            if w.get("png") != path or not w.get("base"):
                w["base"] = ink_baseline(path)
            w["png"] = path
            if not w.get("aspect"):
                iw, ih = _Image.open(path).size
                w["aspect"] = iw / ih
        else:
            need.append((w, path))

    if not need:
        return {"generated": 0, "cached": len(doc["words"])}

    if log:
        log(f"generating {len(need)} new word image(s); "
            f"{len(doc['words']) - len(need)} already cached")

    tmp = os.path.join(cache_dir, f"_tmp_{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp, exist_ok=True)
    cmd = [VENV_PYTHON, GENERATE_PY,
           "--text", " ".join(w["text"] for w, _ in need),
           "--seeds", ",".join(str(word_seed(w)) for w, _ in need),
           "--device", device, "--output-dir", tmp]
    if style:
        cmd += ["--style", style]
    if ckpt:
        cmd += ["--ckpt", ckpt]
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"generate.py failed:\n{res.stderr[-2000:]}")

    pngs = [f for f in sorted(_glob(os.path.join(tmp, "*.png")))
            if not os.path.basename(f).startswith("_")]
    if len(pngs) != len(need):
        raise RuntimeError(f"asked for {len(need)} word images, got {len(pngs)} -- "
                           "a word was probably dropped by alphabet filtering")

    for (w, dest), src in zip(need, pngs):
        os.replace(src, dest)
        w["png"] = dest
        iw, ih = _Image.open(dest).size
        w["aspect"] = iw / ih
        w["base"] = ink_baseline(dest)
        w["gen"] = {"style": style, "ckpt": ckpt, "seed": word_seed(w)}
    for junk in _glob(os.path.join(tmp, "*")):
        os.remove(junk)
    os.rmdir(tmp)
    return {"generated": len(need), "cached": len(doc["words"]) - len(need)}
