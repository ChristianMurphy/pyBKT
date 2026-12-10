"""Generate the binary takes on the "halftone latent" logo direction.

The first halftone sketch drew the latent state as dots that grow toward the
center, which reads as a continuous activation. BKT's hidden state is binary:
a skill is unlearned or learned, and it steps from one to the other. Here
every circle is one skill, hollow while unlearned and filled once learned.

Run with ``python docs/logo/halftone-binary/build.py``, then ``render.sh`` to
refresh ``sheet.png``.
"""

import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

BLUE = "#002676"  # Berkeley Blue
GOLD = "#FDB515"  # California Gold
WHITE = "#FFFFFF"
PAPER = "#F6F2E9"
GREY = "#5B6472"

# Marks are drawn in a 200x200 box. "light" is for light backgrounds,
# "dark" for Berkeley Blue or dark-mode backgrounds.
INK = {"light": BLUE, "dark": PAPER}


def dot(x, y, r, learned, theme, stroke=None):
    """One skill: a gold disc when learned, a hollow ring when not."""
    if learned:
        return f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{GOLD}"/>'
    stroke = stroke or round(r * 0.34, 1)
    return (
        f'<circle cx="{x:g}" cy="{y:g}" r="{r - stroke / 2:g}" fill="none" '
        f'stroke="{INK[theme]}" stroke-width="{stroke:g}"/>'
    )


def disc_lattice(n=9, pitch=19, radius=82):
    """Row, column and position of each lattice point inside a disc."""
    start = 100 - pitch * (n - 1) / 2
    for row in range(n):
        for col in range(n):
            x, y = start + col * pitch, start + row * pitch
            if math.hypot(x - 100, y - 100) <= radius:
                yield row, col, x, y


def original(theme="light"):
    # The first sketch, kept for comparison: dot size grows toward the center.
    dots = []
    for _, _, x, y in disc_lattice(13, 13, 82):
        d = math.hypot(x - 100, y - 100)
        if d < 46:
            rad = min(6.3, 2.4 + (46 - d) / 7)
            dots.append(f'<circle cx="{x:g}" cy="{y:g}" r="{rad:.1f}" fill="{GOLD}"/>')
        else:
            dots.append(f'<circle cx="{x:g}" cy="{y:g}" r="2" fill="{INK[theme]}"/>')
    return "\n".join(dots)


def binary_halftone(theme="light"):
    # Same disc of dots, but every dot is the same size and is either hollow
    # or filled. The latent disc is still there, with a hard edge.
    return "\n".join(
        dot(x, y, 6.6, math.hypot(x - 100, y - 100) < 44, theme)
        for _, _, x, y in disc_lattice()
    )


# Column at which each row's skill becomes learned (9 means not yet).
FRONT = [5, 3, 6, 2, 5, 1, 9, 4, 3]


def learning_front(theme="light"):
    # Each row is a skill, read left to right as practice. A row flips from
    # hollow to filled at its own moment and never flips back.
    return "\n".join(
        dot(x, y, 6.6, col >= FRONT[row], theme) for row, col, x, y in disc_lattice()
    )


def staircase(theme="light", n=4):
    # A square of skills where each row is learned one step later than the
    # row below. The filled dots draw the step itself.
    pitch = 160 / n
    r = pitch * 0.36
    out = []
    for row in range(n):
        for col in range(n):
            x, y = 20 + pitch * (col + 0.5), 20 + pitch * (row + 0.5)
            out.append(dot(x, y, r, col >= n - 1 - row, theme))
    return "\n".join(out)


def step(theme="light"):
    # One skill over four attempts. At each attempt there are two possible
    # states, drawn as small dots; the one the learner is in is drawn large.
    # Two attempts unlearned, then the jump, then two learned.
    out = []
    for i, x in enumerate((34, 78, 122, 166)):
        learned = i >= 2
        out.append(dot(x, 72 if learned else 128, 18, learned, theme, stroke=5.5))
        out.append(
            f'<circle cx="{x}" cy="{128 if learned else 72}" r="4.5" '
            f'fill="{INK[theme]}"/>'
        )
    return "\n".join(out)


def stepped_disc(theme="light"):
    # A single skill. The ring is what can be seen from outside; inside, the
    # state is a step from low to high.
    return "\n".join(
        [
            '<clipPath id="inside"><circle cx="100" cy="100" r="60"/></clipPath>',
            f'<path d="M30 136 H92 V80 H170 V170 H30 Z" fill="{GOLD}" '
            'clip-path="url(#inside)"/>',
            f'<circle cx="100" cy="100" r="73" fill="none" stroke="{INK[theme]}" '
            'stroke-width="10"/>',
        ]
    )


def two_layers(theme="light", n=3):
    # Two printing plates slightly out of register. The rings are the
    # observable layer; the gold layer underneath is the hidden state.
    pitch, shift = 160 / n, 10
    r = pitch * 0.34
    gold, rings = [], []
    for row in range(n):
        for col in range(n):
            x = 20 + pitch * (col + 0.5) - shift / 2
            y = 20 + pitch * (row + 0.5) - shift / 2
            if col >= n - 1 - row:
                gold.append(
                    f'<circle cx="{x + shift:g}" cy="{y + shift:g}" r="{r:g}" '
                    f'fill="{GOLD}"/>'
                )
            rings.append(dot(x, y, r, False, theme, stroke=4.6))
    return "\n".join(gold + rings)


CONCEPTS = {
    "binary-halftone": (
        "1 · Binary halftone",
        "Same disc, but each dot is one skill: hollow or filled.",
        binary_halftone,
    ),
    "learning-front": (
        "2 · Learning front",
        "Rows are skills, left to right is practice. Each flips once.",
        learning_front,
    ),
    "staircase": (
        "3 · Staircase",
        "Each row is learned one step later. The fill draws the step.",
        staircase,
    ),
    "step": (
        "4 · Step",
        "One skill, four attempts, two possible states. Then the jump.",
        step,
    ),
    "stepped-disc": (
        "5 · Stepped disc",
        "One skill. A ring outside, a step function inside.",
        stepped_disc,
    ),
    "two-layers": (
        "6 · Two layers",
        "Rings are what you observe; the gold plate under them is hidden.",
        two_layers,
    ),
}


# Round two: variations on the binary halftone, and other ways to draw the
# single step that the stepped disc shows.


def coarse_halftone(theme="light"):
    # Fewer, larger dots so the hollow and filled states survive at 16px.
    return "\n".join(
        dot(x, y, 8.8, math.hypot(x - 100, y - 100) < 52, theme)
        for _, _, x, y in disc_lattice(7, 25, 80)
    )


def hex_halftone(theme="light"):
    # Dots packed in a honeycomb, which is how a real halftone screen sits.
    pitch, out = 19, []
    for j in range(-5, 6):
        for i in range(-5, 6):
            x = 100 + pitch * (i + (0.5 if j % 2 else 0))
            y = 100 + pitch * j * math.sqrt(3) / 2
            d = math.hypot(x - 100, y - 100)
            if d <= 84:
                out.append(dot(x, y, 6.6, d < 44, theme))
    return "\n".join(out)


def under_step(row, col, n):
    # True for lattice points under a step that rises just left of center.
    return row >= (n * 2 // 3 if col < n // 2 else n // 3)


def halftone_step(theme="light"):
    # The disc of dots, filled under a step function instead of in a blob.
    return "\n".join(
        dot(x, y, 6.6, under_step(row, col, 9), theme)
        for row, col, x, y in disc_lattice()
    )


def guess_and_slip(theme="light"):
    # The binary halftone with two dots out of place: one hollow inside the
    # learned disc (a slip) and one filled outside it (a guess).
    out = []
    for row, col, x, y in disc_lattice():
        learned = math.hypot(x - 100, y - 100) < 44
        if (row, col) in ((3, 5), (6, 1)):
            learned = not learned
        out.append(dot(x, y, 6.6, learned, theme))
    return "\n".join(out)


def ringed_step(theme="light"):
    # The stepped disc with its fill broken back into dots.
    out = [
        f'<circle cx="100" cy="100" r="80" fill="none" stroke="{INK[theme]}" '
        'stroke-width="8"/>'
    ]
    out += [
        dot(x, y, 7.2, under_step(row, col, 6), theme)
        for row, col, x, y in disc_lattice(6, 21, 62)
    ]
    return "\n".join(out)


def split_disc(theme="light"):
    # One circle cut down the middle. The left half is hollow and sits low;
    # the right half is filled and sits a step higher.
    return "\n".join(
        [
            f'<path d="M95 60.5 A55.5 55.5 0 0 0 95 171.5 Z" fill="none" '
            f'stroke="{INK[theme]}" stroke-width="9" stroke-linejoin="round"/>',
            f'<path d="M105 24 A60 60 0 0 1 105 144 Z" fill="{GOLD}"/>',
        ]
    )


def two_states(theme="light"):
    # The whole model in two circles: unlearned, hollow and low; learned,
    # filled and a step up. They overlap where the transition happens.
    return "\n".join(
        [
            f'<circle cx="126" cy="76" r="48" fill="{GOLD}"/>',
            f'<circle cx="74" cy="124" r="43" fill="none" stroke="{INK[theme]}" '
            'stroke-width="10"/>',
        ]
    )


def threshold_disc(theme="light"):
    # A ring that is hollow on the left and solid on the right, with the
    # boundary drawn as a step rather than a straight cut.
    return "\n".join(
        [
            '<clipPath id="inside"><circle cx="100" cy="100" r="78"/></clipPath>',
            f'<path d="M92 0 V118 H60 V200 H200 V0 Z" fill="{GOLD}" '
            'clip-path="url(#inside)"/>',
            f'<circle cx="100" cy="100" r="73.5" fill="none" stroke="{INK[theme]}" '
            'stroke-width="9"/>',
        ]
    )


ROUND_TWO = {
    "coarse-halftone": (
        "1a · Coarse halftone",
        "Fewer, larger dots, so both states survive at 16px.",
        coarse_halftone,
    ),
    "hex-halftone": (
        "1b · Honeycomb halftone",
        "Dots packed the way a real halftone screen is.",
        hex_halftone,
    ),
    "guess-and-slip": (
        "1c · Guess and slip",
        "Two dots out of place: one slip inside, one guess outside.",
        guess_and_slip,
    ),
    "halftone-step": (
        "1d · Halftone step",
        "The same disc, filled under a step instead of in a blob.",
        halftone_step,
    ),
    "ringed-step": (
        "5a · Ringed step",
        "The stepped disc with its fill broken back into dots.",
        ringed_step,
    ),
    "threshold-disc": (
        "5b · Threshold disc",
        "One ring, hollow then solid, with a stepped boundary.",
        threshold_disc,
    ),
    "split-disc": (
        "5c · Split disc",
        "One circle cut in two: hollow and low, filled and a step up.",
        split_disc,
    ),
    "two-states": (
        "5d · Two states",
        "Unlearned and learned as two circles, one a step above.",
        two_states,
    ),
}


def svg(body, width, height, view=None):
    view = view or f"0 0 {width} {height}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="{view}">\n{body}\n</svg>\n'
    )


def place(body, x, y, size, prefix):
    # Nested marks share one document, so ids have to be unique per copy.
    body = body.replace('id="inside"', f'id="{prefix}"').replace(
        "url(#inside)", f"url(#{prefix})"
    )
    return (
        f'<svg x="{x}" y="{y}" width="{size}" height="{size}" '
        f'viewBox="0 0 200 200">{body}</svg>'
    )


def sheet(reference, concepts, heading, notes):
    """Contact sheet: each concept on white and blue, then at small sizes."""
    font = 'font-family="Inter, Helvetica, Arial, sans-serif"'
    cols, card_w, card_h, pad = 3, 500, 400, 40
    cards = [reference] + list(concepts.items())
    # The reference sits alone on the top row.
    parts = []
    positions = [(0, 0)] + [(i % cols, 1 + i // cols) for i in range(len(concepts))]
    rows = 1 + math.ceil(len(concepts) / cols)
    width, height = pad * 2 + cols * card_w, pad * 2 + rows * card_h
    parts.append(f'<rect width="{width}" height="{height}" fill="#EEF1F5"/>')
    parts.append(
        f'<text x="{pad + card_w + 10}" y="{pad + 150}" {font} font-size="30" '
        f'font-weight="700" fill="{BLUE}">{heading}</text>'
    )
    for i, line in enumerate(notes):
        parts.append(
            f'<text x="{pad + card_w + 10}" y="{pad + 196 + i * 28}" {font} '
            f'font-size="19" fill="{GREY}">{line}</text>'
        )
    for (key, (title, blurb, draw)), (cx, cy) in zip(cards, positions):
        x, y = pad + cx * card_w, pad + cy * card_h
        tile = 200
        parts.append(
            f'<rect x="{x + 10}" y="{y + 10}" width="{tile}" height="{tile}" '
            f'rx="6" fill="{WHITE}"/>'
        )
        parts.append(place(draw("light"), x + 10, y + 10, tile, f"{key}-l"))
        parts.append(
            f'<rect x="{x + 20 + tile}" y="{y + 10}" width="{tile}" height="{tile}" '
            f'rx="6" fill="{BLUE}"/>'
        )
        parts.append(place(draw("dark"), x + 20 + tile, y + 10, tile, f"{key}-d"))
        # Small sizes, on white and on blue: 48, 32 and 16 pixels.
        sx = x + 10
        for theme, ground in (("light", WHITE), ("dark", BLUE)):
            for size in (48, 32, 16):
                top = y + 226 + (48 - size) / 2
                parts.append(
                    f'<rect x="{sx}" y="{top}" width="{size}" height="{size}" '
                    f'rx="3" fill="{ground}"/>'
                )
                parts.append(place(draw(theme), sx, top, size, f"{key}-{theme}-{size}"))
                sx += size + 12
            sx += 20
        parts.append(
            f'<text x="{x + 10}" y="{y + 318}" {font} font-size="21" '
            f'font-weight="700" fill="{BLUE}">{title}</text>'
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 346}" {font} font-size="15.5" '
            f'fill="{GREY}">{blurb}</text>'
        )
    return svg("\n".join(parts), width, height)


def main():
    for key, (_, _, draw) in {**CONCEPTS, **ROUND_TWO}.items():
        for theme, suffix in (("light", ""), ("dark", "-dark")):
            path = os.path.join(HERE, f"{key}{suffix}.svg")
            with open(path, "w") as out:
                out.write(svg(draw(theme), 512, 512, "0 0 200 200"))
    first = ("original", ("0 · First sketch", "Dot size grows toward the center.", original))
    sheets = {
        "sheet.svg": sheet(
            first,
            CONCEPTS,
            "Halftone latent, made binary",
            [
                "The hidden state in BKT is not a gradient. A skill is unlearned or",
                "learned, and it steps from one to the other. In each take below a",
                "circle is one skill: hollow while unlearned, filled once learned.",
            ],
        ),
        "sheet-2.svg": sheet(
            ("binary-halftone", CONCEPTS["binary-halftone"]),
            ROUND_TWO,
            "Round two: binary halftone and the step",
            [
                "1a to 1d stay with the binary halftone and vary its grid and fill.",
                "5a to 5d are other ways to draw what the stepped disc shows:",
                "one hidden state that jumps from unlearned to learned.",
            ],
        ),
    }
    for name, text in sheets.items():
        with open(os.path.join(HERE, name), "w") as out:
            out.write(text)


if __name__ == "__main__":
    main()
