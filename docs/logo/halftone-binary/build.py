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


# Round three: the halftone in the shape of Python's two-snakes logo. Each
# cell is the snake it falls in (b for the top one, y for the bottom one) and
# how much of the cell that snake covers, from 1 to 9. The grid was sampled
# from the official logo. That logo is a trademark of the Python Software
# Foundation, so these are for discussion and would need the PSF's permission
# to use.
SNAKES = [
    "..........b5b7b8b8b8b7b4..........",
    "........b4b6b4b9b9b9b9b9b3........",
    "........b5b6b3b9b9b9b9b9b5........",
    "........b4b8b8b8b8b9b9b9b5........",
    "..b2b5b6b6b6b6b6b7b9b9b9b5y5y6y3..",
    "b2b9b9b9b9b9b9b9b9b9b9b9b5y8y9y9y2",
    "b6b9b9b9b9b9b9b9b9b9b9b9b4y9y9y9y5",
    "b8b9b9b9b9b9b9b9b9b9b9b8y4y9y9y9y7",
    "b8b9b9b9b8b4y2y2y2y2y3y5y9y9y9y9y8",
    "b8b9b9b9b3y8y9y9y9y9y9y9y9y9y9y9y7",
    "b6b9b9b8y5y9y9y9y9y9y9y9y9y9y9y9y5",
    "b2b9b9b8y5y9y9y9y9y9y9y9y9y9y9y9y2",
    "..b3b5b4y5y9y9y9y7y5y5y5y5y5y5y3..",
    "........y5y9y9y9y8y8y8y8y4........",
    "........y5y9y9y9y9y9y2y6y5........",
    "........y3y9y9y9y9y9y4y7y3........",
    "..........y3y6y8y9y8y6y2..........",
]


def snake_cells():
    """Position, snake and coverage (0 to 1) of every cell in the grid."""
    for row, line in enumerate(SNAKES):
        for col in range(17):
            kind, cover = line[2 * col], line[2 * col + 1]
            x, y = 20 + col * 10, 20 + row * 10
            yield x, y, kind, (0 if kind == "." else int(cover) / 9)


def python_halftone(theme="light", field=False):
    # The first sketch's graded dots, in the outline of the two snakes.
    out = []
    for x, y, kind, cover in snake_cells():
        if kind == ".":
            if field and math.hypot(x - 100, y - 100) < 96:
                out.append(f'<circle cx="{x}" cy="{y}" r="1.2" fill="{INK[theme]}"/>')
            continue
        fill = INK[theme] if kind == "b" else GOLD
        out.append(f'<circle cx="{x}" cy="{y}" r="{1 + 3.6 * cover:.1f}" fill="{fill}"/>')
    return "\n".join(out)


def python_field(theme="light"):
    # The same, sitting in a disc of small dots like the first sketch.
    return python_halftone(theme, field=True)


def python_binary(theme="light"):
    # Every dot the same size, on or off.
    return "\n".join(
        f'<circle cx="{x}" cy="{y}" r="4.2" fill="{INK[theme] if kind == "b" else GOLD}"/>'
        for x, y, kind, cover in snake_cells()
        if cover > 0.45
    )


def python_states(theme="light"):
    # The two snakes as the two hidden states: the top one hollow
    # (unlearned), the bottom one filled (learned).
    return "\n".join(
        dot(x, y, 4.2, kind == "y", theme, stroke=1.7)
        for x, y, kind, cover in snake_cells()
        if cover > 0.45
    )


ROUND_THREE = {
    "python-halftone": (
        "P1 · Python halftone",
        "The first sketch's graded dots in the two-snakes outline.",
        python_halftone,
    ),
    "python-field": (
        "P2 · Python in a field",
        "The same, inside a disc of small dots like the first sketch.",
        python_field,
    ),
    "python-binary": (
        "P3 · Python binary",
        "Every dot the same size, on or off.",
        python_binary,
    ),
    "python-states": (
        "P4 · Python two states",
        "Top snake hollow (unlearned), bottom snake filled (learned).",
        python_states,
    ),
}


# Round four: one skill, drawn as a step function. No field of dots, so the
# mark is only about a single hidden state that jumps once.


def line(d, theme, width=12, color=None):
    return (
        f'<path d="{d}" fill="none" stroke="{color or INK[theme]}" '
        f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def jump(theme="light"):
    # How a textbook draws a jump: the lower level ends in an open circle,
    # the upper level starts with a closed one.
    return "\n".join(
        [
            line("M26 136 H80", theme),
            dot(100, 136, 15, False, theme, stroke=7),
            dot(100, 64, 15, True, theme),
            line("M120 64 H174", theme),
        ]
    )


def step_line(theme="light"):
    # The step as one stroke, starting hollow and ending filled.
    return "\n".join(
        [
            line("M52 140 H100 V60 H148", theme),
            dot(32, 140, 15, False, theme, stroke=7),
            dot(168, 60, 15, True, theme),
        ]
    )


def belief_and_state(theme="light"):
    # The gold step is the hidden state. The thin curve is what the model
    # believes from the answers, closing in on it.
    pts = " L".join(
        f"{x} {150 - 100 / (1 + math.exp(-(x - 100) / 15)):.1f}" for x in range(24, 177, 4)
    )
    return "\n".join(
        [line("M24 150 H100 V50 H176", theme, 15, GOLD), line("M" + pts, theme, 6)]
    )


def step_block(theme="light"):
    # A solid tile split by the step: unlearned above, learned below.
    return "\n".join(
        [
            '<clipPath id="inside"><rect x="20" y="20" width="160" height="160" '
            'rx="30"/></clipPath>',
            f'<rect x="20" y="20" width="160" height="160" rx="30" fill="{INK[theme]}"/>',
            f'<path d="M0 128 H96 V72 H200 V200 H0 Z" fill="{GOLD}" '
            'clip-path="url(#inside)"/>',
        ]
    )


def two_bars(theme="light"):
    # Two levels as two bars: a short outlined one, then a tall filled one.
    return "\n".join(
        [
            f'<rect x="38.5" y="112.5" width="47" height="55" rx="5" fill="none" '
            f'stroke="{INK[theme]}" stroke-width="9"/>',
            f'<rect x="110" y="32" width="56" height="140" rx="6" fill="{GOLD}"/>',
        ]
    )


def zero_one(theme="light"):
    # The two states as binary digits: a hollow 0, then a filled 1 that
    # stands a step taller.
    return "\n".join(
        [
            dot(68, 122, 40, False, theme, stroke=13),
            f'<rect x="126" y="32" width="28" height="130" rx="5" fill="{GOLD}"/>',
        ]
    )


def step_through_disc(theme="light"):
    # The skill is the gold disc; its state is the step running through it.
    return "\n".join(
        [
            f'<circle cx="100" cy="100" r="64" fill="{GOLD}"/>',
            line("M18 128 H100 V72 H182", theme, 13),
        ]
    )


ROUND_FOUR = {
    "jump": (
        "S1 · Jump",
        "Textbook notation: open circle below, closed circle above.",
        jump,
    ),
    "step-line": (
        "S2 · Step line",
        "The step as one stroke, starting hollow and ending filled.",
        step_line,
    ),
    "belief-and-state": (
        "S3 · Belief and state",
        "Gold is the hidden step; the curve is the model's belief.",
        belief_and_state,
    ),
    "step-block": (
        "S4 · Step block",
        "A solid tile split by the step.",
        step_block,
    ),
    "two-bars": (
        "S5 · Two bars",
        "Two levels: a short outlined bar, then a tall filled one.",
        two_bars,
    ),
    "zero-one": (
        "S6 · Zero one",
        "The two states as binary digits, the 1 a step taller.",
        zero_one,
    ),
    "step-through-disc": (
        "S7 · Step through disc",
        "The skill is the disc; its state is the step through it.",
        step_through_disc,
    ),
}


# Round five: belief and state, with no smooth curve. The hidden state makes
# one jump. The model's belief also moves only in jumps, one per answer: up
# after a correct answer, down after a wrong one.
ANSWERS = [0, 1, 0, 0, 1, 1, 0, 1]  # the skill is learned after the fourth
PRIOR, LEARN, GUESS, SLIP = 0.2, 0.2, 0.2, 0.1


def beliefs():
    """P(learned) after each answer, from the standard BKT update."""
    p, out = PRIOR, []
    for correct in ANSWERS:
        if correct:
            p = p * (1 - SLIP) / (p * (1 - SLIP) + (1 - p) * GUESS)
        else:
            p = p * SLIP / (p * SLIP + (1 - p) * (1 - GUESS))
        out.append(p)
        p = p + (1 - p) * LEARN
    return out


LEFT, WIDTH, LOW, HIGH = 24, 19, 150, 50  # plot box inside the 200x200 mark
STATE = f"M{LEFT} {LOW} H100 V{HIGH} H{LEFT + 8 * WIDTH}"


def level(p):
    return round(LOW - (LOW - HIGH) * p, 1)


def belief_stairs(theme="light", width=5):
    # Belief as a thin staircase of its own, drawn over the gold jump.
    d = f"M{LEFT} {level(beliefs()[0])}"
    for i, p in enumerate(beliefs()):
        d += f" V{level(p)} H{LEFT + (i + 1) * WIDTH}"
    return "\n".join([line(STATE, theme, 15, GOLD), line(d, theme, width)])


def belief_treads(theme="light"):
    # Only the flat parts: eight short levels, one per answer, no risers.
    out = [line(STATE, theme, 15, GOLD)]
    for i, p in enumerate(beliefs()):
        x = LEFT + i * WIDTH
        out.append(line(f"M{x + 3.5} {level(p)} H{x + WIDTH - 3.5}", theme, 6))
    return "\n".join(out)


def belief_answers(theme="light"):
    # One dot per answer at the belief it leaves behind: hollow for a wrong
    # answer, solid for a correct one.
    out = [line(STATE, theme, 13, GOLD)]
    for i, (p, correct) in enumerate(zip(beliefs(), ANSWERS)):
        x, y = LEFT + (i + 0.5) * WIDTH, level(p)
        if correct:
            out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{INK[theme]}"/>')
        else:
            out.append(dot(x, y, 7, False, theme, stroke=3.2))
    return "\n".join(out)


def belief_bars(theme="light"):
    # Belief as a column per answer, with the gold jump drawn across them.
    out = []
    for i, p in enumerate(beliefs()):
        x = LEFT + i * WIDTH
        out.append(
            f'<rect x="{x + 3}" y="{level(p)}" width="{WIDTH - 6}" '
            f'height="{LOW + 8 - level(p):.1f}" rx="2" fill="{INK[theme]}"/>'
        )
    out.append(line(STATE, theme, 11, GOLD))
    return "\n".join(out)


def belief_area(theme="light"):
    # The roles swapped: belief is the gold area, the hidden jump is the line.
    d = f"M{LEFT} {LOW + 8}"
    for i, p in enumerate(beliefs()):
        d += f" V{level(p)} H{LEFT + (i + 1) * WIDTH}"
    d += f" V{LOW + 8} Z"
    return "\n".join([f'<path d="{d}" fill="{GOLD}"/>', line(STATE, theme, 9)])


def belief_three(theme="light"):
    # Cut down to three belief levels so it still reads when small.
    d = f"M{LEFT} 132 H74 V96 H126 V66 H{LEFT + 8 * WIDTH}"
    return "\n".join([line(STATE, theme, 18, GOLD), line(d, theme, 8)])


ROUND_FIVE = {
    "belief-stairs": (
        "B1 · Belief stairs",
        "Belief as its own staircase: one small jump per answer.",
        belief_stairs,
    ),
    "belief-treads": (
        "B2 · Belief treads",
        "Only the levels, no risers: eight short treads.",
        belief_treads,
    ),
    "belief-answers": (
        "B3 · Belief answers",
        "A dot per answer: hollow if wrong, solid if correct.",
        belief_answers,
    ),
    "belief-bars": (
        "B4 · Belief bars",
        "Belief as a column per answer, the jump drawn across.",
        belief_bars,
    ),
    "belief-area": (
        "B5 · Belief area",
        "Roles swapped: belief is the gold area, the jump is the line.",
        belief_area,
    ),
    "belief-three": (
        "B6 · Three levels",
        "Cut down to three belief levels to survive small sizes.",
        belief_three,
    ),
}


# Round six: the halftone forming the letters BKT, alone and inside the
# Python shape. The Python versions carry the same trademark caveat as
# round three.
TALL = {
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
}
SHORT = {
    "B": ["110", "101", "110", "101", "110"],
    "K": ["101", "101", "110", "101", "101"],
    "T": ["111", "010", "010", "010", "010"],
}


def letter_cells(font, col0, row0):
    """Map (row, col) on the 17x17 grid to the letter drawn there."""
    cells, col = {}, col0
    for name in "BKT":
        for r, bits in enumerate(font[name]):
            for c, bit in enumerate(bits):
                if bit == "1":
                    cells[(row0 + r, col + c)] = name
        col += len(font[name][0]) + 1
    return cells


def grid17():
    for row in range(17):
        for col in range(17):
            yield row, col, 20 + col * 10, 20 + row * 10


def bkt_halftone(theme="light"):
    # The first sketch, but the gold shape hiding in the dots is "BKT".
    letters, out = letter_cells(TALL, 0, 5), []
    for row, col, x, y in grid17():
        if (row, col) in letters:
            out.append(f'<circle cx="{x}" cy="{y}" r="4.4" fill="{GOLD}"/>')
        elif math.hypot(x - 100, y - 100) < 93:
            out.append(f'<circle cx="{x}" cy="{y}" r="1.4" fill="{INK[theme]}"/>')
    return "\n".join(out)


def bkt_binary(theme="light"):
    # Same, in the hollow and filled language: letters are the learned dots.
    letters, out = letter_cells(TALL, 0, 5), []
    for row, col, x, y in grid17():
        if (row, col) in letters:
            out.append(dot(x, y, 4.3, True, theme))
        elif math.hypot(x - 100, y - 100) < 93:
            out.append(dot(x, y, 3.6, False, theme, stroke=1.4))
    return "\n".join(out)


def bkt_gold_k(theme="light"):
    # Letters only, no field. The K, for knowledge, is the gold one.
    letters = letter_cells(TALL, 0, 5)
    return "\n".join(
        f'<circle cx="{20 + c * 10}" cy="{20 + r * 10}" r="4.4" '
        f'fill="{GOLD if name == "K" else INK[theme]}"/>'
        for (r, c), name in letters.items()
    )


def k_halftone(theme="light"):
    # One letter on the coarse grid: a K of filled dots in a hollow disc.
    out = []
    for row, col, x, y in disc_lattice():
        on = 1 <= row <= 7 and 2 <= col <= 6 and TALL["K"][row - 1][col - 2] == "1"
        out.append(dot(x, y, 6.8, on, theme))
    return "\n".join(out)


def python_bkt(theme="light"):
    # The Python outline as the field of small dots, BKT as the gold shape.
    letters, cover = letter_cells(SHORT, 3, 6), {}
    for i, (x, y, kind, c) in enumerate(snake_cells()):
        cover[divmod(i, 17)] = c
    out = []
    for row, col, x, y in grid17():
        if (row, col) in letters:
            out.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{GOLD}"/>')
        elif cover[(row, col)] > 0.3:
            out.append(f'<circle cx="{x}" cy="{y}" r="1.8" fill="{INK[theme]}"/>')
    return "\n".join(out)


def python_bkt_gaps(theme="light"):
    # The two snakes in solid dots, with BKT left out as gaps.
    letters, out = letter_cells(SHORT, 3, 6), []
    for i, (x, y, kind, c) in enumerate(snake_cells()):
        if c > 0.45 and divmod(i, 17) not in letters:
            fill = INK[theme] if kind == "b" else GOLD
            out.append(f'<circle cx="{x}" cy="{y}" r="4.2" fill="{fill}"/>')
    return "\n".join(out)


ROUND_SIX = {
    "bkt-halftone": (
        "L1 · BKT halftone",
        "The first sketch, with BKT as the gold shape in the dots.",
        bkt_halftone,
    ),
    "bkt-binary": (
        "L2 · BKT binary",
        "Hollow field, filled letters.",
        bkt_binary,
    ),
    "bkt-gold-k": (
        "L3 · Gold K",
        "Letters only. The K, for knowledge, is gold.",
        bkt_gold_k,
    ),
    "k-halftone": (
        "L4 · K halftone",
        "One letter on the coarse grid, filled inside a hollow disc.",
        k_halftone,
    ),
    "python-bkt": (
        "L5 · BKT in Python",
        "The Python outline as the small-dot field, BKT in gold.",
        python_bkt,
    ),
    "python-bkt-gaps": (
        "L6 · BKT cut from Python",
        "The two snakes in solid dots, BKT left out as gaps.",
        python_bkt_gaps,
    ),
}


# Round seven: BKT in braille. A braille cell is two columns of three dots,
# numbered 1 to 3 down the left and 4 to 6 down the right, and each dot is
# either raised or flat, so it is already a hollow-or-filled code.
BRAILLE = {"p": "1234", "y": "13456", "b": "12", "k": "13", "t": "2345"}


def braille(word, x0, y0, pitch, gap):
    """Yield x, y, raised, letter for the six positions of each cell."""
    for i, letter in enumerate(word):
        for n in range(6):
            x = x0 + i * (pitch + gap) + (n // 3) * pitch
            y = y0 + (n % 3) * pitch
            yield x, y, str(n + 1) in BRAILLE[letter], letter


def bkt_cells():
    return braille("bkt", 24, 74, 26, 37)


def braille_binary(theme="light"):
    # Raised dots filled, flat dots hollow.
    return "\n".join(dot(x, y, 10, up, theme, stroke=3.4) for x, y, up, _ in bkt_cells())


def braille_raised(theme="light"):
    # Only the raised dots, as braille is printed. The k is gold.
    return "\n".join(
        f'<circle cx="{x}" cy="{y}" r="10.5" fill="{GOLD if c == "k" else INK[theme]}"/>'
        for x, y, up, c in bkt_cells()
        if up
    )


def braille_two_size(theme="light"):
    # The first sketch's language: raised dots large and gold, flat dots small.
    return "\n".join(
        f'<circle cx="{x}" cy="{y}" r="{11 if up else 3.2}" '
        f'fill="{GOLD if up else INK[theme]}"/>'
        for x, y, up, _ in bkt_cells()
    )


def braille_field(theme="light"):
    # The braille sitting inside the first sketch's disc of small dots.
    cells = {(x, y): up for x, y, up, _ in braille("bkt", 35, 74, 26, 26)}
    out = []
    for i in range(-5, 16):
        for j in range(-6, 9):
            x, y = 35 + 13 * i, 74 + 13 * j
            if (x, y) in cells or math.hypot(x - 100, y - 100) > 88:
                continue
            out.append(f'<circle cx="{x:g}" cy="{y:g}" r="1.5" fill="{INK[theme]}"/>')
    for (x, y), up in cells.items():
        out.append(dot(x, y, 8.5, True, theme) if up else dot(x, y, 6, False, theme, stroke=2))
    return "\n".join(out)


def braille_pybkt(theme="light"):
    # Two lines to fill a square: "py" hollow-and-ink above, "bkt" below.
    out = []
    for x, y, up, _ in braille("py", 55, 26, 25, 40):
        out.append(
            f'<circle cx="{x}" cy="{y}" r="9.5" fill="{INK[theme]}"/>'
            if up
            else dot(x, y, 9.5, False, theme, stroke=3.2)
        )
    for x, y, up, _ in braille("bkt", 22.5, 124, 25, 40):
        out.append(dot(x, y, 9.5, up, theme, stroke=3.2))
    return "\n".join(out)


def braille_tile(theme="light"):
    # A solid tile, like an embossed plate: raised dots gold, flat dots dim.
    ground = INK[theme]
    flat = "#33518F" if theme == "light" else "#D5D2CB"
    out = [f'<rect x="12" y="46" width="176" height="108" rx="20" fill="{ground}"/>']
    for x, y, up, _ in braille("bkt", 32, 76, 24, 32):
        out.append(f'<circle cx="{x}" cy="{y}" r="{9.5 if up else 5}" fill="{GOLD if up else flat}"/>')
    return "\n".join(out)


ROUND_SEVEN = {
    "braille-binary": (
        "R1 · Braille binary",
        "b, k, t as three cells: raised dots filled, flat dots hollow.",
        braille_binary,
    ),
    "braille-raised": (
        "R2 · Raised only",
        "Just the raised dots, as braille is printed. The k is gold.",
        braille_raised,
    ),
    "braille-two-size": (
        "R3 · Two sizes",
        "First-sketch style: raised dots large gold, flat dots small.",
        braille_two_size,
    ),
    "braille-field": (
        "R4 · Braille in a field",
        "The cells inside the first sketch's disc of small dots.",
        braille_field,
    ),
    "braille-pybkt": (
        "R5 · py over bkt",
        "Two lines fill the square: py in blue, bkt in gold.",
        braille_pybkt,
    ),
    "braille-tile": (
        "R6 · Embossed tile",
        "A solid plate: raised dots gold, flat dots dim.",
        braille_tile,
    ),
}


# Round eight: braille in a field, with only two kinds of dot. Every point of
# the disc is either a raised braille dot or it is not; flat positions inside
# a cell are no different from the rest of the field.


def field_points():
    """Lattice points of the disc, flagged where bkt has a raised dot."""
    raised = set()
    for i, letter in enumerate("bkt"):
        for n in BRAILLE[letter]:
            n = int(n) - 1
            raised.add((22 + i * 65 + (n // 3) * 26, 74 + (n % 3) * 26))
    for i in range(-1, 14):
        for j in range(-6, 9):
            x, y = 22 + 13 * i, 74 + 13 * j
            if math.hypot(x - 100, y - 100) <= 88:
                yield x, y, (x, y) in raised


def two_kinds(theme, flat, raised):
    return "\n".join(
        (raised if up else flat)(x, y, theme) for x, y, up in field_points()
    )


def disc(r, color=None):
    return lambda x, y, theme: (
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color or INK[theme]}"/>'
    )


def ring(r, stroke):
    return lambda x, y, theme: dot(x, y, r, False, theme, stroke=stroke)


def field_size_and_color(theme="light"):
    # Small blue or large gold, like the first sketch.
    return two_kinds(theme, disc(1.6), disc(8.5, GOLD))


def field_color_only(theme="light"):
    # Every dot the same size; only the color changes.
    return two_kinds(theme, disc(4.6), disc(4.6, GOLD))


def field_size_only(theme="light"):
    # One color; only the size changes.
    return two_kinds(theme, disc(1.6), disc(8.5))


def field_hollow_filled(theme="light"):
    # Hollow or filled, the binary halftone's language.
    return two_kinds(theme, ring(4.4, 1.5), disc(7, GOLD))


def field_hollow_filled_mono(theme="light"):
    # Hollow or filled in one color and one size.
    return two_kinds(theme, ring(4.8, 1.5), disc(4.8))


def field_plate(theme="light"):
    # A solid gold disc with the raised dots set into it.
    out = [f'<circle cx="100" cy="100" r="96" fill="{GOLD}"/>']
    out += [disc(9.5, BLUE)(x, y, theme) for x, y, up in field_points() if up]
    return "\n".join(out)


ROUND_EIGHT = {
    "field-size-and-color": (
        "F1 · Size and color",
        "Small blue or large gold, like the first sketch.",
        field_size_and_color,
    ),
    "field-color-only": (
        "F2 · Color only",
        "Every dot the same size; raised dots are gold.",
        field_color_only,
    ),
    "field-size-only": (
        "F3 · Size only",
        "One color; raised dots are larger.",
        field_size_only,
    ),
    "field-hollow-filled": (
        "F4 · Hollow or filled",
        "Hollow field, filled gold raised dots.",
        field_hollow_filled,
    ),
    "field-hollow-filled-mono": (
        "F5 · Hollow or filled, one color",
        "Same size and color; only the fill changes.",
        field_hollow_filled_mono,
    ),
    "field-plate": (
        "F6 · Plate",
        "The field as one solid disc, raised dots set into it.",
        field_plate,
    ),
}


# Round nine: back to the first sketch (small blue dots resolving into a gold
# core), with the braille for bkt worked into the core.


def core_points(cols=14, rows=13, pitch=12, radius=82):
    """Lattice points of the disc: x, y, distance from center, raised or not.

    The three braille cells sit on neighboring lattice points in the middle,
    with one empty column between cells.
    """
    c0, r0 = cols // 2 - 4, rows // 2 - 1
    raised = set()
    for i, letter in enumerate("bkt"):
        for n in BRAILLE[letter]:
            n = int(n) - 1
            raised.add((r0 + n % 3, c0 + i * 3 + n // 3))
    for row in range(rows):
        for col in range(cols):
            x = 100 + (col - (cols - 1) / 2) * pitch
            y = 100 + (row - (rows - 1) / 2) * pitch
            d = math.hypot(x - 100, y - 100)
            if d <= radius:
                yield x, y, d, (row, col) in raised


def circle(x, y, r, fill):
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r:.1f}" fill="{fill}"/>'


def graded(d, core=50, top=5.4):
    return min(top, 2.2 + (core - d) / 7)


def core_ink(theme="light"):
    # The original gold core, with the raised dots printed in blue on it.
    out = []
    for x, y, d, up in core_points():
        if up:
            out.append(circle(x, y, 5.4, INK[theme]))
        elif d < 50:
            out.append(circle(x, y, graded(d), GOLD))
        else:
            out.append(circle(x, y, 1.8, INK[theme]))
    return "\n".join(out)


def core_gaps(theme="light"):
    # The original gold core, with the raised dots left out as holes.
    out = []
    for x, y, d, up in core_points():
        if up:
            continue
        out.append(
            circle(x, y, graded(d), GOLD) if d < 50 else circle(x, y, 1.8, INK[theme])
        )
    return "\n".join(out)


def core_swell(theme="light"):
    # The whole core is gold; raised dots are large and the rest stay small,
    # so the letters are what makes the core swell.
    out = []
    for x, y, d, up in core_points():
        if up:
            out.append(circle(x, y, 5.6, GOLD))
        elif d < 50:
            out.append(circle(x, y, 2.4, GOLD))
        else:
            out.append(circle(x, y, 1.8, INK[theme]))
    return "\n".join(out)


def core_gradient(theme="light"):
    # The blue dots carry the halftone gradient; only the raised dots are gold.
    out = []
    for x, y, d, up in core_points():
        if up:
            out.append(circle(x, y, 5.6, GOLD))
        else:
            out.append(circle(x, y, max(1.4, 4.2 - d / 22), INK[theme]))
    return "\n".join(out)


def core_coarse(theme="light"):
    # The swell version on a coarser grid, for small sizes.
    out = []
    for x, y, d, up in core_points(10, 9, 17, 84):
        if up:
            out.append(circle(x, y, 7.8, GOLD))
        elif d < 62:
            out.append(circle(x, y, 3.4, GOLD))
        else:
            out.append(circle(x, y, 2.6, INK[theme]))
    return "\n".join(out)


ROUND_NINE = {
    "core-ink": (
        "C1 · Blue on the core",
        "The original gold core, raised dots printed on it in blue.",
        core_ink,
    ),
    "core-gaps": (
        "C2 · Holes in the core",
        "The original gold core, raised dots left out as holes.",
        core_gaps,
    ),
    "core-swell": (
        "C3 · Swell",
        "All-gold core: raised dots large, the rest small.",
        core_swell,
    ),
    "core-gradient": (
        "C4 · Blue gradient",
        "Blue dots grow toward the center; only raised dots are gold.",
        core_gradient,
    ),
    "core-coarse": (
        "C5 · Coarse swell",
        "C3 on a coarser grid, for small sizes.",
        core_coarse,
    ),
}


# Round ten: a stair pattern inside the first sketch's halftone. Dot size is
# still a gradient, but the gradient either follows a step or moves in steps.


def fine_lattice():
    return disc_lattice(13, 13, 82)


def small(x, y, theme):
    return circle(x, y, 1.9, INK[theme])


def step_gradient(theme="light"):
    # One step. Dots under it are gold and grow with depth below the line.
    out = []
    for _, _, x, y in fine_lattice():
        depth = y - (126 if x < 96 else 74)
        out.append(
            circle(x, y, min(6.2, 2.8 + depth / 11), GOLD) if depth >= 0 else small(x, y, theme)
        )
    return "\n".join(out)


def stairs_gradient(theme="light"):
    # A staircase of four treads, gold below it and growing with depth.
    out = []
    for _, col, x, y in fine_lattice():
        depth = y - (152 - 26 * min(3, col // 3))
        out.append(
            circle(x, y, min(6.2, 2.8 + depth / 11), GOLD) if depth >= 0 else small(x, y, theme)
        )
    return "\n".join(out)


def banded(theme="light"):
    # The gradient itself is the staircase: dot size goes up in four bands.
    sizes = (None, 3.0, 4.5, 6.0)
    out = []
    for _, col, x, y in fine_lattice():
        size = sizes[min(3, col // 3)]
        out.append(circle(x, y, size, GOLD) if size else small(x, y, theme))
    return "\n".join(out)


def terraces(theme="light"):
    # The first sketch's core, but stepped: three flat terraces, no slope.
    out = []
    for _, _, x, y in fine_lattice():
        d = math.hypot(x - 100, y - 100)
        size = 6.0 if d < 20 else 4.5 if d < 40 else 3.0 if d < 58 else None
        out.append(circle(x, y, size, GOLD) if size else small(x, y, theme))
    return "\n".join(out)


def diagonal_front(theme="light"):
    # Each row jumps to gold one column earlier than the row above, then
    # keeps growing: a staircase edge with a gradient behind it.
    out = []
    for row, col, x, y in fine_lattice():
        since = col - (11 - row)
        out.append(
            circle(x, y, min(6.2, 2.8 + since * 0.45), GOLD) if since >= 0 else small(x, y, theme)
        )
    return "\n".join(out)


def step_two_level(theme="light"):
    # One step, no gradient: small blue above the line, large gold below.
    out = []
    for _, _, x, y in fine_lattice():
        under = y >= (126 if x < 96 else 74)
        out.append(circle(x, y, 5.6, GOLD) if under else small(x, y, theme))
    return "\n".join(out)


ROUND_TEN = {
    "step-gradient": (
        "G1 · Step gradient",
        "One step; gold dots grow with depth below it.",
        step_gradient,
    ),
    "step-two-level": (
        "G2 · Step, two levels",
        "The same step with no gradient: small blue or large gold.",
        step_two_level,
    ),
    "stairs-gradient": (
        "G3 · Stairs gradient",
        "Four treads; gold dots grow with depth below them.",
        stairs_gradient,
    ),
    "banded": (
        "G4 · Banded",
        "The gradient is the staircase: size goes up in four bands.",
        banded,
    ),
    "terraces": (
        "G5 · Terraces",
        "The first sketch's core as three flat terraces.",
        terraces,
    ),
    "diagonal-front": (
        "G6 · Diagonal front",
        "Each row turns gold a column earlier, then keeps growing.",
        diagonal_front,
    ),
}


# Round eleven: holes in the core, with fewer and larger dots.


def gaps(theme, cols, rows, pitch, core, radius=84):
    top, tiny = pitch * 0.45, pitch * 0.15
    out = []
    for x, y, d, up in core_points(cols, rows, pitch, radius):
        if up:
            continue
        if d < core:
            out.append(circle(x, y, min(top, tiny * 1.3 + (core - d) * pitch / 84), GOLD))
        else:
            out.append(circle(x, y, tiny, INK[theme]))
    return "\n".join(out)


def gaps_12(theme="light"):
    return gaps(theme, 12, 11, 14, 52)


def gaps_10(theme="light"):
    return gaps(theme, 10, 9, 17, 56)


def gaps_10_wide(theme="light"):
    # Same grid, but the gold core reaches further out.
    return gaps(theme, 10, 9, 17, 72)


def gaps_8(theme="light"):
    # The fewest dots that still fit three cells: the braille spans the mark.
    return gaps(theme, 8, 7, 22, 70, 88)


def gaps_8_gold(theme="light"):
    # No blue field at all: a gold disc of dots with the holes in it.
    return gaps(theme, 8, 7, 22, 200, 88)


ROUND_ELEVEN = {
    "gaps-12": ("H1 · 12 across", "One step coarser than C2.", gaps_12),
    "gaps-10": ("H2 · 10 across", "Larger dots; the holes are easier to see.", gaps_10),
    "gaps-10-wide": (
        "H3 · 10 across, wide core",
        "Same grid, with the gold reaching further out.",
        gaps_10_wide,
    ),
    "gaps-8": (
        "H4 · 8 across",
        "The fewest dots that fit three cells.",
        gaps_8,
    ),
    "gaps-8-gold": (
        "H5 · 8 across, all gold",
        "No blue field: a gold disc of dots with holes.",
        gaps_8_gold,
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


def contexts(key, draw):
    """One mark shown on a paper, in a slide deck and on a website."""
    font = 'font-family="Inter, Helvetica, Arial, sans-serif"'
    serif = 'font-family="Georgia, \'Times New Roman\', serif"'
    n = [0]

    def mark(theme, x, y, size):
        n[0] += 1
        return place(draw(theme), x, y, size, f"{key}-ctx{n[0]}")

    def text(x, y, body, size, fill, weight=400, family=font, anchor="start"):
        return (
            f'<text x="{x}" y="{y}" {family} font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{body}</text>'
        )

    def bars(x, y, widths, gap=13, height=5, fill="#D5DAE2"):
        return "".join(
            f'<rect x="{x}" y="{y + i * gap}" width="{w}" height="{height}" rx="2.5" '
            f'fill="{fill}"/>'
            for i, w in enumerate(widths)
        )

    shadow = 'filter="url(#shadow)"'
    out = [
        '<defs><filter id="shadow" x="-10%" y="-10%" width="120%" height="125%">'
        '<feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#002676" '
        'flood-opacity="0.14"/></filter></defs>',
        '<rect width="1920" height="900" fill="#EEF1F5"/>',
        text(50, 70, "Paper", 22, BLUE, 700),
        text(610, 70, "Slide deck", 22, BLUE, 700),
        text(1250, 70, "Website", 22, BLUE, 700),
    ]

    # Paper: a title page with the mark above the title.
    out += [
        f'<rect x="50" y="100" width="500" height="700" fill="{WHITE}" {shadow}/>',
        mark("light", 255, 140, 90),
        text(300, 276, "pyBKT: An Accessible Python Library", 21, "#111", 700, serif, "middle"),
        text(300, 304, "of Bayesian Knowledge Tracing Models", 21, "#111", 700, serif, "middle"),
        text(300, 340, "First Author, Second Author, Third Author", 13, "#444", 400, serif, "middle"),
        text(300, 360, "University of California, Berkeley", 12, "#666", 400, serif, "middle"),
        text(100, 410, "ABSTRACT", 11, "#111", 700, serif),
        bars(100, 424, [180, 190, 172, 186, 190, 160, 184, 190, 120]),
        text(100, 566, "1. INTRODUCTION", 11, "#111", 700, serif),
        bars(100, 580, [190, 176, 188, 190, 168, 182, 190, 174, 186, 190, 150, 180, 190, 100]),
        bars(310, 424, [190, 182, 190, 170, 186, 190, 178, 190, 184, 164, 190, 188, 172, 190,
                        180, 190, 166, 186, 190, 176, 190, 184, 190, 170, 188, 190, 140]),
    ]

    # Slides: a dark title slide and a light content slide.
    out += [
        f'<rect x="610" y="100" width="580" height="326" fill="{BLUE}" {shadow}/>',
        mark("dark", 650, 168, 190),
        text(870, 256, "pyBKT", 58, WHITE, 700),
        text(872, 292, "Bayesian Knowledge Tracing in Python", 16, "#C9D3E6"),
        f'<rect x="610" y="474" width="580" height="326" fill="{WHITE}" {shadow}/>',
        text(650, 530, "Fitting a model", 26, BLUE, 700),
        f'<rect x="650" y="556" width="290" height="150" rx="8" fill="#F3F5F9"/>',
        bars(670, 578, [150, 220, 190, 120, 240, 170, 200], 17, 7, "#C5CCDA"),
        f'<rect x="970" y="556" width="180" height="150" rx="8" fill="#F3F5F9"/>',
        f'<path d="M990 686 H1040 V600 H1130" fill="none" stroke="{GOLD}" stroke-width="6"/>',
        f'<rect x="610" y="752" width="580" height="48" fill="#F3F5F9"/>',
        mark("light", 646, 760, 32),
        text(686, 782, "pyBKT", 15, BLUE, 700),
        text(1150, 782, "7", 13, GREY, 400, font, "end"),
    ]

    # Website: a browser window with the favicon, nav and hero.
    out += [
        f'<rect x="1250" y="100" width="620" height="700" rx="10" fill="{WHITE}" {shadow}/>',
        '<path d="M1250 146 V110 A10 10 0 0 1 1260 100 H1860 A10 10 0 0 1 1870 110 V146 Z" '
        'fill="#DDE2EA"/>',
        '<circle cx="1272" cy="123" r="5.5" fill="#B9C0CC"/>'
        '<circle cx="1290" cy="123" r="5.5" fill="#B9C0CC"/>'
        '<circle cx="1308" cy="123" r="5.5" fill="#B9C0CC"/>',
        f'<path d="M1330 146 V116 A8 8 0 0 1 1338 108 H1492 A8 8 0 0 1 1500 116 V146 Z" '
        f'fill="{WHITE}"/>',
        mark("light", 1342, 119, 16),
        text(1366, 132, "pyBKT documentation", 12, "#333"),
        f'<rect x="1250" y="146" width="620" height="56" fill="{WHITE}"/>',
        '<rect x="1250" y="201" width="620" height="1" fill="#E3E7EE"/>',
        mark("light", 1276, 158, 32),
        text(1316, 181, "pyBKT", 18, BLUE, 700),
        text(1640, 180, "Docs", 14, GREY),
        text(1700, 180, "Examples", 14, GREY),
        text(1790, 180, "GitHub", 14, GREY),
        f'<rect x="1250" y="202" width="620" height="330" fill="{BLUE}"/>',
        mark("dark", 1480, 226, 160),
        text(1560, 430, "Knowledge tracing in Python", 28, WHITE, 700, font, "middle"),
        '<rect x="1470" y="456" width="180" height="40" rx="6" fill="#0A1E55"/>',
        text(1560, 481, "pip install pyBKT", 14, GOLD, 500,
             'font-family="DejaVu Sans Mono, monospace"', "middle"),
    ]
    for i in range(3):
        x = 1280 + i * 190
        out.append(f'<rect x="{x}" y="560" width="170" height="120" rx="8" fill="#F3F5F9"/>')
        out.append(bars(x + 18, 584, [90, 134, 120, 134, 80], 17, 7, "#C5CCDA"))
    out.append(bars(1280, 712, [560, 520, 560, 380], 17, 7, "#E3E7EE"))
    return svg("\n".join(out), 1920, 900)


def gaps_10_mono(theme="light"):
    # One ink: black on light, white on dark. Only dot size separates the
    # core from the field.
    ink = "#111111" if theme == "light" else WHITE
    return gaps_10(theme).replace(GOLD, ink).replace(INK[theme], ink)


def mono(document):
    """Recolor a whole mockup to black, white and grays."""
    swaps = {
        BLUE: "#111111", GOLD: "#8A8A8A", "#0A1E55": "#000000", "#C9D3E6": "#CFCFCF",
        "#EEF1F5": "#F1F1F1", "#F3F5F9": "#F4F4F4", "#C5CCDA": "#CCCCCC",
        "#D5DAE2": "#D9D9D9", "#DDE2EA": "#E0E0E0", "#E3E7EE": "#E6E6E6",
        "#B9C0CC": "#BFBFBF", GREY: "#666666",
    }
    for old, new in swaps.items():
        document = document.replace(old, new)
    return document


def write_mark(key, draw):
    for theme, suffix in (("light", ""), ("dark", "-dark")):
        with open(os.path.join(HERE, f"{key}{suffix}.svg"), "w") as out:
            out.write(svg(draw(theme), 512, 512, "0 0 200 200"))


def main():
    for key, (_, _, draw) in {**CONCEPTS, **ROUND_TWO, **ROUND_THREE, **ROUND_FOUR, **ROUND_FIVE, **ROUND_SIX, **ROUND_SEVEN, **ROUND_EIGHT, **ROUND_NINE, **ROUND_TEN, **ROUND_ELEVEN}.items():
        write_mark(key, draw)
    write_mark("gaps-10-mono", gaps_10_mono)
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
        "sheet-3.svg": sheet(
            first,
            ROUND_THREE,
            "Round three: halftone in the Python shape",
            [
                "The dots are sampled from Python's two-snakes logo. That logo is",
                "a PSF trademark, so these are for discussion only: using one",
                "would need the Python Software Foundation's permission.",
            ],
        ),
        "sheet-4.svg": sheet(
            ("stepped-disc", CONCEPTS["stepped-disc"]),
            ROUND_FOUR,
            "Round four: one skill as a step function",
            [
                "No field of dots here, so nothing suggests many skills. Each",
                "mark is one hidden state that jumps once, from unlearned",
                "(hollow or low) to learned (filled or high).",
            ],
        ),
        "sheet-5.svg": sheet(
            ("belief-and-state", ROUND_FOUR["belief-and-state"]),
            ROUND_FIVE,
            "Round five: belief and state, all jumps",
            [
                "The hidden state jumps once. Belief has no smooth curve either:",
                "it jumps after every answer, up when correct and down when",
                "wrong. The levels come from real BKT updates for eight answers.",
            ],
        ),
        "sheet-6.svg": sheet(
            first,
            ROUND_SIX,
            "Round six: halftone forming BKT",
            [
                "L1 to L4 hide the letters in the dots. L5 and L6 put them inside",
                "the Python outline, which is a PSF trademark: those two are for",
                "discussion and would need the PSF's permission to use.",
            ],
        ),
        "sheet-7.svg": sheet(
            first,
            ROUND_SEVEN,
            "Round seven: BKT in braille",
            [
                "b is dots 1 and 2, k is dots 1 and 3, t is dots 2, 3, 4 and 5.",
                "Every position in a cell is raised or flat, so braille is",
                "already a hollow-or-filled code, read by touch, not sight.",
            ],
        ),
        "sheet-8.svg": sheet(
            ("braille-field", ROUND_SEVEN["braille-field"]),
            ROUND_EIGHT,
            "Round eight: braille in a field, two kinds of dot",
            [
                "R4 had three kinds of dot: field, flat and raised. Here a dot is",
                "raised or it is not, and flat positions join the field. The cells",
                "also sit further apart so b, k and t read as three letters.",
            ],
        ),
        "sheet-9.svg": sheet(
            first,
            ROUND_NINE,
            "Round nine: the original halftone, with braille",
            [
                "Small blue dots resolving into a gold core, as in the first",
                "sketch. The braille cells for b, k and t sit in the middle of",
                "the core, on the same grid as every other dot.",
            ],
        ),
        "sheet-10.svg": sheet(
            first,
            ROUND_TEN,
            "Round ten: stairs in the halftone",
            [
                "The first sketch's grid and dot sizes, with a stair pattern in",
                "place of the round core. Either the gold follows a step and",
                "grades behind it, or the gradient itself moves in steps.",
            ],
        ),
    }
    sheets["sheet-11.svg"] = sheet(
        ("core-gaps", ROUND_NINE["core-gaps"]),
        ROUND_ELEVEN,
        "Round eleven: holes in the core, fewer dots",
        [
            "C2 is 14 dots across. These cut the grid down so each dot, and",
            "each hole, is larger. The braille needs 8 columns, so 8 across",
            "is the floor.",
        ],
    )
    sheets["contexts-gaps-10-mono.svg"] = mono(contexts("gaps-10-mono", gaps_10_mono))
    sheets["contexts-gaps-10.svg"] = contexts("gaps-10", gaps_10)
    sheets["contexts-core-gaps.svg"] = contexts("core-gaps", core_gaps)
    for name, text in sheets.items():
        with open(os.path.join(HERE, name), "w") as out:
            out.write(text)


if __name__ == "__main__":
    main()
