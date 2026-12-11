# pyBKT logo

![Every form of the logo, and the palette](png/overview.png)

The logo is a disc of small blue dots that resolve into a gold core, with eight dots left out. This folder has the SVG files, PNG exports, the palette and the script that generates them.

It was designed with Claude for [CAHLR/pyBKT#104](https://github.com/CAHLR/pyBKT/issues/104). The wordmark typeface (Inter Bold) is a placeholder.

## What it means

- **Many answers resolve into one state.** The mark borrows halftone printing, where a picture appears only when you see all the dots together. Each dot is one observed response. The gold core is the knowledge state BKT infers from them.
- **The dots grow toward the center.** Field dots are small and even. Core dots get larger toward the middle, the way belief gets stronger as evidence accumulates.
- **"bkt" is written in braille.** Three braille cells sit in the middle rows: b (dots 1 and 2), k (dots 1 and 3) and t (dots 2, 3, 4 and 5).
- **The letters are holes.** The eight raised dots are left out, not drawn. The name is present only as an absence you infer from what surrounds it, which is how BKT treats knowledge: never observed, only inferred.
- **The holes are binary.** A braille position is raised or flat; here it is a gap or a dot. BKT's hidden variable also has two states, unlearned or learned.
- **Berkeley's colors.** Berkeley Blue and California Gold, for the lab the library comes from. Python's logo is also blue and yellow, so the mark sits well in that ecosystem without borrowing its shape.

The braille is decorative. It is not tactile, and the holes show the letters in negative, so give the image normal alt text ("pyBKT logo") wherever it is used.

## Files

Each form comes in four variants. No suffix is for white and light backgrounds, `-dark` is for Berkeley Blue and dark backgrounds, and `-black` and `-white` are single-ink versions.

| Form | Files | Use it for |
| --- | --- | --- |
| Mark | `pybkt-mark*.svg` | The symbol alone, at 48px and larger |
| Small mark | `pybkt-mark-small*.svg` | 16 to 32px: favicons, nav bars, slide footers |
| Horizontal logo | `pybkt-logo-horizontal*.svg` | README header, website header, title slides |
| Stacked logo | `pybkt-logo-stacked*.svg` | Posters, stickers, square spaces that need the name |
| Avatar | `pybkt-avatar.svg` | GitHub organization, PyPI, app icons |
| Favicon | `favicon.svg`, `favicon.ico` | Websites. The SVG follows the browser's light or dark mode |
| Social preview | `social-preview.svg` | The repository's social preview image (1280x640) |

PNG exports of all of these are in [`png/`](png), with transparent backgrounds where the SVG has one.

The small mark is a separate drawing, not a scaled-down copy. It has 8 dots across where the full mark has 10, fills its box edge to edge and drops the size gradient: blue dots on the top and bottom rows, full-size gold dots between, and the same eight dots left out.

## Palette

| Name | Hex | Role |
| --- | --- | --- |
| Berkeley Blue | `#002676` | Field dots and wordmark on light; background on dark |
| California Gold | `#FDB515` | Core dots |
| Paper | `#F6F2E9` | Field dots on dark backgrounds |
| Black | `#111111` | Single-ink version on light |
| White | `#FFFFFF` | Single-ink version and wordmark on dark |

The same values are in [`tokens.css`](tokens.css) as CSS custom properties and in [`tokens.json`](tokens.json). Blue and gold are [Berkeley's brand colors](https://brand.berkeley.edu/visual-identity/color/).

## Using it

- **Backgrounds.** Use the default variant on white or light backgrounds and `-dark` on Berkeley Blue or dark ones. On photos or other colors, use `-black` or `-white`.
- **Clear space.** Keep a margin of one dot spacing (a tenth of the mark's width) clear around the logo. The mark and logo SVG files already include it; the small mark does not, so it can fill a favicon.
- **Minimum size.** Use the full mark at 48px or larger and the small mark below that, down to 16px.
- **Color.** Do not recolor the dots or swap blue and gold. Where color is not available, use the single-ink versions.
- **Shape.** Do not stretch, rotate, outline or add effects. Do not fill in the missing dots: they are the name.

## Regenerating

```bash
python docs/logo/build.py
```

```bash
CHROME=/path/to/chrome docs/logo/render.sh
```

`build.py` writes the SVG and token files and has no dependencies. `render.sh` refreshes the PNG and ICO exports and needs Chromium and ImageMagick.

## Exploration

[`halftone-binary/`](halftone-binary) holds the sketches that led here, including the directions that were set aside. The final mark is "H2" from round eleven.
