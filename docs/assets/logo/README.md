# SpectraReason brand assets

The hexagon contains a Gaussian band and its first and second derivatives, representing a spectral peak.

| File | Description |
|------|-------------|
| `logo_light.svg`, `logo_light.png` | Stacked logo with the hexagon above the blue wordmark; transparent background. |
| `logo_horizontal.svg`, `logo_horizontal.png` | Horizontal logo with the hexagon to the left of the blue wordmark; used at the top of the main README. |
| `icon_dark.svg` | Vector icon: white hexagon and colored curves on a dark rounded tile. |
| `icon_dark_512.png` | 512 × 512 px icon; source image for the repository social preview. |
| `icon_dark_180.png` | 180 × 180 px icon; Apple touch icon for the GitHub Pages site. |
| `icon_dark_64.png` | 64 × 64 px icon. |
| `icon_dark_32.png` | 32 × 32 px icon; PNG favicon fallback for the GitHub Pages site. |
| `favicon.ico` | Browser favicon containing 16, 32, 48 and 64 px images. |
| `make_logo.py` | Script that regenerates these assets. |

## Font

The wordmark uses Lato Bold. Lato is licensed under the [SIL Open Font License 1.1](https://openfontlicense.org/). No font files are included in this repository. The wordmark in the SVG files is converted to vector paths, so viewing the images does not require the font.

## Regenerating

Install Lato Bold on your system and make sure matplotlib can find it. Then run from the repository root:

```bash
python -m pip install numpy matplotlib pillow
cd docs/assets/logo
python make_logo.py
rm icon_dark.png preview.png
```

The script writes its output to the current working directory, overwriting the assets there. It also writes an intermediate full-size `icon_dark.png` and a combined `preview.png`; neither is tracked in the repository. To avoid overwriting the committed assets while testing, run the script using its path from a separate directory.
