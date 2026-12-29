# Contributing to Slant

First off, thanks for taking the time to contribute to **Slant**! Whether you're reporting a misheard rhyme, hacking on the OpenType `GSUB` compiler, testing on Safari/mobile, or polishing the interactive playground, you're very welcome here.

---

## Quick Dev Setup

```bash
git clone https://github.com/DoppeyFR67/slant.git
cd slant
python -m venv .venv
# Activate your venv, then install build & test dependencies:
pip install fonttools brotli uharfbuzz numpy pillow cmudict wordfreq
```

> Training from scratch also requires PyTorch (`pip install torch`) and a ~16 GB NVIDIA GPU (~45 minutes). Building and testing the font from the included `data/net.npz` requires **no GPU**.

---

## Repository Map

| Directory | Purpose |
| :--- | :--- |
| `compiler/` | OpenType compiler (`build.py`, `fontnet.py`, `otl.py`, `reference.py`) that compiles `data/net.npz` into `GSUB` + `COLR/CPAL` tables |
| `train/` | Teacher/student training, distillation, and table polishing pipeline |
| `data/` | Trained lookup tables (`net.npz`), phoneme labels (`labels.json`), and word alignments (`words.npz`) |
| `dist/` | Ready-to-use built fonts (`Slant.woff2`, `Slant.ttf`), license (`OFL.txt`), and attribution (`CREDITS.txt`) |
| `demo/` | Zero-dependency interactive browser playground (`index.html`) |
| `tests/` | HarfBuzz parity (`check_font.py`), demo dictionary check (`check_demo.py`), browser pixel parity (`check_browsers.py`), and accuracy (`check_accuracy.py`) |

---

## Running Checks Before Opening a PR

```bash
# 1. Verify every demo line against the dictionary
python tests/check_demo.py

# 2. Rebuild font and verify 3,000 random lines match Python letter-for-letter in HarfBuzz
python tests/check_font.py

# 3. (Optional, Windows) Pixel-by-pixel verification across Chrome, Edge, and Firefox
python tests/check_browsers.py
```

---

## Pull Request Tips

- Keep PRs focused on one clear change.
- If you modify `compiler/` or `data/net.npz`, mention whether `dist/Slant.woff2` and `dist/Slant.ttf` were rebuilt.
- For visual or rendering changes, include a screenshot (normal mode + `ss01` X-ray mode if helpful!).
- Respect licensing: font files remain under **SIL Open Font License 1.1** (`OFL.txt`), and `data/words.npz` remains under **CC BY-SA 4.0**.
