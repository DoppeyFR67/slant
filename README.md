<div align="center">

<a href="https://doppeyfr67.github.io/slant/">
  <img src="assets/hero-banner.jpg" alt="SLANT — A font that hears rhymes" width="100%" />
</a>

<br/>

<h3>A font that hears rhymes — a tiny neural network compiled directly inside a <code>.woff2</code> file.</h3>

<p>
  <strong>No JavaScript.</strong> &nbsp;·&nbsp; <strong>No word list.</strong> &nbsp;·&nbsp; <strong>Works even on words nobody has ever written down.</strong>
</p>

<!-- Primary Action & Status Badges -->
<p>
  <a href="https://doppeyfr67.github.io/slant/"><img src="https://img.shields.io/badge/🎹_Live_Playground-Try_It_Now-28dcf2?style=for-the-badge&labelColor=141210" alt="Live Playground" /></a>
  <a href="dist/Slant.woff2"><img src="https://img.shields.io/badge/⬇_Download-Slant.woff2_(651_KB)-c0e73f?style=for-the-badge&labelColor=141210" alt="Download Slant.woff2" /></a>
  <a href="https://github.com/DoppeyFR67/slant/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/DoppeyFR67/slant/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=141210&color=4acc5d" alt="CI Status" /></a>
  <a href="https://github.com/DoppeyFR67/slant/stargazers"><img src="https://img.shields.io/github/stars/DoppeyFR67/slant?style=for-the-badge&color=fdde32&labelColor=141210" alt="GitHub Stars" /></a>
  <a href="OFL.txt"><img src="https://img.shields.io/badge/License-SIL_OFL_1.1-b48df4?style=for-the-badge&labelColor=141210" alt="SIL OFL 1.1 License" /></a>
</p>

<!-- Technical Spec Pill Strip -->
<p>
  <img src="https://img.shields.io/badge/JavaScript-0_KB-fe7825?style=flat-square&labelColor=161b22" alt="0 KB JavaScript" />
  <img src="https://img.shields.io/badge/Everyday_Accuracy-99.6%25-28dcf2?style=flat-square&labelColor=161b22" alt="99.6% Everyday Accuracy" />
  <img src="https://img.shields.io/badge/Shaping_Speed-~1.5_ms_/_line-35dcab?style=flat-square&labelColor=161b22" alt="1.5ms Shaping" />
  <img src="https://img.shields.io/badge/HarfBuzz_Parity-3%2C000_/_3%2C000-4acc5d?style=flat-square&labelColor=161b22" alt="3000/3000 Parity" />
  <img src="https://img.shields.io/badge/Browser_Pixels-960_/_960-ef80ed?style=flat-square&labelColor=161b22" alt="960/960 Browser Parity" />
  <img src="https://img.shields.io/badge/OpenType-GSUB_+_COLR/CPAL-68a5ff?style=flat-square&labelColor=161b22" alt="OpenType GSUB + COLR/CPAL" />
</p>

<!-- Quick Jump Bar -->
<p>
  <a href="#-live-showcase">Showcase</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#-reading-slant">Reading Slant</a> &nbsp;•&nbsp;
  <a href="#-how-a-neural-net-fits-in-a-font">How It Works</a> &nbsp;•&nbsp;
  <a href="#-benchmarks">Benchmarks</a> &nbsp;•&nbsp;
  <a href="#-build-test--train">Build &amp; Train</a> &nbsp;•&nbsp;
  <a href="#-limits">Limits</a> &nbsp;•&nbsp;
  <a href="#-credits--license">Credits</a>
</p>

<img src="assets/stickers.svg" alt="Slant Vinyl Stickers: .WOFF2 Neural Net Inside, 0 KB JS, Hears Rhymes, GSUB Net, SLANT 99.6% Acc" width="100%" />

</div>

---

## 🎤 Live Showcase

Type a verse and matching sounds light up in the same colour — just like a rap rhyme-scheme breakdown video. Because a real neural network runs inside the font file itself, Slant predicts pronunciation purely from English spelling, so it even hears rhymes in slang, names, and pure nonsense (*"borogoves"* ↔ *"toves"*, *"outgrabe"* ↔ *"wabe"*).

<div align="center">
  <img src="demo/slant.png" alt="Three lines set in Slant. The rhymes sleeve, believe, weave and breathe are highlighted in the same bright cyan." width="88%" />
  <br/>
  <sub><i>Actual unedited font rendering of <code>Slant.woff2</code> — zero JavaScript, zero CSS spans, just plain text.</i></sub>
</div>

> [!TIP]
> **Try it right in your browser!** Open the [**Live Slant Playground**](https://doppeyfr67.github.io/slant/) (or open [`demo/index.html`](demo/index.html) locally) to type your own bars, toggle **Rhymes Only** (`ss02`), or flip on **X-Ray Mode** (`ss01`) to watch the hidden neurons fire above every letter in real time.

---

## ⚡ Quick Start

Drop `Slant.woff2` into any web page — **3 lines of CSS, zero scripts**:

```css
@font-face {
  font-family: Slant;
  src: url(Slant.woff2) format("woff2");
}

.lyrics   { font-family: Slant, sans-serif; }
.finished { font-feature-settings: "ss02"; }                     /* rhymes only, no underlines */
.x-ray    { font-feature-settings: "ss01"; line-height: 2.5; }   /* reveals the live neurons   */
```

### 📦 Shipped Files & OpenType Modes

<table>
  <tr>
    <th align="left">Artifact / Mode</th>
    <th align="left">Path / CSS</th>
    <th align="left">What It Does</th>
  </tr>
  <tr>
    <td><strong>🌐 Web Font</strong></td>
    <td><a href="dist/Slant.woff2"><code>dist/Slant.woff2</code></a></td>
    <td>Self-contained <code>651 KB</code> webfont with full neural net &amp; colour glyphs</td>
  </tr>
  <tr>
    <td><strong>🖥️ Desktop Font</strong></td>
    <td><a href="dist/Slant.ttf"><code>dist/Slant.ttf</code></a></td>
    <td>Uncompressed TrueType build (<code>2.1 MB</code>; tested primarily in browsers)</td>
  </tr>
  <tr>
    <td><strong>🎹 Playground</strong></td>
    <td><a href="demo/index.html"><code>demo/index.html</code></a></td>
    <td>Interactive lyric pad, vowel key, X-ray view, and Jabberwocky test</td>
  </tr>
  <tr>
    <td><strong>✨ Rhymes Only</strong></td>
    <td><code>font-feature-settings: "ss02"</code></td>
    <td>Hides unmatched underlines so only rhyme highlights pop</td>
  </tr>
  <tr>
    <td><strong>🔬 X-Ray Neurons</strong></td>
    <td><code>font-feature-settings: "ss01"</code></td>
    <td>Renders the 4 layers of binary hidden neurons visually above each letter</td>
  </tr>
</table>

---

## 🎨 Reading Slant

<div align="center">
  <img src="assets/reading-guide.svg" alt="Reading Slant: Underline for unmatched stressed vowel, Half Fill for assonance, Full Fill for matching rhyme" width="100%" />
</div>

<br/>

<div align="center">
  <img src="assets/vowel-spectrum.svg" alt="Slant 15-vowel OKLCH color palette from cool cyan (see) to warm orange-red (now) to violet (go)" width="100%" />
</div>

### 🎶 What Counts as a Slant Rhyme?

Endings match when consonants are easy for the ear to blend together — so **"time"** and **"line"** light up as a rhyme (*a slant rhyme*):

| Coda Family | Grouped Consonants | Example Slant Pair |
| :--- | :--- | :--- |
| **Nasals** | `m` · `n` · `ng` | *ti**me*** ↔ *li**ne*** |
| **Stops** | `p` · `t` · `k` · `b` · `d` · `g` | *ca**p*** ↔ *ba**ck*** |
| **Hisses** | `s` · `z` · `f` · `v` · `th` · `sh` · `ch` · `j` | *slee**ve*** ↔ *brea**the*** |
| **Lateral** | `l` | *fee**l*** ↔ *stea**l*** |
| **Rhotic** | `r` | *sta**r*** ↔ *fa**r*** |

---

## 🧠 How a Neural Net Fits in a Font

Fonts can't multiply matrices. What an OpenType shaper *can* do is swap one glyph for another based on its neighbours. Slant compiles an entire recurrent neural network into pure OpenType lookup tables (`GSUB` + `GDEF` + `COLR/CPAL`):

<div align="center">
  <img src="assets/architecture.svg" alt="5-stage Zero-JS OpenType Neural Pipeline: Inject Cells, 4-Pass RNN, Syllable Fuse, Hear Rhymes, COLR Paint" width="100%" />
</div>

1. **Cells (`GSUB` Multiple Substitution).** Every letter gets a hidden zero-width glyph inserted right beside it. Which glyph currently sits in that slot *is* the letter's state vector.
2. **Binary Neurons as Lookup Tables.** A layer of 10 on/off neurons has only $2^{10} = 1{,}024$ possible states, so every layer collapses into two discrete lookup tables:
   ```text
   my memory     = remember[memory of previous letter][my symbol]
   my new symbol = say[my memory][my symbol]
   ```
3. **Four Bidirectional Passes.** Left-to-right, right-to-left, and the same again. Ordinary chained contextual rules (`LookupType 6`) scan forward; **`LookupType 8`** (Reverse Chaining Contextual Single Substitution — originally built for **Arabic calligraphy**) is the only OpenType lookup that runs backwards!
4. **Cross-Line Rhyme Vision.** Using `GDEF` mark-filtering sets, a lookup that is blind to everything except one sound class sees matching syllables as *direct neighbours*, no matter how many words sit between them.
5. **COLR / CPAL Painting.** The final verdict (underline, half fill, or full fill) spreads across the syllable's letters and swaps in rounded colour glyphs.

<details>
<summary><strong>🔍 Peek Under the Hood: OpenType Execution Flow (Mermaid)</strong></summary>

```mermaid
flowchart LR
    A["Plain Text<br/>(zero JS)"] --> B["GSUB Type 2<br/>Insert 0-width Cells"]
    B --> C["Pass 1 →<br/>Type 6 Chain (10-bit LUT)"]
    C --> D["Pass 2 ←<br/>Type 8 Reverse (Arabic rule)"]
    D --> E["Pass 3 →<br/>Type 6 Chain"]
    E --> F["Pass 4 ←<br/>Type 8 Reverse"]
    F --> G["Fuse Vowel + Coda<br/>(15 vowels × 5 codas)"]
    G --> H["GDEF Mark-Set Match<br/>Across Whole Line"]
    H --> I["COLR / CPAL Glyphs<br/>Underline · Half · Full"]
```

</details>

---

## 📊 Benchmarks

<div align="center">
  <img src="assets/benchmarks.svg" alt="Slant Benchmarks: 99.6% everyday accuracy, 65.8% unseen rare surnames, 3000/3000 HarfBuzz parity, 960/960 browser pixel parity, 1.5ms shaping" width="100%" />
</div>

Measured directly on the compiled tables inside [`data/net.npz`](data/net.npz) — not on the larger teacher networks:

| Metric (Right Vowel + Coda Family) | Slant (in-font net) | Teacher Ensemble (3 big nets) |
| :--- | :---: | :---: |
| **Everyday text** *(frequency-weighted by real-world usage)* | **99.6%** | 95.6% |
| **Unseen held-out words** *(mostly rare surnames never seen in training)* | **65.8%** | 79.6% |
| **HarfBuzz vs. Python reference parity** | **3,000 / 3,000** lines | — |
| **Browser pixel-by-pixel parity** *(Chrome, Edge, Firefox)* | **960 / 960** lines | — |
| **Shaping latency** *(61-letter line)* | **~1.5 ms** | — |

> [!NOTE]
> The **99.6%** everyday row reflects heavy practice on common English words (even more than the teacher models). The **65.8%** held-out row is the true zero-shot generalization test on rare, unseen surnames.

---

## 🛠️ Build, Test & Train

### Building & Verifying (No GPU Required)

The trained network (`data/net.npz`) is checked into the repo, so you can compile and verify the font on any CPU in seconds:

```bash
# Install build & test dependencies
pip install fonttools brotli uharfbuzz numpy pillow cmudict wordfreq

# Compile data/net.npz -> dist/Slant.ttf & dist/Slant.woff2
python compiler/build.py

# Run verification suites
python tests/check_font.py       # 3,000 random lines: HarfBuzz vs. plain Python reference
python tests/check_demo.py       # Verify every demo verse against the dictionary
python tests/check_browsers.py   # Pixel-by-pixel Chrome, Edge & Firefox check (Windows paths)
python tests/check_accuracy.py   # Reproduce benchmark numbers straight from data/net.npz (needs torch)
```

### 🏋️ Training Pipeline Overview

| Step | Script | What Happens |
| :---: | :--- | :--- |
| **1** | [`train/data.py`](train/data.py) | Aligns letters to sounds in the CMU Pronouncing Dictionary (one label per letter) |
| **2** | [`train/teacher.py`](train/teacher.py) | Trains three full-size neural nets as a teacher ensemble |
| **3** | [`train/lessons.py`](train/lessons.py) | Teachers pseudo-label 200,000 out-of-dictionary words + 630,000 synthetic words |
| **4** | [`train/student.py`](train/student.py) | Trains the compact binary-neuron student net on the distilled dataset |
| **5** | [`train/polish.py`](train/polish.py) | Optimizes lookup tables cell-by-cell by measuring exact global impact on every word |
| **6** | [`train/export.py`](train/export.py) | Exports the final quantized tables to [`data/net.npz`](data/net.npz) |

<details>
<summary><strong>⚡ Full GPU Training Recipe &amp; The Two Step-5 Breakthroughs (~45 min on 16 GB NVIDIA GPU)</strong></summary>

Two breakthroughs in Step 5 (`train/polish.py`) made the biggest difference:

- **Room to differ.** Words sharing a memory slot that should sound different get split into their own copy — jumping everyday accuracy from **95% → 99%**.
- **Every cell has to pay rent.** The font only stores cells that deviate from the default transition, and each override must improve enough words to justify its bytes. That shrank the font **3×** *and* boosted generalization on unseen words by preventing rote memorization of oddballs.

`data/words.npz` is already included so Step 1 can be skipped (to regenerate it, point `COMFYUI` to a local ComfyUI checkout to read its T5/CLIP vocabularies). Requires `torch`:

```bash
python train/teacher.py 1        # repeat with 2 and 3
python train/lessons.py
python train/student.py mine
python train/polish.py mine
python train/polish.py mine_polished --price 0 --minutes 4 --out free
python train/polish.py free --minutes 14 --out final
python train/export.py final --test
```

During the 4-minute `--price 0` phase, cells cost nothing — locking in the last common words before the final pass prunes redundant overrides back down.

</details>

---

## ⚠️ Limits

> [!IMPORTANT]
> Slant lives entirely inside OpenType shaping rules, which brings a few inherent trade-offs:

- **One line at a time.** A font cannot see across a hard line break (colours still stay consistent from line to line).
- **Use explicit line breaks.** When a long line soft-wraps automatically, highlights near the wrap can drift because Chrome caches partial shaping from before the wrap.
- **General American English only.**
- **Heteronyms get one reading.** Words with two pronunciations (*read*, *live*, *tear*) pick a single default.
- **Platform testing.** Verified pixel-for-pixel in **Chrome, Edge, and Firefox on Windows**. Safari, iOS, and desktop apps are untested; Windows WPF currently renders plain bold letters without colour layers.

---

## 🤝 Contributing

Found a word Slant mishears? Tested it on Safari or macOS? Want to hack on the OpenType compiler?

- 🐛 [**Report a Bug**](https://github.com/DoppeyFR67/slant/issues/new?template=bug_report.yml)
- 🎵 [**Report a Misheard Word / Rhyme**](https://github.com/DoppeyFR67/slant/issues/new?template=rhyme_miss.yml)
- ✨ [**Request a Feature**](https://github.com/DoppeyFR67/slant/issues/new?template=feature_request.yml)
- 📖 Read the [**Contributing Guide**](.github/CONTRIBUTING.md)

---

## ⭐ Star History

<div align="center">
  <a href="https://www.star-history.com/#DoppeyFR67/slant&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=DoppeyFR67/slant&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=DoppeyFR67/slant&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=DoppeyFR67/slant&type=Date" width="80%" />
    </picture>
  </a>
</div>

---

## 📜 Credits & License

- **Typeface:** [Archivo](https://github.com/Omnibus-Type/Archivo) by Omnibus-Type ([SIL Open Font License 1.1](OFL.txt))
- **Pronunciations:** [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict)
- **Word Frequencies:** [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer — `data/words.npz` contains wordfreq counts and is licensed under **CC BY-SA 4.0**
- **Vocabularies:** Well-known word lists from T5 (Google, Apache 2.0) and CLIP (OpenAI, MIT) — see [`dist/CREDITS.txt`](dist/CREDITS.txt)
- **Font License:** Slant itself is released under the [**SIL Open Font License 1.1**](dist/OFL.txt)
- **Prior Art & Inspiration:** Putting a neural net inside a font isn't brand new — *ShaperNet* and *Emojipasta Neural Sans* in the [Smart Font Gallery](https://taylor.fyi/smartfonts/) pioneered the idea, alongside pronunciation fonts like *Say Sans*, *Pocket TTF*, and *Silent Letters*. Slant's compiler was written completely from scratch and uses none of their code.

<div align="center">
  <br/>
  <strong>If a neural network hiding inside a font blew your mind, drop a ⭐ on the repo!</strong>
</div>
