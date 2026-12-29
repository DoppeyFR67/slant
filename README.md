# Slant

![Three lines set in Slant. The rhymes sleeve, believe, weave and breathe are highlighted in the same blue.](demo/slant.png)

A font that hears rhymes. Type a line and the sounds that match light up in the same colour, like a rap
breakdown video. A small neural net sits inside the font file and works out from the spelling how every word
sounds, so it also has a go at words nobody has ever written down. There is no JavaScript and no word list.

    demo/index.html      type and play (download the repo, then open it in a browser)
    dist/Slant.woff2     for the web (0.7 MB)
    dist/Slant.ttf       the same as a desktop font (only tested in browsers so far)

```css
@font-face { font-family: Slant; src: url(Slant.woff2); }
.lyrics    { font-family: Slant; }
.finished  { font-feature-settings: "ss02"; }                     /* rhymes only, no underlines */
.x-ray     { font-feature-settings: "ss01"; line-height: 2.5; }   /* shows the neurons */
```

## Reading it

| You see | It means |
| --- | --- |
| underline | a stressed sound with no partner on this line |
| half fill | the same vowel is somewhere else on the line, with a different ending |
| full fill | same vowel and same kind of ending: a rhyme. Also the last sound of every line, so line ends can be compared |
| colour | the vowel. Warm = mouth wide open, cool = nearly shut |

Endings count as the same kind when they are easy to mix up: nasals (m n ng), stops (p t k b d g), hisses
(s z f v th sh ...), l, and r. So "time" and "line" match: that is a slant rhyme.

## How a net fits in a font

Fonts can't multiply. They can swap one glyph for another, depending on the glyphs next to it. So the net is
built from things that only need swapping:

1. **Cells.** Every letter gets hidden zero-width glyphs. Which glyph sits there is the letter's current value.
2. **On/off neurons.** A group of 10 neurons has only 1,024 states, so a layer is fully described by two tables:
   `my memory = remember[memory of the letter before][my symbol]` and `my new symbol = say[my memory][my symbol]`.
3. **Four passes.** Left to right, right to left, and the same again. Ordinary contextual rules run forwards.
   Rule type 8 (made for Arabic calligraphy) is the only one that runs backwards.
4. **Rhymes.** A rule that is blind to everything except one kind of sound sees all those sounds as direct
   neighbours, however far apart they are on the line. That is how matching syllables find each other.
5. **Colour.** The verdict spreads over the syllable's letters, which swap to coloured versions.

## Training

| Step | File | What happens |
| --- | --- | --- |
| 1 | `train/data.py` | lines up letters with sounds in the CMU Pronouncing Dictionary, one label per letter |
| 2 | `train/teacher.py` | three big ordinary nets learn the task |
| 3 | `train/lessons.py` | they label 200,000 words that no dictionary covers, and 630,000 made-up ones |
| 4 | `train/student.py` | the small on/off net learns from all of it |
| 5 | `train/polish.py` | its tables are improved cell by cell, by measuring what every change does to all words |
| 6 | `train/export.py` | writes `data/net.npz` |

Two things in step 5 made the biggest difference:

- **Room to differ.** Words that share a memory but should sound different get a copy of their own. That took
  everyday words from 95% to 99%.
- **Every cell has to pay.** The font only stores cells that differ from the usual entry, and each of them has to
  help enough words to be worth its bytes. That made the font three times smaller and also better at words it
  has never seen, because it can no longer learn odd words by heart.

Training was done on an NVIDIA GPU with 16 GB and takes about 45 minutes. `data/words.npz` is included, so step 1
can be skipped. To run it anyway, set `COMFYUI` to a copy of ComfyUI: it reads two word lists from there.

    python train/teacher.py 1            also with 2 and 3
    python train/lessons.py
    python train/student.py mine
    python train/polish.py mine
    python train/polish.py mine_polished --price 0 --minutes 4 --out free
    python train/polish.py free --minutes 14 --out final
    python train/export.py final --test

For the four minutes with `--price 0` cells cost nothing. That gets the last common words right, and most of the
extra cells go again afterwards.

Results vary a little from run to run. The net in `data/net.npz` is the one in the font. Building the font needs
no GPU:

    python compiler/build.py             data/net.npz -> dist/Slant.ttf, dist/Slant.woff2
    python tests/check_font.py           every letter of 3,000 random lines against a plain Python version
    python tests/check_browsers.py       the same in real Chrome, Edge and Firefox, pixel by pixel (Windows paths)
    python tests/check_demo.py           the words on the demo page against the dictionary
    python tests/check_accuracy.py       the numbers below, straight from data/net.npz (needs torch)

Building and testing: `pip install fonttools brotli uharfbuzz numpy pillow cmudict wordfreq`. Training also needs torch.

## How good is it?

Measured on the tables that are in the font, not on the bigger nets that taught it.

| Right rhyme sound (vowel and kind of ending) | Slant | Its teachers |
| --- | --- | --- |
| Everyday text, words counted as often as people use them | 99.6% | 95.6% |
| Words kept out of training, mostly rare surnames | 65.8% | 79.6% |

The first row is mostly memory: the net practised nearly all of these words, the common ones more than its teachers
did. The second row is the real test, on words it never saw.

The font does exactly what the plain Python version does: 3,000 of 3,000 random lines match letter by letter, and
960 of 960 match pixel by pixel in Chrome, Edge and Firefox.
Shaping a 61-letter line takes about 1.5 ms.

## Limits

- One line at a time. A font can't see past a line break. Colours still match from line to line.
- Use real line breaks. Where a long line wraps by itself, highlights near the wrap can be off: Chrome keeps
  parts of the shaping it did before wrapping.
- English only, in a general American accent.
- Words with two pronunciations (read, live, tear) get one.
- Tested in Chrome, Edge and Firefox on Windows. Safari, iPhones and desktop apps are untested. One Windows text
  engine (WPF) shows plain bold letters without colours.

## Credits

Letters: Archivo by Omnibus-Type (SIL Open Font License). Pronunciations: CMU Pronouncing Dictionary. Word
counts: wordfreq by Robyn Speer. Well-known words: the vocabularies of T5 and CLIP. Details in `dist/CREDITS.txt`. The font itself is under the SIL Open Font
License, see `dist/OFL.txt`. `data/words.npz` contains wordfreq's counts, so that file is under CC BY-SA 4.0.

Putting a net into a font isn't new: ShaperNet and Emojipasta Neural Sans in the smart font gallery at
https://taylor.fyi/smartfonts/ do it too, and Say Sans, Pocket TTF and Silent Letters there work with
pronunciation. This compiler was written from scratch and uses none of their code.
