"""Turns the CMU pronunciation dictionary into one label per letter.

The net has to say, for every letter, what part it plays in the word's sound:

    O          starts a syllable (or is silent before one)        the "thr" in "through"
    +          carries on the part before it                      the "ugh" in "through"
    C_<kind>   first consonant after the vowel                    the "m" in "time"
    N_<v><s>   the vowel starts here: which vowel, how stressed   the "o" in "through" = UW1

The dictionary only gives spellings and sounds, not which letter makes which sound, so an
expectation-maximisation aligner works that out first.

Writes data/words.npz (plus data/labels.json).
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import cmudict
import numpy as np
import wordfreq

ROOT = Path(__file__).resolve().parent.parent
# A copy of https://github.com/comfyanonymous/ComfyUI, only for the two vocabularies well_known() reads.
TOKENIZERS = Path(os.environ.get("COMFYUI", ROOT / "vendor/ComfyUI")) / "comfy"

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
VOWELS = ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]
CONSONANTS = ["B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH",
              "V", "W", "Y", "Z", "ZH"]
PHONES = VOWELS + CONSONANTS
PID = {p: i for i, p in enumerate(PHONES)}
MAX_LEN = 20

# What follows the vowel, grouped so that near-rhymes land together.
CODA_KINDS = {"nasal": ["M", "N", "NG"], "l": ["L"], "r": ["R"], "stop": ["P", "T", "K", "B", "D", "G"],
              "hiss": ["S", "Z", "F", "V", "TH", "DH", "SH", "ZH", "CH", "JH", "HH", "W", "Y"]}
CODA_OF = {p: k for k, ps in CODA_KINDS.items() for p in ps}
STRESSES = ["0", "1", "w"]  # reduced syllable, stressed syllable, small word that is normally glossed over
LABELS = ["O", "+"] + [f"C_{k}" for k in CODA_KINDS] + [f"N_{v}{s}" for v in VOWELS for s in STRESSES]
LID = {l: i for i, l in enumerate(LABELS)}

ONSETS = set("""P R|P L|B R|B L|T R|D R|K R|K L|G R|G L|F R|F L|TH R|SH R|S P|S T|S K|S M|S N|S L|S W|S F|T W|D W|K W|G W|
HH W|TH W|P Y|B Y|K Y|G Y|M Y|F Y|V Y|HH Y|S P R|S P L|S T R|S K R|S K W|S K Y|S P Y""".replace("\n", "").split("|"))

WEAK = set("""a an the and but or nor of to in at by for from with as if than that is am are was were be been being have
has had do does did will would shall should can could may might must i me my you your he him his she her it its we us our
they them their i'm i'll i've i'd you're you've you'll you'd he's he'd he'll she's she'd she'll it's it'll we're we've
we'll we'd they're they've they'll they'd that's 'em em 'cause""".split())

# Words with two pronunciations where the dictionary's first pick is the rarer one.
PREFER = {"read": "R IY1 D", "live": "L IH1 V", "lives": "L IH1 V Z", "lead": "L IY1 D", "wind": "W IH1 N D",
          "tear": "T IH1 R", "tears": "T IH1 R Z", "a": "AH0", "the": "DH AH0", "bow": "B OW1", "does": "D AH1 Z",
          "was": "W AH1 Z", "wound": "W UW1 N D", "bass": "B EY1 S", "minute": "M IH1 N AH0 T", "to": "T UW1",
          "of": "AH1 V", "for": "F AO1 R", "and": "AE1 N D", "your": "Y AO1 R", "our": "AW1 ER0", "because": "B IH0 K AH1 Z",
          "used": "Y UW1 Z D", "house": "HH AW1 S", "close": "K L OW1 Z", "use": "Y UW1 Z", "says": "S EH1 Z",
          "want": "W AA1 N T", "wanna": "W AA1 N AH0", "gonna": "G AH1 N AH0", "object": "AA1 B JH EH0 K T",
          "record": "R EH1 K ER0 D", "present": "P R EH1 Z AH0 N T", "nothin": "N AH1 TH IH0 N", "perfect": "P ER1 F IH0 K T"}


def load_dictionary() -> dict[str, list[str]]:
    words: dict[str, list[str]] = {}
    path = Path(cmudict.__file__).parent / "data" / "cmudict.dict"
    for line in path.read_text(encoding="utf-8").splitlines():
        word, *phones = line.split(" #")[0].split()
        if re.fullmatch(r"[a-z']{1,%d}" % MAX_LEN, word) and word not in words and re.search("[a-z]", word):
            words[word] = phones
    for word, phones in PREFER.items():
        words[word] = phones.split()
    return {w: p for w, p in words.items() if len(p) <= 2 * len(w) and any(x[-1].isdigit() for x in p)}


def merge_accents(phones: list[str]) -> list[str]:
    """The dictionary is inconsistent before R ("near" vs "hear") and for cot/caught. Settle it."""
    out = list(phones)
    for i, p in enumerate(phones):
        if not p[-1].isdigit():
            continue
        v, s = p[:-1], p[-1]
        if i + 1 < len(phones) and phones[i + 1] == "R":
            v = {"IH": "IY", "AE": "EH", "UH": "AO"}.get(v, v)
        elif v == "AO":
            v = "AA"
        out[i] = v + s
    return out


# ---------------------------------------------------------------------- letter-to-sound alignment
N_PH = len(PHONES)
N_CHUNK = 1 + N_PH + N_PH * N_PH  # silent, one sound, two sounds


def pack(words, prons):
    x = np.zeros((len(words), MAX_LEN), np.int64)
    y = np.zeros((len(words), 2 * MAX_LEN), np.int64)
    for n, (w, p) in enumerate(zip(words, prons)):
        x[n, :len(w)] = [LETTERS.index(c) for c in w]
        y[n, :len(p)] = [PID[q.rstrip("012")] for q in p]
    return x, y, np.array([len(w) for w in words]), np.array([len(p) for p in prons])


def chunk_ids(y):
    """ids[c][n, j] = chunk made of the c sounds that end at position j."""
    B, P = y.shape
    ids = np.zeros((3, B, P + 1), np.int64)
    ids[1, :, 1:] = 1 + y
    ids[2, :, 2:] = 1 + N_PH + y[:, :-1] * N_PH + y[:, 1:]
    return ids


def align(words, prons, iterations=12, sample_size=20000, block=5000):
    x, y, nx, ny = pack(words, prons)
    prob = np.full((len(LETTERS), N_CHUNK), 0.02 / N_PH ** 2)
    prob[:, 0], prob[:, 1:1 + N_PH] = 0.15, 0.8 / N_PH
    both = [1 + N_PH + a * N_PH + b for a in range(len(VOWELS)) for b in range(len(VOWELS))]
    prob[:, both] = 0  # one letter never makes two vowels

    def scores(sel):
        ids = chunk_ids(y[sel])
        for c in (1, 2):
            ids[c, :, :c] = 0
        p = prob[x[sel][:, :, None, None], ids.transpose(1, 0, 2)[:, None]]  # word, letter, chunk size, end
        for c in (1, 2):
            p[:, :, c, :c] = 0
        return ids, p

    sample = np.random.default_rng(0).permutation(len(words))[:sample_size]
    for _ in range(iterations):
        counts = np.zeros_like(prob)
        for lo in range(0, len(sample), block):
            sel = sample[lo:lo + block]
            ids, p = scores(sel)
            B, L, _, P = p.shape
            fwd = np.zeros((B, L + 1, P)); fwd[:, 0, 0] = 1
            for i in range(L):
                fwd[:, i + 1] = fwd[:, i] * p[:, i, 0]
                for c in (1, 2):
                    fwd[:, i + 1, c:] += fwd[:, i, :-c] * p[:, i, c, c:]
            bwd = np.zeros((B, L + 1, P))
            rows = np.arange(B)
            bwd[rows, nx[sel], ny[sel]] = 1
            for i in range(L - 1, -1, -1):
                step = bwd[:, i + 1] * p[:, i, 0]
                for c in (1, 2):
                    step[:, :-c] += bwd[:, i + 1, c:] * p[:, i, c, c:]
                live = i < nx[sel]
                bwd[live, i] = step[live]
            total = fwd[rows, nx[sel], ny[sel]]
            ok = total > 0
            for i in range(L):
                live = ok & (i < nx[sel])
                for c in range(3):
                    end = P if c == 0 else -c
                    post = fwd[live, i, :end] * p[live, i, c, c:] * bwd[live, i + 1, c:] / total[live, None]
                    np.add.at(counts, (np.broadcast_to(x[sel][live, i, None], post.shape), ids[c][live, c:]), post)
        prob = counts + 1e-3 * (prob > 0) / N_PH
        prob /= prob.sum(1, keepdims=True)

    # Best path for every word.
    result, quality = [None] * len(words), np.full(len(words), -np.inf)
    with np.errstate(divide="ignore"):
        for lo in range(0, len(words), block):
            sel = np.arange(lo, min(lo + block, len(words)))
            _, p = scores(sel)
            p = np.log(p)
            B, L, _, P = p.shape
            best = np.full((B, L + 1, P), -np.inf); best[:, 0, 0] = 0
            came = np.zeros((B, L, P), np.int8)
            for i in range(L):
                options = np.full((3, B, P), -np.inf)
                options[0] = best[:, i] + p[:, i, 0]
                for c in (1, 2):
                    options[c, :, c:] = best[:, i, :-c] + p[:, i, c, c:]
                came[:, i], best[:, i + 1] = options.argmax(0), options.max(0)
            for b, n in enumerate(sel):
                quality[n] = best[b, nx[n], ny[n]] / nx[n]
                if np.isfinite(quality[n]):
                    j, spans = ny[n], []
                    for i in range(nx[n] - 1, -1, -1):
                        c = came[b, i, j]; spans.append((j - c, j)); j -= c
                    result[n] = spans[::-1]
    return result, quality


# ---------------------------------------------------------------------- labels
def is_vowel(p):
    return p[-1].isdigit()


def coda_sounds(phones):
    """Marks sounds that close a syllable. Short stressed vowels grab the next consonant: heav-y, sweat-y."""
    closes = [False] * len(phones)
    nuclei = [i for i, p in enumerate(phones) if is_vowel(p)]
    for a, b in zip(nuclei, nuclei[1:] + [None]):
        cluster = list(range(a + 1, len(phones) if b is None else b))
        keep = len(cluster)
        if b is not None:
            for take in range(len(cluster) + 1):
                onset = [phones[i] for i in cluster[take:]]
                if not onset or (len(onset) == 1 and onset[0] != "NG") or " ".join(onset) in ONSETS:
                    keep = take
                    break
            stressed, vowel = phones[a][-1] != "0", phones[a][:-1]
            if keep == 0 and cluster and stressed and (
                    vowel in ("AE", "EH", "IH", "AH", "UH") or phones[cluster[0]] == "R"):
                keep = 1
        for i in cluster[:keep]:
            closes[i] = True
    return closes


DIGRAPHS = {"th", "sh", "ch", "ph", "wh", "gh", "ck", "kn", "wr", "gn", "sc", "rh", "ps"}


def label(word, phones, spans):
    chunks = [list(range(a, b)) for a, b in spans]
    # Give two-letter spellings to their first letter ("th", "ll", "ea"), so labels are consistent.
    for i in range(len(word) - 2, -1, -1):
        here, after, pair = chunks[i], chunks[i + 1], word[i:i + 2]
        if here or not after:
            continue
        vowel_next = any(is_vowel(phones[j]) for j in after)
        if not vowel_next and (pair in DIGRAPHS or pair[0] == pair[1]):
            chunks[i], chunks[i + 1] = after, here
        elif vowel_next and len(after) == 1 and pair[0] in "aeiouy" and (
                pair[1] in "aeiouyw" or pair[1] == "r" and phones[after[0]].startswith("ER")):
            before = chunks[i - 1] if i else []
            soft = before and phones[before[-1]] in ("SH", "CH", "JH", "ZH")
            if not soft and not (pair[0] == "u" and i and word[i - 1] in "gq"):
                chunks[i], chunks[i + 1] = after, here

    closes, weak = coda_sounds(phones), word in WEAK
    out, in_rime, has_coda = [], False, False
    for chunk in chunks:
        vowel = next((phones[j] for j in chunk if is_vowel(phones[j])), None)
        if vowel:
            stress = "w" if weak and vowel[-1] != "0" or word in ("a", "the") else "0" if vowel[-1] == "0" else "1"
            out.append(f"N_{vowel[:-1]}{stress}")
            in_rime, has_coda = True, False
        elif not chunk:
            out.append("+" if in_rime else "O")
        elif closes[chunk[0]] and in_rime:
            out.append("+" if has_coda else f"C_{CODA_OF[phones[chunk[0]]]}")
            has_coda = True
        else:
            out.append("O")
            in_rime = False
    return out


# ---------------------------------------------------------------------- which words people use
def usage() -> dict[str, float]:
    """How often each word turns up in subtitles, books, news, Wikipedia, Reddit and Twitter (wordfreq)."""
    return {w: f for w, f in wordfreq.get_frequency_dict("en", wordlist="large").items()
            if re.fullmatch("[a-z']+", w) and re.search("[aeiouy]", w) and len(w) <= MAX_LEN}


def well_known() -> set[str]:
    """Words in the vocabularies of T5 and CLIP. These are never kept back for testing."""
    t5 = json.loads((TOKENIZERS / "text_encoders/t5_tokenizer/tokenizer.json").read_text(encoding="utf-8"))
    clip = json.loads((TOKENIZERS / "sd1_tokenizer/vocab.json").read_text(encoding="utf-8"))
    found = {piece[1:].lower() for piece, _ in t5["model"]["vocab"] if piece.startswith("\u2581")}
    found |= {token.removesuffix("</w>") for token, rank in clip.items() if token.endswith("</w>") and rank > 512}
    return {w for w in found if re.fullmatch("[a-z']+", w)}


def casual(word: str, labels: list[str]):
    """Spellings from lyrics and chats with the same sound: runnin' and runnin, dont and youre."""
    if word.endswith("ing") and len(word) > 4 and labels[-3].startswith("N_") and labels[-3].endswith("0"):
        yield word[:-1] + "'", labels
        yield word[:-1], labels[:-1]
    at = word.find("'")
    if 0 < at < len(word) - 1 and word.count("'") == 1:
        left, mark, right = labels[:at], labels[at], labels[at + 1:]
        if mark not in ("+", "O"):  # the mark carried a sound, so the next letter takes it over
            right = [mark] + right[1:]
        yield word.replace("'", ""), left + right


def main():
    words = load_dictionary()
    names, prons = list(words), [merge_accents(p) for p in words.values()]
    cache = ROOT / "data/alignment.json"
    if cache.exists():
        saved = json.loads(cache.read_text())
    else:
        print(f"{len(names)} words, aligning letters to sounds ...")
        saved = dict(zip(["spans", "quality"], align(names, prons)))
        saved["quality"] = [q if np.isfinite(q) else -99 for q in saved["quality"].tolist()]
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(saved, default=int))
    spans, quality = saved["spans"], np.array(saved["quality"])
    freq, famous = usage(), well_known()
    # Drop the worst 1% (acronyms, typos), but never a word people actually use.
    keep = np.array([n in famous or n in PREFER or n in WEAK for n in names])
    good = (quality > np.quantile(quality[quality > -99], 0.01)) | (keep & (quality > -99))

    entries = [(names[n], label(names[n], prons[n], spans[n])) for n in np.flatnonzero(good)]
    known, real = {w for w, _ in entries}, len(entries)
    for word, labels in entries[:real]:
        for other, same in casual(word, labels):
            if other not in known and (other in freq or other.endswith("in'") and freq.get(word, 0) > 1e-7):
                known.add(other); entries.append((other, same))
                freq.setdefault(other, 0.1 * freq.get(word, 0))
    x, y = np.full((len(entries), MAX_LEN), -1, np.int8), np.full((len(entries), MAX_LEN), -1, np.int8)
    for row, (w, labels) in enumerate(entries):
        x[row, :len(w)] = [LETTERS.index(c) for c in w]
        y[row, :len(w)] = [LID[l] for l in labels]
    kept, f = [w for w, _ in entries], np.array([freq.get(w, 0.0) for w, _ in entries])
    extra = sorted(w for w in famous | set(freq) if w not in known and 2 <= len(w) <= MAX_LEN)
    (ROOT / "data").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "data/words.npz", x=x, y=y, freq=f, words=np.array(kept), casual=np.arange(len(kept)) >= real,
                        famous=np.array([w in famous for w in kept]), extra=np.array(extra),
                        extra_freq=np.array([freq.get(w, 1e-9) for w in extra]))
    (ROOT / "data/labels.json").write_text(json.dumps({"letters": LETTERS, "labels": LABELS, "vowels": VOWELS,
                                                       "codas": list(CODA_KINDS)}, indent=1))
    covered = sum(q for w, q in freq.items() if w in known) / sum(freq.values())
    print(f"kept {real}, dropped {len(names) - real}, added {len(kept) - real} casual spellings like {kept[real:real + 4]}; these are "
          f"{100 * covered:.1f}% of everyday text. {len(extra)} more words have no known pronunciation")
    dropped = [names[n] for n in np.flatnonzero(~good)]
    print("dropped sample:", dropped[:200:14])
    show = "through though tough cough bough blue shoe time rhyme zone alone phone heavy sweaty spaghetti ready one two " \
           "said women colonel people father letter happy bread guide knight whistle queue business rhythm table nation " \
           "special don't fire power you to the my door more your hear near hair orange doughnut butterfly thought hot runnin' dont youre nothin wouldnt".split()
    at = {w: i for i, w in enumerate(kept)}
    for w in show:
        if w in at:
            labels = [LABELS[i] for i in y[at[w]][:len(w)]]
            print(f"  {w:10s}", " ".join(f"{c}:{l}" for c, l in zip(w, labels)))


if __name__ == "__main__":
    main()
