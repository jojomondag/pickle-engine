#!/usr/bin/env python3
"""Score bench/leak_test.py outputs: per language, how many responses leak a foreign script or an
unprompted English word. Standard library only.

  python3 bench/leak_report.py OFF.json ON.json

Method (simple script detection, stated in PROGRESS.md):
- Hanzi = any CJK ideograph (U+3400-4DBF, U+4E00-9FFF, U+F900-FAFF, U+20000-2FFFF). Counted in every
  language except Japanese, where only ideographs that are NOT in JIS X 0213 (Python codec
  euc_jis_2004, i.e. Chinese-only forms such as simplified characters) count.
- Other foreign script = kana outside Japanese, Hangul outside Korean, Thai outside Thai, Cyrillic,
  Arabic, Hebrew, Devanagari anywhere.
- English word = a lower-cased whole ASCII word of >= 3 letters from a fixed list of common English words
  (EN below, minus words that are also ordinary words in that language), not written in ALL CAPS,
  not inside `code`, and not present in the prompt. Counted in sv, de, ja, ko, th.
A response "leaks" when it has at least one hit; the table gives leaking responses / responses.
"""
import json, re, sys
from collections import Counter

EN = set("""
the and with this that these those which would should could because however really actually basically
just very about from have has been were what when where who why how there their they them then than
into onto over under after before while during between through without within against among toward
each every some any many much more most other another such only own same both either neither
here also again still already always never often sometimes usually maybe perhaps probably likely
make makes made making take takes took taking give gives gave given get gets got getting keep keeps
use uses used using need needs needed want wants wanted know knows knew known think thinks thought
see sees saw seen look looks looking find finds found work works worked working help helps helped
start starts started stop stops try tries tried call called come comes came going goes went done
say says said tell told ask asked feel feels felt seem seems seemed become becomes became leave left
put puts set sets let lets show shows shown mean means meant turn turns run runs running move moves
first second third next last new old good better best bad worse worst great small large big little
long short high low right wrong easy easier hard simple important different possible available
example examples step steps way ways thing things time times people person part parts place places
point points fact case cases number numbers problem problems question questions answer answers
overview summary approach issue issues feature features meeting meetings deadline deadlines workflow
performance storage database databases framework frameworks tool tools cloud update updates
customer customers user users company companies business process processes result results
power energy money price cost costs water weather climate food health sleep body brain heart
quickly slowly simply easily mostly especially directly finally usually really generally actually
whether although though unless until since while yet nor
""".split())
# ordinary words of the language that collide with an English word above
COLLIDE = {
    "sv": set("for man bad hard lite sin sent mean slut hit bra glad kind under just let problem problems person "
              "start set slut gift fast".split()),
    "de": set("also was will man bad hat die see hand art kind still fast best rest list gift "
              "under hard lift station wind problem person start".split()),
    "ja": set(), "ko": set(), "th": set(),
}
SCRIPTS = {
    "kana": r"[぀-ヿㇰ-ㇿ]",
    "hangul": r"[가-힯ᄀ-ᇿ㄰-㆏]",
    "thai": r"[฀-๿]",
    "cyrillic": r"[Ѐ-ӿ]",
    "arabic": r"[؀-ۿ]",
    "hebrew": r"[֐-׿]",
    "devanagari": r"[ऀ-ॿ]",
}
OWN = {"ja": {"kana"}, "ko": {"hangul"}, "th": {"thai"}, "sv": set(), "de": set()}
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff]")
WORD = re.compile(r"[^\W\d_]+")   # whole words incl. non-ASCII letters (so "bestämma" is not "best")
CODE = re.compile(r"`[^`]*`")


def hanzi(text, lang):
    hits = HAN.findall(text)
    if lang == "ja":
        out = []
        for ch in hits:
            try:
                ch.encode("euc_jis_2004")
            except UnicodeEncodeError:
                out.append(ch)
        return out
    return hits


def foreign(text, lang):
    return [k for k, pat in SCRIPTS.items() if k not in OWN[lang] and re.search(pat, text)]


def english(text, lang, prompt):
    text = CODE.sub(" ", text)
    pw = {w.lower() for w in WORD.findall(prompt)}
    out = []
    for w in WORD.findall(text):
        lw = w.lower()
        if len(lw) < 3 or not lw.isascii() or w.isupper() or lw in pw or lw in COLLIDE[lang]:
            continue
        if lw in EN:
            out.append(lw)
    return out


def score(path):
    d = json.load(open(path))
    per = {}
    for it in d["items"]:
        lang, txt = it["lang"], it["content"]
        s = per.setdefault(lang, {"n": 0, "han": 0, "han_chars": 0, "foreign": 0, "en": 0, "en_words": 0,
                                  "any": 0, "tokens": 0, "dn": 0, "da": 0, "words": Counter(), "hanc": Counter()})
        h, f, e = hanzi(txt, lang), foreign(txt, lang), english(txt, lang, it["prompt"])
        s["n"] += 1
        s["han"] += bool(h); s["han_chars"] += len(h); s["hanc"].update(h)
        s["foreign"] += bool(f)
        s["en"] += bool(e); s["en_words"] += len(e); s["words"].update(e)
        s["any"] += bool(h or f or e)
        s["tokens"] += it["tokens"]; s["dn"] += it["draft_n"]; s["da"] += it["draft_acc"]
    return d, per


def main():
    off, on = score(sys.argv[1]), score(sys.argv[2])
    print("| language | n | Hanzi off | Hanzi on | other script off | on | English word off | on | any leak off | on |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lang in off[1]:
        a, b = off[1][lang], on[1][lang]
        pc = lambda x, n: f"{x}/{n} ({100 * x / n:.0f} %)"
        print(f"| {lang} | {a['n']}/{b['n']} | {pc(a['han'], a['n'])} | {pc(b['han'], b['n'])} | "
              f"{pc(a['foreign'], a['n'])} | {pc(b['foreign'], b['n'])} | {pc(a['en'], a['n'])} | "
              f"{pc(b['en'], b['n'])} | {pc(a['any'], a['n'])} | {pc(b['any'], b['n'])} |")
    print()
    for lang in off[1]:
        a, b = off[1][lang], on[1][lang]
        print(f"{lang}: Hanzi chars off {a['han_chars']} {dict(a['hanc'].most_common(8))} / on {b['han_chars']} "
              f"{dict(b['hanc'].most_common(8))}")
        print(f"    English words off {a['en_words']} {dict(a['words'].most_common(10))} / on {b['en_words']} "
              f"{dict(b['words'].most_common(10))}")
        acc = lambda s: s["da"] / s["dn"] if s["dn"] else 0
        print(f"    tokens off {a['tokens']} on {b['tokens']}; draft acceptance off {acc(a):.3f} on {acc(b):.3f}")


if __name__ == "__main__":
    main()
