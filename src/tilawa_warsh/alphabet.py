"""
48-token Warsh 'an Nafi' (tariq al-Azraq) phonological alphabet and deterministic G2P.

Design:
  - Index 0      : CTC blank ("")
  - Indices 1..44: Exact tilawa-hafs-v6-45 symbol table (enables 1-to-1 acoustic
                   weight transfer from Tilawa v6 Hafs checkpoints).
  - Index 45     : "ɛ" — Warsh Taqlil / Imalah Sughra (dhawat al-ya' & dhawat al-ra')
  - Index 46     : "ē" — Warsh Imalah Kubra (Surah Ta-Ha 20:1 ha')
  - Index 47     : "ʔ" — Warsh Tashil of second hamzah (e.g. 2:5, 41:44)

Grounded directly in KFGQPC Warsh v10 (warshData_v10.json, 6,214 Madani-II ayahs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

BLANK_ID = 0
TILAWA_HAFS_V6_45_TOKENS = "ءهعحغخقكجشيضلɫرʀنمتدطسزصثذظفبوŋɱaiuāīū§QTBJD"
WARSH_EXTRA_TOKENS = "ɛēʔ"
TILAWA_WARSH_V1_48_TOKENS = TILAWA_HAFS_V6_45_TOKENS + WARSH_EXTRA_TOKENS

assert len(TILAWA_HAFS_V6_45_TOKENS) == 44
assert len(TILAWA_WARSH_V1_48_TOKENS) == 47
VOCAB_SIZE = 1 + len(TILAWA_WARSH_V1_48_TOKENS)  # 48 (including CTC blank at 0)

TOKEN_TO_ID: Dict[str, int] = {ch: idx + 1 for idx, ch in enumerate(TILAWA_WARSH_V1_48_TOKENS)}
ID_TO_TOKEN: Dict[int, str] = {0: ""} | {idx + 1: ch for idx, ch in enumerate(TILAWA_WARSH_V1_48_TOKENS)}

# Arabic Unicode constants (audited across all 6,214 rows of KFGQPC warshData_v10.json)
FATHATAN = "ً"
DAMMATAN = "ٌ"
KASRATAN = "ٍ"
FATHA = "َ"
DAMMA = "ُ"
KASRA = "ِ"
SHADDA = "ّ"
SUKUN = "ْ"
MADDAH = "ٓ"
HAMZA_ABOVE = "ٔ"
HAMZA_BELOW = "ٕ"
MAGHREBI_KASRATAN = "ٖ"   # ٖ  KFGQPC Warsh tanwin kasr
MAGHREBI_FATHATAN = "ٗ"   # ٗ  KFGQPC Warsh tanwin fath
MAGHREBI_DAMMATAN = "ٞ"   # ٞ  KFGQPC Warsh tanwin damm
SUPERSCRIPT_ALEF = "ٰ"    # ٰ
YEH_BARREE = "ے"          # ے  KFGQPC Warsh dotless ya'
WAQF_MARKS = frozenset("ۖۗۘۙۚۛۜ۞۩‏ ")
WASL_DOTS = frozenset("۟۬")  # ۟ ۬
SMALL_HIGH_MEEM = "ۢ"     # ۢ  Iqlab marker
SMALL_WAW = "ۥ"           # ۥ  Silat mim al-jam' / ha' al-damir
SMALL_YEH = "ۦ"           # ۦ  Silat ha' al-damir
SMALL_HIGH_YEH = "ۧ"      # ۧ
SMALL_HIGH_NOON = "ۨ"     # ۨ
LOW_STOP_DOT = "۪"        # ۪  Taqlil dot on consonants; wasl dot on initial alif
TATWEEL = "ـ"

ARABIC_INDIC_DIGITS = frozenset("٠١٢٣٤٥٦٧٨٩")

CONSONANT_MAP: Dict[str, str] = {
    "ء": "ء",
    "أ": "ء",
    "إ": "ء",
    "ؤ": "ء",
    "ئ": "ء",
    "ب": "ب",
    "ت": "ت",
    "ث": "ث",
    "ج": "ج",
    "ح": "ح",
    "خ": "خ",
    "د": "د",
    "ذ": "ذ",
    "ر": "ر",
    "ز": "ز",
    "س": "س",
    "ش": "ش",
    "ص": "ص",
    "ض": "ض",
    "ط": "ط",
    "ظ": "ظ",
    "ع": "ع",
    "غ": "غ",
    "ف": "ف",
    "ق": "ق",
    "ك": "ك",
    "ل": "ل",
    "م": "م",
    "ن": "ن",
    "ه": "ه",
    "ة": "ت",
    "و": "و",
    "ي": "ي",
    YEH_BARREE: "ي",
    SMALL_HIGH_YEH: "ي",
    SMALL_HIGH_NOON: "ن",
}

QALQALAH_RELEASE: Dict[str, str] = {
    "ق": "Q",
    "ط": "T",
    "ب": "B",
    "ج": "J",
    "د": "D",
}

# Letters triggering Warsh Azraq taghliz al-lam when preceding open لَ with fatha/sukun
WARSH_TAGHLIZ_TRIGGERS = frozenset("صطظ")

# Isti'la' letters that block Warsh Azraq tarqiq al-ra' when following ra' in the same word
ISTILA_LETTERS = frozenset("صضطظقخغ")

# Ikhfa' letters (concealed nasal ŋ)
IKHFA_LETTERS = frozenset("تثجدذزسشصضطظفقك")

# Lexical Warsh taqlil words when input lacks KFGQPC U+06EA dot (e.g. raw user text)
LEXICAL_TAQLIL_STEMS = (
    "مُوسَى",
    "عِيسَى",
    "يَحْيَى",
    "الْهُدَى",
    "الضُّحَى",
    "سَجَى",
)

# Tashil words in Warsh Azraq where initial hamza + maddah represents hamza + eased hamza
TASHIL_WORD_PREFIXES = (
    "ءَآنذَرْت",
    "ءَاعْجَم",
    "ءَآلِهَت",
    "ءَآمَنتُم",
)

COMBINING_MARKS = frozenset({
    FATHATAN, DAMMATAN, KASRATAN, FATHA, DAMMA, KASRA,
    SHADDA, SUKUN, MADDAH, HAMZA_ABOVE, HAMZA_BELOW,
    MAGHREBI_KASRATAN, MAGHREBI_FATHATAN, MAGHREBI_DAMMATAN,
    SUPERSCRIPT_ALEF, SMALL_HIGH_MEEM, SMALL_WAW, SMALL_YEH,
    LOW_STOP_DOT, *WASL_DOTS,
})


@dataclass
class WordPhonemes:
    word_ar: str
    phonemes: str
    token_ids: List[int]
    phenomena: List[str]


def encode_phonemes(phonemes: str) -> List[int]:
    """Encode a Warsh phoneme string into token IDs (1..47). Raises ValueError on OOV."""
    ids: List[int] = []
    for ch in phonemes:
        tid = TOKEN_TO_ID.get(ch)
        if tid is None:
            raise ValueError(f"Out-of-vocabulary phoneme {ch!r} (U+{ord(ch):04X})")
        ids.append(tid)
    return ids


def decode_phonemes(ids: List[int], *, collapse_ctc: bool = False) -> str:
    """Decode token IDs back into a Warsh phoneme string, optionally collapsing CTC repeats/blanks."""
    out: List[str] = []
    prev = -1
    for tid in ids:
        if collapse_ctc:
            if tid == prev:
                continue
            prev = tid
        if tid == BLANK_ID:
            continue
        sym = ID_TO_TOKEN.get(tid)
        if sym is None:
            raise ValueError(f"Invalid token ID {tid} (valid range: 0..{VOCAB_SIZE - 1})")
        out.append(sym)
    return "".join(out)


def _strip_noise(text: str) -> str:
    cleaned: List[str] = []
    for ch in text:
        if ch in WAQF_MARKS or ch in ARABIC_INDIC_DIGITS:
            continue
        cleaned.append(ch)
    return re.sub(r"s+", " ", "".join(cleaned)).strip()


def _group_clusters(word: str) -> List[Tuple[str, str]]:
    """Split a word into (base_char, combining_marks) clusters."""
    clusters: List[Tuple[str, str]] = []
    for ch in word:
        if ch == TATWEEL:
            # Keep tatweel only if marks attach to it (e.g., ـُٔ in أَنۢبِـُٔونِے)
            clusters.append((ch, ""))
        elif ch in COMBINING_MARKS:
            if clusters:
                base, marks = clusters[-1]
                clusters[-1] = (base, marks + ch)
        else:
            clusters.append((ch, ""))
    return clusters


def _is_allah_word(word: str) -> bool:
    stripped = "".join(c for c in word if c not in COMBINING_MARKS and c != TATWEEL)
    return stripped in {"الله", "لله", "بالله", "تالله", "والله", "فالله", "اللهم"}


def _word_g2p(
    word: str,
    prev_vowel: Optional[str],
    next_word: Optional[str],
    *,
    surah: Optional[int] = None,
    ayah: Optional[int] = None,
) -> Tuple[WordPhonemes, Optional[str]]:
    """Convert a single KFGQPC Warsh v10 word into tilawa-warsh-v1-48 phonemes."""
    phenomena: List[str] = []

    # Special scholarly case: Surah Ta-Ha 20:1 is the sole Imalah Kubra (ē) in Warsh Azraq
    stripped_plain = "".join(c for c in word if c not in COMBINING_MARKS and c != TATWEEL)
    if surah == 20 and ayah == 1 and stripped_plain == "طه":
        ph = "طāهē"
        return WordPhonemes(word, ph, encode_phonemes(ph), ["imalah_kubra"]), "ē"

    clusters = _group_clusters(word)
    out: List[str] = []
    is_allah = _is_allah_word(word)
    has_lexical_taqlil = any(stem in word for stem in LEXICAL_TAQLIL_STEMS)

    # Detect Warsh tashil prefix
    is_tashil_word = any(word.startswith(pref) for pref in TASHIL_WORD_PREFIXES)

    # Track preceding base + marks inside the word for Warsh taghliz / tarqiq rules
    n = len(clusters)
    for i, (base, marks) in enumerate(clusters):
        next_base, next_marks = clusters[i + 1] if i + 1 < n else ("", "")
        prev_base, prev_marks = clusters[i - 1] if i > 0 else ("", "")

        # Skip tatweel unless it carries a hamza mark (e.g., ـُٔ or ـِٕ)
        if base == TATWEEL:
            if HAMZA_ABOVE in marks or HAMZA_BELOW in marks:
                out.append("ء")
                if FATHA in marks:
                    out.append("a")
                elif DAMMA in marks:
                    out.append("u")
                elif KASRA in marks:
                    out.append("i")
            continue

        # Handle standalone Alif / Alif Maqsurah
        if base in ("ا", "ى"):
            # Initial hamzat al-wasl (marked with ۬ / ۟ / ۪ on initial alif in KFGQPC)
            if i == 0 and (any(d in marks for d in WASL_DOTS) or LOW_STOP_DOT in marks):
                # When preceded by another word, hamzat al-wasl elides; at start of ayah it carries its vowel
                if prev_vowel is None:
                    if FATHA in marks:
                        out.append("a")
                    elif DAMMA in marks:
                        out.append("u")
                    elif KASRA in marks:
                        out.append("i")
                continue

            # Naql / silent alif after vowelized consonant (e.g., اِ۬لَارْضِ -> لَ + ا + رْ)
            if base == "ا" and i > 0 and (FATHA in prev_marks) and next_base and SUKUN in next_marks:
                if prev_base == "ل":
                    phenomena.append("naql")
                # Do not lengthen transferred short vowel into long ā when followed by sukun
                continue

            # Initial plain alif carrying fatha/kasra/damma in KFGQPC Warsh (e.g., اَلِيمُۢ / اِلَىٰ = naql)
            if i == 0 and (FATHA in marks or DAMMA in marks or KASRA in marks):
                phenomena.append("naql")
                if FATHA in marks:
                    out.append("a")
                elif DAMMA in marks:
                    out.append("u")
                elif KASRA in marks:
                    out.append("i")
                continue

            # Silent alif al-farq after plural waw (e.g., ءَامَنُواْ)
            if base == "ا" and SUKUN in marks and prev_base == "و":
                continue

            # Alif maqsurah or alif with taqlil / tanwin / lengthening
            if MAGHREBI_FATHATAN in marks or FATHATAN in marks:
                if out and out[-1] == "a":
                    out.append("ن")
                else:
                    out.extend(["a", "ن"])
                continue

            if LOW_STOP_DOT in prev_marks or (base == "ى" and has_lexical_taqlil):
                if out and out[-1] == "a":
                    out[-1] = "ɛ"
                elif not out or out[-1] != "ɛ":
                    out.append("ɛ")
                if "taqlil" not in phenomena:
                    phenomena.append("taqlil")
                continue

            # Lengthen preceding short 'a' into 'ā'
            if out and out[-1] == "a":
                out[-1] = "ā"
            elif out and out[-1] == "ɛ":
                pass
            elif MADDAH in marks or SUPERSCRIPT_ALEF in marks:
                out.append("ā")
            continue

        # Map consonant
        cons = CONSONANT_MAP.get(base)
        if cons is None:
            continue

        # --- Warsh Azraq Taghliz al-Lam (ɫ) ---
        if cons == "ل":
            if is_allah:
                # Heavy lam in Allah unless preceded by kasra
                if prev_vowel != "i":
                    cons = "ɫ"
                    if "taghliz_lam" not in phenomena:
                        phenomena.append("taghliz_lam")
            elif FATHA in marks and prev_base in WARSH_TAGHLIZ_TRIGGERS and (
                FATHA in prev_marks or SUKUN in prev_marks
            ):
                cons = "ɫ"
                if "taghliz_lam" not in phenomena:
                    phenomena.append("taghliz_lam")

        # --- Warsh Azraq Tarqiq al-Ra' (ر vs ʀ) ---
        if cons == "ر":
            has_kasra = KASRA in marks or KASRATAN in marks or MAGHREBI_KASRATAN in marks
            has_heavy_vowel = FATHA in marks or DAMMA in marks or FATHATAN in marks or DAMMATAN in marks or MAGHREBI_FATHATAN in marks or MAGHREBI_DAMMATAN in marks
            if has_heavy_vowel and not has_kasra:
                # Check Warsh Azraq tarqiq condition: preceded in same word by kasra or quiescent ya'
                # and NOT followed in the same word by an isti'la' letter
                preceded_by_kasra_or_ya = (
                    (i > 0 and (KASRA in prev_marks or (prev_base in ("ي", YEH_BARREE) and (SUKUN in prev_marks or prev_marks == ""))))
                    or (i > 1 and SUKUN in prev_marks and prev_base not in ISTILA_LETTERS and KASRA in clusters[i - 2][1])
                )
                followed_by_istila = any(
                    clusters[j][0] in ISTILA_LETTERS for j in range(i + 1, min(i + 3, n))
                )
                if preceded_by_kasra_or_ya and not followed_by_istila:
                    cons = "ر"
                    if "tarqiq_ra" not in phenomena:
                        phenomena.append("tarqiq_ra")
                else:
                    cons = "ʀ"

        # Handle long vowel glides و and ي when acting as mater lectionis
        if base == "و" and marks in ("", MADDAH) and out and out[-1] == "u":
            out[-1] = "ū"
            continue
        if base in ("ي", YEH_BARREE) and marks in ("", MADDAH) and out and out[-1] == "i":
            out[-1] = "ī"
            continue

        # Handle Iqlab (ۢ) / Ikhfa' on quiescent nun
        if cons == "ن" and SMALL_HIGH_MEEM in marks:
            out.append("ɱ")
            continue
        if cons == "ن" and (SUKUN in marks or marks == ""):
            lookahead = next_base or (next_word[0] if next_word else "")
            if lookahead == "ب":
                out.append("ɱ")
                continue
            if lookahead in IKHFA_LETTERS:
                out.append("ŋ")
                continue

        # Emit consonant (geminated if shadda)
        out.append(cons)
        if SHADDA in marks:
            out.append(cons)

        # Warsh Tashil (ʔ) on eased second hamza
        if is_tashil_word and i == 0 and cons == "ء":
            out.append("a")
            out.append("ʔ")
            if "tashil" not in phenomena:
                phenomena.append("tashil")
            continue

        # Warsh Taqlil dot (U+06EA) on consonant
        if LOW_STOP_DOT in marks:
            out.append("ɛ")
            if "taqlil" not in phenomena:
                phenomena.append("taqlil")
            continue

        # Vowels & Tanwin
        if FATHA in marks:
            if SUPERSCRIPT_ALEF in marks or MADDAH in marks:
                out.append("ā")
            else:
                out.append("a")
        elif DAMMA in marks:
            if SMALL_WAW in marks:
                out.append("ū")
                if cons == "م" and "silat_mim_al_jam" not in phenomena:
                    phenomena.append("silat_mim_al_jam")
            else:
                out.append("u")
        elif KASRA in marks:
            if SMALL_YEH in marks:
                out.append("ī")
            else:
                out.append("i")
        elif SUPERSCRIPT_ALEF in marks:
            out.append("ā")
        elif FATHATAN in marks or MAGHREBI_FATHATAN in marks:
            out.extend(["a", "ɱ" if SMALL_HIGH_MEEM in marks else "ن"])
        elif DAMMATAN in marks or MAGHREBI_DAMMATAN in marks:
            out.extend(["u", "ɱ" if SMALL_HIGH_MEEM in marks else "ن"])
        elif KASRATAN in marks or MAGHREBI_KASRATAN in marks:
            out.extend(["i", "ɱ" if SMALL_HIGH_MEEM in marks else "ن"])
        elif SMALL_WAW in marks:
            out.append("ū")
        elif SMALL_YEH in marks:
            out.append("ī")

        # Madd al-Badal detection (hamza followed by long vowel ā / ī / ū)
        if cons == "ء" and (
            (out and out[-1] in ("ā", "ī", "ū"))
            or (next_base == "ا" and FATHA in marks)
            or (next_base == "و" and DAMMA in marks)
            or (next_base in ("ي", YEH_BARREE) and KASRA in marks)
        ):
            if "madd_badal" not in phenomena:
                phenomena.append("madd_badal")

        # Qalqalah release on quiescent ق ط ب ج د
        if base in QALQALAH_RELEASE and SUKUN in marks:
            out.append(QALQALAH_RELEASE[base])

        # Trailing hamza_above / hamza_below attached to a carrier letter
        if HAMZA_ABOVE in marks and base not in ("ء", "أ", "إ", "ؤ", "ئ"):
            out.append("ء")
        elif HAMZA_BELOW in marks and base not in ("ء", "أ", "إ", "ؤ", "ئ"):
            out.append("ء")

    # Track last vowel for cross-word rules (e.g. Lafz al-Jalalah)
    last_v = prev_vowel
    for sym in reversed(out):
        if sym in ("a", "i", "u", "ā", "ī", "ū", "ɛ", "ē"):
            last_v = sym
            break

    phoneme_str = "".join(out)
    return WordPhonemes(word, phoneme_str, encode_phonemes(phoneme_str), phenomena), last_v


def warsh_g2p(
    aya_text: str,
    *,
    surah: Optional[int] = None,
    ayah: Optional[int] = None,
) -> Tuple[str, List[WordPhonemes]]:
    """
    Convert a KFGQPC Warsh v10 ayah string into:
      - full ayah phoneme string (using strictly tilawa-warsh-v1-48 symbols)
      - list of WordPhonemes (word_ar, phonemes, token_ids, detected Warsh phenomena)
    """
    cleaned = _strip_noise(aya_text)
    if not cleaned:
        return "", []
    words = cleaned.split(" ")
    word_entries: List[WordPhonemes] = []
    prev_vowel: Optional[str] = None
    for idx, w in enumerate(words):
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        wp, prev_vowel = _word_g2p(w, prev_vowel, nxt, surah=surah, ayah=ayah)
        if wp.phonemes:
            word_entries.append(wp)
    full_phonemes = "".join(w.phonemes for w in word_entries)
    return full_phonemes, word_entries
