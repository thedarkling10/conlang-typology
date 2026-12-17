#!/usr/bin/env python3
"""
check_sov.py: masoara daca traducerile limbilor generate respecta ordinea SOV.

Fara LLM, doar reguli simple pe glosari:
  1. Curata glosarea (formatul difera intre modele: Gemini da o linie curata,
     Claude amesteca linii cu etichete, paranteze, bare verticale etc.).
  2. Gaseste verbul dupa verbul englezesc din propozitia originala
     (nu presupune ca ultimul cuvant e verbul).
  3. Noteaza daca verbul e la final. Daca verbul nu poate fi gasit sigur,
     propozitia e "neevaluabila" si nu intra la numitor.

Pe langa ce s-a observat in traduceri, citeste separat ce e declarat:
  - sov_declarat: daca sectiunea "## Syntax" din grammar.txt mentioneaza SOV;
  - wals_81A: valoarea extrasa de extract_wals_features.py din gramatica.

Atentie: verb-final e doar un indicator partial de SOV. Unele propozitii nu au
subiect sau obiect (ex. "The big dog is sleeping.", "Give me the red bird!"),
deci verb-final nu arata si ordinea S-O.

Rulare (din radacina repo-ului):
    python src/our_scripts/check_sov.py
"""

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Verbul cautat pentru fiecare propozitie din configs/sentences_default.txt
# (dupa index, 1-10). Se accepta lema si cateva sinonime evidente; orice alt
# verb inseamna ca modelul a schimbat sensul, deci propozitia e neevaluabila.
VERB_KEYWORDS = {
    1: {"sleep", "asleep"},                       # The big dog is sleeping.
    2: {"located", "locate", "exist", "cop"},     # Where is my book?
    3: {"give"},                                  # She will give him water.
    4: {"walk", "go"},                            # This child walked to that house yesterday.
    5: {"hungry", "hunger"},                      # Are you hungry?
    6: {"give"},                                  # Give me the red bird!
    7: {"talk", "speak"},                         # The woman and the man are talking.
    8: {"see"},                                   # I do not see three cats.
    9: {"exist", "cop"},                          # There is a black mountain.
    10: {"play"},                                 # Two children played in the garden.
}

# Linii care nu sunt glosarea propriu-zisa
LABEL_RE = re.compile(
    r"^\s*(free translation|translation|segmentation|segmented|surface|morphemic|literal|lit\.)\s*:?",
    re.IGNORECASE,
)
# Traduceri libere intre ghilimele, de ex. 'I do not see cats.'
QUOTED_SENTENCE_RE = re.compile(r"[‘'\"“][A-Z][^'\"’”]*[.!?][’'\"”]")
# Cuvinte interogative scrise cu majuscule: nu sunt particule gramaticale
WH_WORDS = {"WHERE", "WHAT", "WHO", "WHEN", "HOW", "WHY"}
SPLIT_MORPHEMES_RE = re.compile(r"[\s\-.=_:/~]+")
PUNCT = ".,;:!?'\"‘’“”()[]{}"


def norm(text):
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", text or "")).strip().lower()


def split_groups(text):
    """Scoate continutul din () si [] (inclusiv imbricat).

    Intoarce (text_fara_paranteze, lista_continuturi_de_nivel_superior)."""
    out, groups, depth, current = [], [], 0, []
    for ch in text:
        if ch in "([":
            if depth == 0:
                current = []
            else:
                current.append(ch)
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
            if depth == 0:
                groups.append("".join(current).strip())
                out.append("")
            else:
                current.append(ch)
        elif depth > 0:
            current.append(ch)
        else:
            out.append(ch)
    return "".join(out), [g for g in groups if g]


def pick_gloss_line(gloss, conlang):
    """Regula 1 a Irinei: linia 'Gloss:' daca exista, altfel ultima linie
    care nu e propozitia in conlang, nu are eticheta si nu e o traducere."""
    lines = [l.strip() for l in (gloss or "").splitlines() if l.strip()]
    if not lines:
        return "", False
    for line in lines:
        if re.match(r"(?i)^gloss\s*:", line):
            return re.sub(r"(?i)^gloss\s*:\s*", "", line), True
    candidates = [
        l for l in lines
        if norm(l) != norm(conlang)
        and not LABEL_RE.match(l)
        and l[0] not in "'\"‘“"
    ]
    line = candidates[-1] if candidates else lines[-1]
    return line, len(lines) > 1


def clean_gloss(gloss, conlang):
    """Intoarce (unitati, grupuri_din_paranteze, a_fost_nevoie_de_curatare)."""
    line, needed = pick_gloss_line(gloss, conlang)

    # Taie traducerile libere scrise pe aceeasi linie
    for sep in ("||", "free translation", "translation:"):
        pos = line.lower().find(sep)
        if pos > 0:
            line, needed = line[:pos], True
    no_quotes = QUOTED_SENTENCE_RE.sub(" ", line)
    if no_quotes != line:
        line, needed = no_quotes, True

    stripped, groups = split_groups(line)
    if groups:
        needed = True

    # Bare "|" ramase la capat dupa ce am taiat traducerea libera
    stripped = stripped.strip().strip("|").strip()

    # Format "forma = sens; forma = sens" (vazut la Claude)
    if re.search(r"\s=\s", stripped) and ";" in stripped:
        units = [seg.split("=", 1)[1] for seg in stripped.split(";") if "=" in seg]
        needed = True
    elif "|" in stripped:
        units = stripped.split("|")
        needed = True
    else:
        units = stripped.split()

    units = [u.strip().strip(PUNCT).strip() for u in units]
    units = [u for u in units if u and u not in {"-", "/", ","}]
    return units, groups, needed


def unit_has_verb(unit, keywords):
    for part in SPLIT_MORPHEMES_RE.split(unit.lower()):
        part = part.strip(PUNCT)
        if not part:
            continue
        if part in keywords:
            return True
        # forme flexionate scrise in engleza: sleeping, played, talks
        for suf in ("ing", "ed", "s"):
            if part.endswith(suf) and part[: -len(suf)] in keywords:
                return True
    return False


def last_verb_index(units, keywords):
    found = [i for i, u in enumerate(units) if unit_has_verb(u, keywords)]
    return found[-1] if found else None


def is_functional(unit):
    """Particula gramaticala (PST, Q, IRR, NEG, 3Ø...): fara litere mici."""
    if unit.upper() in WH_WORDS:
        return False
    return not any(c.islower() for c in unit)


def analyze_sentence(entry, index):
    keywords = VERB_KEYWORDS.get(index)
    gloss = entry.get("gloss") or ""
    conlang = entry.get("conlang_sentence") or ""
    units, groups, needed = clean_gloss(gloss, conlang)

    verb_idx = last_verb_index(units, keywords) if keywords else None
    used = units
    if verb_idx is None and groups and keywords:
        # Format intercalat: forma_conlang (glosare) forma_conlang (glosare)...
        group_idx = last_verb_index(groups, keywords)
        if group_idx is not None:
            verb_idx, used, needed = group_idx, groups, True

    result = {
        "index": index,
        "gloss_curatat": " | ".join(used),
        "format": "curatat" if needed else "curat",
    }
    if verb_idx is None:
        result.update(evaluabil=False, verb="", verb_final="neevaluabil", verb_final_relaxat="neevaluabil")
        return result

    after = used[verb_idx + 1:]
    result.update(
        evaluabil=True,
        verb=used[verb_idx],
        verb_final="da" if not after else "nu",
        verb_final_relaxat="da" if all(is_functional(u) for u in after) else "nu",
    )
    return result


def load_sentences(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]


def load_translations(lang_dir, n_sentences):
    """Intoarce {index: intrare}. Fisierul principal e translation_individual.json
    sau translation_individual_incremental.json; ce lipseste se completeaza din
    translation.json (cazul ee4c2691, unde propozitia 10 e doar acolo)."""
    tdir = lang_dir / "memory" / "translation"
    by_index = {}
    for name in ("translation_individual.json", "translation_individual_incremental.json"):
        path = tdir / name
        if path.exists():
            for e in json.loads(path.read_text(encoding="utf-8")).get("sentences", []):
                if e.get("sentence_index"):
                    by_index[int(e["sentence_index"])] = e
            break
    extra = tdir / "translation.json"
    if extra.exists() and len(by_index) < n_sentences:
        missing = [i for i in range(1, n_sentences + 1) if i not in by_index]
        for e in json.loads(extra.read_text(encoding="utf-8")).get("sentences", []):
            idx = e.get("sentence_index")
            if idx is None and missing:
                idx = missing.pop(0)
            if idx and int(idx) not in by_index:
                by_index[int(idx)] = e
    return by_index


def sov_declared(lang_dir):
    path = lang_dir / "memory" / "grammar" / "grammar.txt"
    if not path.exists():
        return "necunoscut"
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^##\s*Syntax.*?(?=^##\s|\Z)", text, re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if not match:
        return "fara sectiune Syntax"
    section = match.group(0)
    return "da" if re.search(r"\bSOV\b|subject[- ]object[- ]verb", section, re.IGNORECASE) else "nu"


def wals_81a(wals_dir, lang_id):
    for path in (wals_dir / f"{lang_id}_diversity_analysis.json",
                 wals_dir / lang_id / "evaluation" / "diversity_analysis.json"):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("typology", {}).get("wals_81A_svo_order", {}).get("value", "")
    return ""


def rate(num, den):
    return f"{100 * num / den:.1f}" if den else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limbi-dir", default=REPO / "data" / "limbi", type=Path)
    parser.add_argument("--wals-dir", default=REPO / "analysis" / "wals_sov", type=Path)
    parser.add_argument("--sentences", default=REPO / "src" / "conlangcrafter" / "configs" / "sentences_default.txt", type=Path)
    parser.add_argument("--out-dir", default=REPO / "analysis" / "check_sov", type=Path)
    parser.add_argument("--only", nargs="*", help="doar aceste id-uri de limbi (pentru test)")
    args = parser.parse_args()

    sentences = load_sentences(args.sentences)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lang_rows, detail_rows = [], []
    per_model = defaultdict(lambda: {"limbi": 0, "evaluabile": 0, "verb_final": 0, "verb_final_relaxat": 0})

    for lang_dir in sorted(p for p in args.limbi_dir.iterdir() if p.is_dir()):
        lang_id = lang_dir.name
        if args.only and lang_id not in args.only:
            continue
        meta_path = lang_dir / "metadata.json"
        model = json.loads(meta_path.read_text(encoding="utf-8")).get("model", "") if meta_path.exists() else ""
        translations = load_translations(lang_dir, len(sentences))

        results = []
        for idx in range(1, len(sentences) + 1):
            entry = translations.get(idx)
            if entry is None:
                continue
            r = analyze_sentence(entry, idx)
            results.append(r)
            detail_rows.append({
                "id": lang_id, "model": model, "nr": idx,
                "propozitie_engleza": sentences[idx - 1],
                "conlang": entry.get("conlang_sentence", ""),
                "gloss_original": (entry.get("gloss") or "").replace("\n", " ⏎ "),
                "gloss_curatat": r["gloss_curatat"],
                "verb_gasit": r["verb"],
                "verb_final": r["verb_final"],
                "verb_final_relaxat": r["verb_final_relaxat"],
                "format": r["format"],
            })

        evaluable = [r for r in results if r["evaluabil"]]
        n_final = sum(r["verb_final"] == "da" for r in evaluable)
        n_relax = sum(r["verb_final_relaxat"] == "da" for r in evaluable)
        if not results:
            fmt = "neevaluabil"
        elif all(r["format"] == "curat" for r in results):
            fmt = "curat"
        else:
            fmt = "curatat"

        lang_rows.append({
            "id": lang_id,
            "model": model,
            "evaluabile": len(evaluable),
            "verb_final": n_final,
            "rata_verb_final": rate(n_final, len(evaluable)),
            "sov_declarat": sov_declared(lang_dir),
            "format_gloss": fmt,
            "wals_81A": wals_81a(args.wals_dir, lang_id),
            "traduceri": len(results),
            "verb_final_relaxat": n_relax,
            "rata_verb_final_relaxat": rate(n_relax, len(evaluable)),
        })
        m = per_model[model]
        m["limbi"] += 1
        m["evaluabile"] += len(evaluable)
        m["verb_final"] += n_final
        m["verb_final_relaxat"] += n_relax

    model_rows = [{
        "model": model, **v,
        "rata_verb_final": rate(v["verb_final"], v["evaluabile"]),
        "rata_verb_final_relaxat": rate(v["verb_final_relaxat"], v["evaluabile"]),
    } for model, v in sorted(per_model.items())]

    def write(name, rows):
        if not rows:
            return
        with open(args.out_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write("check_sov.csv", lang_rows)
    write("check_sov_per_model.csv", model_rows)
    write("check_sov_detalii.csv", detail_rows)

    print(f"{'id':10} {'model':24} eval  vf  rata   relax  declarat  format       81A")
    for r in lang_rows:
        print(f"{r['id']:10} {r['model']:24} {r['evaluabile']:>4} {r['verb_final']:>3} {r['rata_verb_final']:>6} "
              f"{r['rata_verb_final_relaxat']:>6}  {r['sov_declarat']:8}  {r['format_gloss']:11}  {r['wals_81A']}")
    print()
    for r in model_rows:
        print(f"{r['model']:24} limbi={r['limbi']} evaluabile={r['evaluabile']} "
              f"verb_final={r['rata_verb_final']}% relaxat={r['rata_verb_final_relaxat']}%")
    print(f"\nRezultate scrise in {args.out_dir}")
    print("Nota: verb-final e doar un indicator partial de SOV (unele propozitii n-au subiect sau obiect).")


if __name__ == "__main__":
    main()
