import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WALS_DIR = ROOT / "data" / "wals"
OUT_DIR = ROOT / "analysis" / "wals_baseline"

FEATURES = {
    "consonants": "1A",
    "vowels": "2A",
    "tone": "13A",
    "fusion": "20A",
    "affixation": "26A",
    "genders": "30A",
    "cases": "49A",
    "numeral_classifiers": "55A",
    "word_order": "81A",
    "adposition": "85A",
    "genitive": "86A",
    "adjective": "87A",
    "relative_clause": "90A",
    "alignment": "98A",
    "polar_questions": "116A",
}
NAMES = list(FEATURES) + ["valence"]

VALENCE_ABSENT = {
    "107A": "Absent",
    "109A": "No applicative construction",
    "111A": "Neither",
}


def read_csv(file_name):
    with open(WALS_DIR / file_name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_wals_values():
    code_names = {row["ID"]: row["Name"] for row in read_csv("codes.csv")}
    values = {}
    for row in read_csv("values.csv"):
        language = values.setdefault(row["Language_ID"], {})
        language[row["Parameter_ID"]] = code_names.get(row["Code_ID"])
    return values


def valence_value(language):
    parts = []
    for wals_id, absent_name in VALENCE_ABSENT.items():
        value = language.get(wals_id)
        if value is None:
            parts.append("?")
        elif value == absent_name:
            parts.append("no")
        else:
            parts.append("yes")
    if parts == ["?", "?", "?"]:
        return None
    return "passive=%s applicative=%s causative=%s" % tuple(parts)


def build_table():
    wals_values = load_wals_values()
    language_names = {row["ID"]: row["Name"] for row in read_csv("languages.csv")}
    table = []
    for language_id, language in wals_values.items():
        values = [language.get(wals_id) for wals_id in FEATURES.values()]
        values.append(valence_value(language))
        table.append(
            {
                "id": language_id,
                "name": language_names.get(language_id, ""),
                "values": values,
                "coverage": sum(v is not None for v in values),
            }
        )
    return table


def save_table(table):
    with open(OUT_DIR / "wals_16features.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["language_id", "name"] + NAMES + ["coverage"])
        for row in table:
            cells = ["" if v is None else v for v in row["values"]]
            writer.writerow([row["id"], row["name"]] + cells + [row["coverage"]])


def print_coverage(table):
    print("Languages with at least 1 of the 16 features:", sum(r["coverage"] >= 1 for r in table))
    print("Languages with at least 8 of the 16 features:", sum(r["coverage"] >= 8 for r in table))
    print("Languages with all 16 features:", sum(r["coverage"] == 16 for r in table))
    print("Languages per feature:")
    for i, name in enumerate(NAMES):
        print("  ", name, sum(r["values"][i] is not None for r in table))


def save_sov_reference(table):
    word_order = NAMES.index("word_order")
    sov_languages = [r for r in table if r["values"][word_order] == "SOV"]
    print("Languages with SOV:", len(sov_languages))
    with open(OUT_DIR / "sov_reference.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "value", "count_sov", "share_sov", "count_all"])
        for i, name in enumerate(NAMES):
            if name == "word_order":
                continue
            in_sov = Counter(r["values"][i] for r in sov_languages if r["values"][i] is not None)
            in_all = Counter(r["values"][i] for r in table if r["values"][i] is not None)
            total_sov = sum(in_sov.values())
            for value in sorted(in_all):
                share = round(in_sov[value] / total_sov, 3) if total_sov else ""
                writer.writerow([name, value, in_sov[value], share, in_all[value]])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table()
    save_table(table)
    print_coverage(table)
    save_sov_reference(table)


if __name__ == "__main__":
    main()
