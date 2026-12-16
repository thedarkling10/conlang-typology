#Long and short variants of the same vowel are always counted once, nasalized vowels do not add to the inventory as long as a non-nasalized counterpart occurs, and so on.
#These are its height (roughly, how open the jaw needs to be to make the vowel), its position in a front-to-back dimension (roughly, whether the tongue needs to be pushed 
#forward, remain more or less in the position in which it rests during normal breathing, or be pulled toward the back of the mouth for that vowel), and the lip position 
#(whether the lips are pushed forward and narrowed or not)
# fragmente din wals despre cum se numara vowel qualitirs

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import unicodedata
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

def get_args():
    parser = ArgumentParser(description = 'Analyzing the phonology of languages constructed byLLMs',
                            formatter_class = ArgumentDefaultsHelpFormatter)
    #ours all sau conlangcrafter :)
    parser.add_argument('--eda-data', default = 'conlangcrafter', help = 'Selects which data to analyze (None = the data from the ConlangCrafter paper)')
    return parser.parse_args()

args = get_args()

list_of_langs = []
if args.eda_data == 'all':
    dir_proj = os.path.join("data", "limbi") #presupunand ca aici vor fi salvate
    path = os.path.abspath(os.path.join(os.path.dirname(__file__),'..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    dir_proj = os.path.join("src","conlangcrafter", "output", "languages")
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    eda = pd.read_csv(os.path.join(os.path.dirname(__file__),"..", "figures", "csv", "all_eda_overview.csv"), dtype = {"id": str})

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_consonants_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_cv_ratio_per_model.png")
    plots_save_path3 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_1A_generated_vs_wals.png")
    plots_save_path4 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_2A_generated_vs_wals.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "all_phonology_inventory.csv")

elif args.eda_data == 'ours':
    dir_proj = os.path.join("data", "limbi")
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    eda = pd.read_csv(os.path.join(os.path.dirname(__file__),"..", "figures", "csv", "our_eda_overview.csv"), dtype = {"id": str})

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_consonants_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_cv_ratio_per_model.png")
    plots_save_path3 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_1A_generated_vs_wals.png")
    plots_save_path4 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_2A_generated_vs_wals.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "our_phonology_inventory.csv")

else:
    dir_proj = os.path.join("src","conlangcrafter", "output", "languages")
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    eda = pd.read_csv(os.path.join(os.path.dirname(__file__),"..", "figures", "csv", "cc_eda_overview.csv"), dtype = {"id": str})

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_consonants_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_cv_ratio_per_model.png")
    plots_save_path3 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_1A_generated_vs_wals.png")
    plots_save_path4 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_2A_generated_vs_wals.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "cc_phonology_inventory.csv")

results = []

usable_ids = []
for i in range(len(eda)):
    if eda["usable"][i] == True:
        usable_ids.append(eda["id"][i])

marks_to_remove = [
    "\u02D0","\u02D1", "\u0306", #lungime long, half long, extra short
    "\u0303", #nazaliizare
    "\u0324", "\u0330", "\u0325", #fonatie breathy, creakt, voiceless
    "\u02E4", "\u02E0", #faringalizare velarizare
    "\u0301", "\u0300", "\u0304", "\u0302", "\u030C", #tonuri scrise pe vocala
]

def get_sounds(table_text):
    table_lines = []
    for line in table_text.splitlines():
        if line.strip().startswith("|"):
            table_lines.append(line)

    sounds = []
    for i in range(len(table_lines)):
        if "---" in table_lines[i]:
            continue

        line = table_lines[i]
        if i + 1 < len(table_lines) and "---" in table_lines[i+1]:
            continue

        cells = line.split("|")
        for cell in cells[2:]:
            for sound in cell.split():
                sound = sound.strip("/[]()*,")
                if sound != "" and sound != "-" and sound != "—" and sound != "<br>":
                    sounds.append(sound)

    return set(sounds)

def consonant_category(n):
    if n <= 14:
        return "Small"
    elif n <= 18:
        return "Moderately small"
    elif n <= 25:
        return "Average"
    elif n <= 33:
        return "Moderately large"
    else:
        return "Large"

def vowel_category(n):
    if n <= 4:
        return "Small"
    elif n <= 6:
        return "Average"
    else:
        return "Large"

for lang_dir in list_of_langs:
    if os.path.isdir(lang_dir):
        lang = os.path.basename(lang_dir)
        if lang not in usable_ids:
            continue

        with open(os.path.join(lang_dir, "memory", "phonology", "phonology.txt"), encoding = "utf-8") as f:
            phonology = f.read()

        if "## Consonants" not in phonology or "## Vowels" not in phonology:
            continue

        dictionar = json.load(open(os.path.join(lang_dir, "metadata.json")))
        consonant_text = phonology.split("## Consonants")[1].split("## Vowels")[0]
        vowel_text = phonology.split("## Vowels")[1].split("## Phonotactics")[0]

        consonants = get_sounds(consonant_text)
        vowels = get_sounds(vowel_text)

        vq = set()
        for v in vowels:
            v = unicodedata.normalize("NFD", v)
            for mark in marks_to_remove:
                v = v.replace(mark, "")
            v = unicodedata.normalize("NFC", v)
            vq.add(v)

        results.append({
            "id": lang,
            "model": dictionar['model'],
            "Consonant Inventories": len(consonants),
            "Vowel Quality Inventories": len(vq),
            "CV ratio": round(len(consonants) / len(vq), 2),
            "1A": consonant_category(len(consonants)),
            "2A":   vowel_category(len(vq)),
        })

df = pd.DataFrame(results)
df.to_csv(csv_save_path, index = False)

print('\nnumber of usable langs\n')
print(len(df))

print('\nconsonants, vowels and C/V ratio for each lang\n')
print(df)

print('\naverage for each model\n')
print(df.groupby("model")[["Consonant Inventories", "Vowel Quality Inventories"]].mean())
print(df.groupby("model")[["CV ratio"]].mean())

print('\naverage for all usable langs\n')
print(df[["Consonant Inventories", "Vowel Quality Inventories"]].mean())
print(df[["CV ratio"]].mean())


df.boxplot(column = "Consonant Inventories", by = "model")
plt.title("Number of consonants per model")
plt.suptitle("")
plt.ylabel("number of consonants")
plt.savefig(plots_save_path1)
plt.show()

df.boxplot(column = "CV ratio", by = "model")
plt.title("Consonant/vowel ratio per model")
plt.suptitle("")
plt.ylabel("C/V ratio")
plt.savefig(plots_save_path2)
plt.show()

#update cu nr noi ale alexandrei, daca s au mai modificat
categories_1A = ["Small", "Moderately small", "Average", "Moderately large", "Large"]
categories_2A = ["Small", "Average", "Large"]
wals_1A = [89, 122, 201, 94, 57]
wals_2A =[93, 287, 184]

generated_1A = []
wals_1A_percent = []
for i in range(len(categories_1A)):
    category = categories_1A[i]
    num = (df["1A"] == category).sum()
    generated_1A.append(num / len(df) * 100)
    wals_1A_percent.append(wals_1A[i] / sum(wals_1A) * 100)

compare_1A = pd.DataFrame({"generated": generated_1A, "WALS": wals_1A_percent}, index = categories_1A)

print('\npercentage of consonant inventories 1A: generated vs WALS\n')
print(compare_1A.round(1))

generated_2A = []
wals_2A_percent = []
for i in range(len(categories_2A)):
    category = categories_2A[i]
    how_many = (df["2A"] == category).sum()
    generated_2A.append(how_many / len(df) * 100)
    wals_2A_percent.append(wals_2A[i] / sum(wals_2A) * 100)

compare_2A = pd.DataFrame({"generated": generated_2A, "WALS": wals_2A_percent}, index = categories_2A)

print('\npercentage of vowel quality inventories 2A: generated vs WALS\n')
print(compare_2A.round(1))

compare_1A.plot(kind = "bar")
plt.title("Consonant inventories WALS 1A: generated vs natural languages")
plt.ylabel("% of languages")
plt.xticks(rotation = 0)
plt.savefig(plots_save_path3)
plt.show()

compare_2A.plot(kind = "bar")
plt.title("Vowel quality inventories WALS 2A: generated vs natural languages")
plt.ylabel("% of languages")
plt.xticks(rotation = 0)
plt.savefig(plots_save_path4)
plt.show()