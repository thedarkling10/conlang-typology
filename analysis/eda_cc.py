import os 
import json
import csv
import pandas as pd
import matplotlib.pyplot as plt
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

def get_args():
    parser = ArgumentParser(description = 'Exploratory data analysis on languages constructed by LLMs',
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

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_usable_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","all_lexicon_size_per_model.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "all_eda_overview.csv")

elif args.eda_data == 'ours':
    dir_proj = os.path.join("data", "limbi")
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_usable_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","our_lexicon_size_per_model.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "our_eda_overview.csv")

else:
    dir_proj = os.path.join("src","conlangcrafter", "output", "languages")
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', dir_proj))
    for name in os.listdir(path):
        list_of_langs.append(os.path.join(path, name))

    plots_save_path1 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_usable_per_model.png")
    plots_save_path2 = os.path.join(os.path.dirname(__file__),"..","figures","plots","cc_lexicon_size_per_model.png")
    csv_save_path = os.path.join(os.path.dirname(__file__),"..", "figures","csv", "cc_eda_overview.csv")


num_of_lang = 0
model_list = []

for lang_dir in list_of_langs:
    if os.path.isdir(lang_dir):
        lang = os.path.basename(lang_dir)
        num_of_lang+=1

        with open(os.path.join(lang_dir, "memory", "phonology", "phonology.txt"), encoding = "utf-8") as f:
            phonology = f.read()

        with open(os.path.join(lang_dir, "memory", "lexicon", "lexicon.csv"), encoding = "utf-8") as g:
            lexicon = g.read()

        lex_is_qa_report = '"overall_score"' in lexicon
        lex_rows = list(csv.reader(lexicon.splitlines()))
        lex_has_header = lex_rows[0][0] == "word"

        if lex_is_qa_report:
            lexicon_size = 0
        elif lex_has_header:
            lexicon_size = len(lex_rows) - 1
        else:
            lexicon_size = len(lex_rows)

        with open(os.path.join(lang_dir, "memory", "grammar", "grammar.txt"), encoding = "utf-8") as h:
            grammar = h.read()

        dictionar = json.load(open(os.path.join(lang_dir, "metadata.json")))
        model_list.append({
            "id": lang,
            "model": dictionar['model'],
            "has_consonants": "## Consonants" in phonology,
            "has_vowels":  "## Vowels" in phonology,
            "has_phonotactics": "## Phonotactics" in phonology,
            "has_suprasegmentals": "## Suprasegmentals" in phonology ,
            "has_word_shapes_and_lexical_statistics": "## Word Shapes and Lexical Statistics" in phonology,
            "phonology_length": len(phonology),
            "lexicon_is_qa_report" : lex_is_qa_report,
            "lexicon_has_header": lex_has_header,
            "lexicon_size": lexicon_size,
            "has_morphology": "## Morphology" in grammar,
            "has_syntax": "## Syntax" in grammar,
            "grammar_is_qa_report": '"overall_score"' in grammar,
        })


print('number of conlangs saved from hf:\n')
print(num_of_lang) #64 de limbi, cum e specificat pe hf

df = pd.DataFrame(model_list)
# print(df)
print('\nhow many conlangs belong to each model tested:\n')
print(df.value_counts('model'))

col_names = [
    "has_consonants",
    "has_vowels",
    "has_phonotactics",
    "has_suprasegmentals",
    "has_word_shapes_and_lexical_statistics",
]

print(df[col_names].sum())

print('\nhow many languages have every phonology section\n')
df["phonology_complete"] = df[col_names].all(axis = 1)
print(df["phonology_complete"].value_counts())

incomplete = df[df["phonology_complete"] == False]
print('\nthe langs with incomplete phonology\n')
print(incomplete[["id", "model", "phonology_length"]].sort_values("phonology_length"))

print('\n perceentage of valid langs for each model\n')
print(df.groupby("model")["phonology_complete"].mean())

print('\nhow many lexicons are qa reports\n')
print(df["lexicon_is_qa_report"].value_counts())

qa_report = df[df["lexicon_is_qa_report"] == True]
print('\nthe langs with a qa report instead of lexicon\n')
print(qa_report[["id", "model", "lexicon_size"]].sort_values("lexicon_size"))

valid_lex = df[df["lexicon_is_qa_report"] == False]
print('\nhow many valid lexicons have a header\n')
print(valid_lex["lexicon_has_header"].value_counts())

print('\nlexicon size for each model\n')
print(valid_lex.groupby("model")["lexicon_size"].describe())

print('\nlexicons with less than 100 words (the prompt asks for at least 100)\n')
print(valid_lex[valid_lex["lexicon_size"] < 100][["id", "model", "lexicon_size"]])

print('\nhow many gammars are complete (morphology+syntax and not a qa report)\n')
df["grammar_complete"] = df["has_morphology"] & df["has_syntax"] & (df["grammar_is_qa_report"] == False)
print(df["grammar_complete"].value_counts())

print('\nthe langs with incomplete grammar\n')
print(df[df["grammar_complete"] == False][["id", "model"]])

##limbi valide si cu lexicon si cu fonologia completa si grammar
df["usable"] = (df["phonology_complete"] == True) & (df["lexicon_is_qa_report"] == False) & (df["grammar_complete"] == True)

print('\nhow many langs are usable (complete phonology + valid lexicon + complete grammar)\n')
print(df["usable"].value_counts())

print('\nusable langs for each model\n')
print(df.groupby("model")["usable"].sum())

df.groupby("model")["usable"].sum().plot(kind = "bar")
plt.title("Usable languages per model")
plt.ylabel("number of languages")
plt.xticks(rotation = 0)
plt.savefig(plots_save_path1)
plt.show()

valid_lex.boxplot(column = "lexicon_size", by = "model")
plt.title("Lexicon size per model")
plt.suptitle("")
plt.ylabel("number of words")
plt.savefig(plots_save_path2)
plt.show()

df.to_csv(csv_save_path, index = False)