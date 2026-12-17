# Decizii – pipeline de generare (Irina)

Document de lucru: ce am decis, de ce, și ce limitări rezultă.
Erorile și reluările concrete sunt în `logs/generation_log.csv`.
Ultima actualizare: 16.12.2026.

---

## 1. Pe scurt

| Ce | Decizie |
|---|---|
| Pipeline | ConlangCrafter (MIT), copia din `src/conlangcrafter/` |
| Constrângere | `--custom-constraints "word order must be SOV (subject-object-verb)"` |
| Etape | `--steps phonology,grammar,lexicon,translation` |
| Temperatură | `1.0`, explicit, la toate modelele Gemini (Claude: vezi secțiunea 5) |
| QA | Activ, 10 iterații, praguri implicite (9 / 9 / 9 / 10) — **neschimbate** |
| Propoziții de tradus | Setul implicit din `configs/sentences_default.txt` (10 propoziții) — **neschimbat** |
| Pauze | 10 s (`--sleep-between-calls`, `--sleep-between-steps`, `--lexicon-extra-sleep`) în loc de 60 s; nu schimbă conținutul, doar timpul |
| Buget | **$0** pentru Gemini (doar nivelul gratuit, fără facturare activă) |
| Unde se salvează | `src/conlangcrafter/output/languages/<id>/` (ignorat de Git); la final se copiază în `data/raw/` |

Comanda de generare (din `src/conlangcrafter`):

```powershell
$env:PYTHONUTF8=1
uv run python src/run_pipeline.py --model <MODEL> --temperature 1.0 --steps phonology,grammar,lexicon,translation --custom-constraints "word order must be SOV (subject-object-verb)" --sleep-between-calls 10 --sleep-between-steps 10 --lexicon-extra-sleep 10
```

---

## 2. Mediul

| Ce | Valoare |
|---|---|
| Python | 3.14.8 (fixat de `.python-version`), instalat prin `uv python install 3.14` |
| Dependențe | `uv sync --locked` (exact versiunile din `uv.lock`) |
| Pachet adăugat | `anthropic` 2.21.0, prin `uv add anthropic` (modifică `pyproject.toml` și `uv.lock`) |
| Chei | În `src/conlangcrafter/.env` (ignorat de Git); niciodată în cod sau în chat |
| Windows | Se rulează cu `$env:PYTHONUTF8=1` (evită erori de encoding la simbolurile IPA) |

---

## 3. Modelele

### Folosite

| Model | Identificator exact | Tip | Cost | Cotă gratuită | Stare |
|---|---|---|---|---|---|
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | proprietar | $0 | 500 cereri/zi | limba 1 generată |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | proprietar | $0 | 500 cereri/zi | în generare (erori 503 repetate) |
| Claude Haiku 5.5 | `claude-haiku-5-5` | proprietar | plătit (vezi mai jos) | – | cod pregătit, necesită cheie + credit |

### Excluse și de ce

| Model | Motiv |
|---|---|
| `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3.5-flash`, `gemini-3.7-flash` | **Redirecționate automat** de Google către alt model (de la 1.12.2026). Datele ar fi fost etichetate greșit. |
| `gemini-4-argon` | Retras pe 15.12.2026 |
| `gemini-2.5-flash-lite` | Eroare 404: indisponibil pentru conturi noi |
| `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash` | Compatibile, dar doar **20 cereri/zi** gratuit; o limbă cere ~270 de apeluri |
| `gemini-4-carbon`, `gemini-4-neon`, `gemini-3.1-pro-preview` | Doar plătite |
| Modele `-latest` | Aliasuri care se schimbă în timp — rele pentru reproductibilitate |
| OpenAI, DeepSeek (Together), Grok | Decizie: fără plăți suplimentare; Grok nu e suportat de pipeline |
| Gemma 4 (`gemma-4-31b-it`, `gemma-4-26b-a4b-it`) | Open-access și gratuit (14 400 cereri/zi), dar necesită 2 modificări de cod (respinge setarea de thinking: eroare 400). **Decizie (16.12): nu se folosește; se folosește Claude Haiku 5.5.** |

### De ce Claude Haiku 5.5 (cel mai ieftin model Claude)

| Model Claude | Input / Output per 1M tokeni |
|---|---|
| **Claude Haiku 5.5** (`claude-haiku-5-5`) | **$0.10 / $0.50** (prompturi sub 100K tokeni) |
| Claude Haiku 4.5 (legacy) | $1 / $5 |
| Claude Sonnet 5.5 | $2 / $10 |
| Claude Opus 5.5 | $4 / $20 |

Sursa: pagina oficială de prețuri, platform.claude.com/docs/en/about-claude/pricing.
Promptul pipeline-ului are în medie ~2 000 de tokeni, deci se aplică tariful sub 100K.
Estimare pe limbă (din tokenii limbii de test): **~$0.25–$1** (gândirea modelului se plătește ca output).
Abonamentele Claude nu includ credit API: se plătește din creditul contului de pe platform.claude.com.

---

## 4. Modificări de cod (singurele)

| Fișier | Modificare | De ce |
|---|---|---|
| `src/llm_client.py` | Clasă nouă `LLMClientAnthropic` la finalul fișierului | Pipeline-ul nu avea suport pentru Claude |
| `src/run_pipeline.py` | Import + ramură `elif args.model.startswith('claude')` | Ca modelele `claude-...` să fie trimise la clientul nou |
| `pyproject.toml`, `uv.lock` | Dependența `anthropic` | Necesară pentru clientul Claude |
| `src/llm_client.py` (`LLMClientGemini._configure_client`) | Reîncercare automată a **aceleiași cereri** la erorile 429, 500, 502, 503, 504 (max 8 încercări; așteptări 5 s → 120 s) | Pipeline-ul original renunța la toată etapa la un singur 503; azi s-au pierdut ~165 de cereri din cota zilnică. Nu schimbă prompturile, parametrii sau QA-ul. Clientul Claude are deja reîncercare implicită în biblioteca `anthropic` (2 reîncercări). |
| `src/llm_client.py` (`LLMClientGemini.generate`) | **Corectură de bug:** bucățile (*parts*) răspunsului Gemini se lipesc în ordine; înainte se păstra doar ultima | Descoperit pe 16.12: `gemini-3.5-flash-lite` trimite unele răspunsuri în 2+ bucăți (ex. 206 bucăți la 178 de apeluri), iar codul original le arunca pe primele → fonologii, gramatici și lexicoane trunchiate (`2108beb3`, `c1aac757`, excluse). Verificat: `gemini-3.1-flash-lite` trimite mereu o bucată, deci limbile 3.1 **nu sunt afectate** și rezultatul pentru ele e identic. Testat cu un apel gratuit (2 bucăți lipite, 4 705 caractere, text complet). |

Nemodificate: prompturile, QA-ul, pragurile, lexiconul, traducerea, clienții Gemini/OpenAI/DeepSeek, `extract_wals_features.py`, scripturile colegilor.
Liniile adăugate sunt marcate cu comentariul `[conlang-typology / Irina]`.
Testat gratuit în modul `--debug`: rutarea `claude-haiku-5-5` funcționează (fonologie + gramatică).

---

## 5. Limitări (de spus la prezentare)

1. **Lipsesc ChatGPT și modelele open-access** (decizie de buget). Cerința din enunț nu e acoperită integral.
2. **Comparația directă cu articolul nu mai e posibilă**: `gemini-2.5-pro` și `gemini-2.5-flash` nu mai există (redirecționate).
3. **Temperatura la Claude**: Haiku 5.5 respinge valori non-implicite, deci rulează cu temperatura implicită a API-ului, nu cu `1.0` explicit.
4. **Setarea de thinking diferă**: Gemini primește `thinking_budget=1000` (setarea originală a pipeline-ului; documentația actuală nu garantează că modelele 3.x respectă valoarea), Claude gândește adaptiv.
5. **QA aproape niciodată nu trece** (praguri 9/10 și 10/10): pipeline-ul păstrează ultima versiune după 10 iterații.
6. **Erori 503** (servere Google suprasolicitate): pipeline-ul original nu reîncerca; am adăugat reîncercare automată (secțiunea 4). Dacă și reîncercările eșuează, etapa se reia cu `--language-id`.
7. **Reluarea etapei `translation`** retraduce toate cele 10 propoziții și rescrie `metadata.json`; facem copie de siguranță înainte (`output/backup/`).
8. **Generarea e stocastică**: aceeași comandă produce alte limbi. Reproducem procedura, nu rezultatul.
9. **Bug în pipeline-ul original** (răspunsuri Gemini în mai multe bucăți, trunchiate): corectat; primele 2 limbi pe 3.5 Flash-Lite au fost excluse din acest motiv, nu din cauza modelului. Detalii și dovezi: `logs/descoperire_bug_gemini_parts.md`. Posibil ca și articolul original să fi fost afectat la modelele care trimit răspunsuri în mai multe bucăți (nu putem verifica).
10. **Conexiune instabilă (hotspot de telefon)**: căderile de internet au întrerupt etape; acestea au fost reluate cu `--language-id` (etapa se reia de la început, cu același prompt).

---

## 6. Verificarea „usable” cu `eda_cc.py` (scriptul colegei C, nemodificat)

Probleme dacă e rulat direct în repository:
- **suprascrie rezultatele colegei** aflate în Git (`results/csv/eda_overview.csv`, două PNG-uri);
- citește **toate** limbile din `src/conlangcrafter/output/languages/` și se oprește cu eroare la o limbă incompletă;
- are nevoie de `matplotlib`, care nu e în dependențele proiectului;
- `plt.show()` deschide ferestre și blochează rularea.

Soluția (fără nicio modificare a scriptului): rulare pe o **copie identică** (verificată cu hash), într-un folder separat cu aceeași structură, care conține **doar limbile complete generate de noi**:

```
<folder_temporar>/our_scripts/eda_cc.py                       (copie)
<folder_temporar>/our_scripts/results/csv/  results/plots/    (rezultatele noastre)
<folder_temporar>/conlangcrafter/output/languages/<id>/       (doar limbile noastre complete)
```

```powershell
$env:MPLBACKEND = "Agg"      # graficele se salvează în fișiere, fără ferestre
cd <folder_temporar>\our_scripts
uv run --project <repo>\src\conlangcrafter --with matplotlib python eda_cc.py
```

`--with matplotlib` adaugă pachetul doar pentru această rulare, fără să modifice dependențele proiectului.
Criteriul „usable” al scriptului: fonologie completă (5 secțiuni) + lexicon care nu e raport QA + gramatică completă (Morphology + Syntax, nu raport QA). Scriptul **nu** impune pragul de 100 de intrări; doar le afișează separat pe cele sub 100.

Rezultat la 16.12: `ee4c2691` (gemini-3.1-flash-lite) → **usable** (lexicon 105).

---

## 7. Rulări

| ID | Model | Rezultat | Observații |
|---|---|---|---|
| `ee4c2691` | gemini-3.1-flash-lite | **completă**: fonologie, gramatică, lexicon (105), 10/10 traduceri | 503 la prop. 6 (încercarea 1) și la prop. 10 (încercarea 2); prop. 1–9 în `translation_individual_incremental.json`, prop. 10 în `translation.json` (tradusă separat cu `--translation-sentence`, același prompt și QA); copii în `output/backup/ee4c2691_incercare1/` și `_incercare2/` |
| `ad77c281` | gemini-3.5-flash-lite | eșec la primul apel (503) | folder gol mutat în `output/failed/` |
| `244e7717` | gemini-3.5-flash-lite | eșec la primul apel (503) | folder gol mutat în `output/failed/` |
| `29591ec7` | gemini-3.5-flash-lite | eșec la primul apel (503) | folder gol mutat în `output/failed/`; reîncercare programată după 15 min |
| `d39cc40f` | gemini-3.5-flash-lite | eșec la primul apel (503) | a 4-a încercare; urmează reîncercări automate la 20 min (max 6), înregistrate în jurnal |
| `cee8dac5` | gemini-3.5-flash-lite | **completă**: fonologie 5/5, gramatică (declară SOV), lexicon (105), 10/10 traduceri | prima limbă 3.5 generată cu corectura bucăților; 69 apeluri, ~12 min |
| `c1aac757` | gemini-3.5-flash-lite | **exclusă (bug pipeline)**: gramatică 177 caractere, lexicon 1 rând | cauza: bucăți de răspuns pierdute (vezi secțiunea 4); mutată în `output/failed/` |
| `2108beb3` | gemini-3.5-flash-lite | **exclusă (bug pipeline, descoperit ulterior)**; inițial notată „calitate slabă”: fonologia e doar o listă de cuvinte (fără secțiunile cerute), gramatica are 3 rânduri (fără Morphology/Syntax), lexiconul (103) are coloanele decalate; 10/10 traduceri | fonologie la 17:35 (seria B, după 503 repetate); internetul a căzut la gramatică, reluată la 19:38 cu `--language-id`; QA nu a oprit conținutul trunchiat. **Păstrată ca rezultat real** (nu ascundem eșecurile de calitate) |
| `70db406f` | gemini-3.5-flash-lite | eșec în fonologie (503 persistent, după 13 apeluri; reîncercările automate epuizate) | mutat în `output/failed/`; **decizie: reluare mâine dimineață**, serverele 3.5 Flash-Lite au fost suprasolicitate toată după-amiaza |
| `16731c2a` | gemini-3.1-flash-lite | fonologie, gramatică, lexicon (110) OK; **traducerea mâine după 10:00** | 59 apeluri; rulat intenționat fără `translation` azi (cota rămasă nu ajungea pentru ~200 de apeluri de traducere) |
| `6fc61b38` | gemini-3.1-flash-lite | fonologie, gramatică, lexicon (~100) OK; **traducerea mâine după 10:00** | 68 apeluri |
| (în curs) | claude-haiku-4-5 | până la 2 limbi, generate una după alta | buget total Claude limitat la $20 (script local, oprire automată) |
| `f5d59157` | claude-haiku-4-5 | **completă**: fonologie, gramatică (foarte lungă, ~50 000 caractere), lexicon (97), 10/10 traduceri | gramatica întreruptă de 2 ori de căderea internetului și reluată; **cost total ~$11.52**, din care ~$2.48 pierduți la căderi |
| `f83f4d38` | claude-haiku-5-5 | **completă**: lexicon (111), 10/10 traduceri | ~$0.71 |
| `0a54335d` | claude-haiku-5-5 | **completă**: lexicon (109), 10/10 traduceri | ~$0.66 |
| `12f5de55` | claude-haiku-5-5 | **completă**: fonologie, gramatică, lexicon (113), 10/10 traduceri | traducerile întrerupte de căderea internetului (hotspot) la 17:46, reluate cu `--language-id` la 19:38 |
| `e5b70699` | claude-haiku-5-5 | **completă**: fonologie, gramatică, lexicon (108), 10/10 traduceri | 241 apeluri, ~2 h, **cost real $0.74**; QA gramatică și lexicon nu au atins pragul (continuat, comportament original). Glosările amestecă segmentare, glosă și traducere liberă în același câmp | fără `--temperature` (Haiku 5.5 nu acceptă); tokenii exacți ai fiecărui apel sunt în log |
