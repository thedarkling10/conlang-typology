# Descoperire: bug în ConlangCrafter – răspunsuri Gemini trunchiate

**Data:** 16.12.2026 · **Găsit de:** Irina (generarea limbilor SOV)

## Pe scurt
Pipeline-ul ConlangCrafter (codul original al articolului) **pierdea o parte din răspunsul modelului** când Gemini trimitea răspunsul în mai multe bucăți. Rezultatul: limbi cu gramatica și lexiconul trunchiate, care păreau „eșecuri ale modelului”, dar erau de fapt **eroarea pipeline-ului**.

## Cum am observat
Primele două limbi pe `gemini-3.5-flash-lite` aveau:
- gramatica de doar **126 / 177 de caractere**, începând în mijlocul unui cuvânt (`̀ xwátn̩̂ kʼáltʂi …`), fără secțiunile `## Morphology` / `## Syntax`;
- fonologia redusă la o listă de cuvinte, fără secțiunile cerute;
- lexiconul cu coloanele decalate, respectiv cu **un singur rând**.

Pipeline-ul raporta totuși „Language generation completed!”.

## Cauza
În `src/conlangcrafter/src/llm_client.py`, metoda `LLMClientGemini.generate`:

```python
for part in response.candidates[0].content.parts:
    ...
    else:
        response_text = part.text.strip()   # suprascrie la fiecare bucată → rămâne doar ULTIMA
```

API-ul Gemini poate returna textul în **mai multe bucăți (`parts`)**. Codul le suprascria una pe alta și păstra doar ultima.

## Dovada (numărate din jurnalele generării)

| Limbă | Model | Apeluri | Bucăți de text primite | Afectată? |
|---|---|---|---|---|
| `2108beb3` | gemini-3.5-flash-lite | 115 | 147 | **da** |
| `c1aac757` | gemini-3.5-flash-lite | 178 | 206 | **da** |
| `16731c2a` | gemini-3.1-flash-lite | 59 | 59 | nu (1 bucată / apel) |
| `ee4c2691` | gemini-3.1-flash-lite | 353 | 350 | nu (unele apeluri au dat eroare 503, fără răspuns) |

## Corectura
Bucățile se lipesc în ordine (`"".join(...)`). Pentru răspunsurile într-o singură bucată rezultatul e **identic** cu cel original, deci limbile generate pe 3.1 Flash-Lite și pe Claude rămân valide.
Testat cu un apel gratuit pe `gemini-3.5-flash-lite`: răspuns în 2 bucăți → lipite → 4 705 caractere, cu ambele secțiuni cerute.
Liniile modificate sunt marcate cu `[conlang-typology / Irina]`.

## Ce am făcut cu datele
- `2108beb3` și `c1aac757` sunt **excluse** (mutate în `src/conlangcrafter/output/failed/`), pentru că nu reflectă calitatea modelului.
- Limbile noi pe 3.5 Flash-Lite sunt generate cu codul corectat.

## De ce contează (pentru prezentare)
- Un model poate părea „mai slab” doar pentru că **pipeline-ul de evaluare** îi pierde răspunsurile, și nu pentru că modelul ar fi mai slab.
- Modelele mai noi (care trimit răspunsul în bucăți) sunt dezavantajate de codul original.
- Nu putem verifica dacă limbile din articolul original au fost afectate (modelele lor nu mai sunt disponibile), dar e o întrebare legitimă.
- Lecție metodologică: rezultatul „usable / not usable” trebuie verificat manual pe câteva exemple înainte de a fi atribuit modelului.
