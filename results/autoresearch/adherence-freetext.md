# Prompt adherence guardrail

Genre agreement is CLAP-based (the audio vector's nearest genre text), so it is biased toward CLAP-heavy blends; it is a guardrail, not a selection criterion.

200 descriptive prompts (seed 0, chance genre agreement 0.083), 20 synthetic prompts. First config is the overlap reference. Regenerate: `python -m experiments.autoresearch.prompt_adherence --configs experiments/autoresearch/configs/{ft-std-prompt,adh-union-l0.95,adh-union-ms0.4}.yaml --out <file>`.

| config | routes (all) | genre agr@10 | pop median@5 | artist uniq@5 | overlap@10 |
|---|---|---|---|---|---|
| ft-std-prompt | {'none': 140, 'tfidf': 80} | 0.325 | 11747 | 0.922 | 1.000 |
| adh-union-l0.95 | {'none': 120, 'tfidf': 80, 'semantic': 20} | 0.300 | 12092 | 0.922 | 0.916 |
| adh-union-ms0.4 | {'tfidf': 217, 'semantic': 2, 'none': 1} | 0.146 | 16097 | 0.894 | 0.392 |

## Synthetic prompts: route and matched title

| prompt | ft-std-prompt | adh-union-l0.95 | adh-union-ms0.4 |
|---|---|---|---|
| Calm instrumental music for studying without distractions. | tfidf: instrumental music | tfidf: instrumental music | tfidf: instrumental music |
| Joyful, upbeat songs for cooking with friends. | tfidf: upbeat songs | tfidf: upbeat songs | tfidf: upbeat songs |
| Sad, reflective songs for getting through a breakup. | tfidf: reflective | tfidf: reflective | tfidf: reflective |
| Intense electronic music for a demanding workout. | tfidf: electronic music | tfidf: electronic music | tfidf: electronic music |
| Cozy acoustic songs for a rainy afternoon. | tfidf: afternoon acoustic | tfidf: afternoon acoustic | tfidf: afternoon acoustic |
| Mellow jazz for a relaxed dinner. | tfidf: dinner jazz | tfidf: dinner jazz | tfidf: dinner jazz |
| Confident, energetic hip-hop for getting ready to go out. | tfidf: getting ready | tfidf: getting ready | tfidf: getting ready |
| Upbeat Spanish-language songs for a sunny outdoor gathering. | none: None | semantic: brazilian music | tfidf: spanish songs |
| Dreamy, atmospheric music for a late-night drive. | tfidf: atmospheric | tfidf: atmospheric | tfidf: atmospheric |
| Classic rock singalongs for a road trip with friends. | tfidf: singalongs | tfidf: singalongs | tfidf: singalongs |
| Soft ambient music for winding down before sleep. | tfidf: winding down | tfidf: winding down | tfidf: winding down |
| Gentle bossa nova for a slow Sunday morning with coffee. | tfidf: morning coffee | tfidf: morning coffee | tfidf: morning coffee |
| Nostalgic 2000s pop songs for a reunion with old friends. | none: None | semantic: 2000s pop | tfidf: nostalgic |
| Warm, romantic R&B for a quiet evening with a partner. | none: None | semantic: calm music | tfidf: romantic |
| Playful funk and disco songs for a living-room dance party. | tfidf: living room | tfidf: living room | tfidf: living room |
| Cheerful Hindi-language songs for a morning commute. | tfidf: morning commute | tfidf: morning commute | tfidf: morning commute |
| Angry, cathartic punk rock for letting off steam after a frustrating day. | none: None | semantic: rock alternativo | semantic: rock alternativo |
| Uplifting gospel songs for finding encouragement during a difficult week. | tfidf: encouragement | tfidf: encouragement | tfidf: encouragement |
| Epic orchestral music for an adventurous tabletop game night. | tfidf: orchestral | tfidf: orchestral | tfidf: orchestral |
| Laid-back reggae for relaxing at the beach. | tfidf: relaxing | tfidf: relaxing | tfidf: relaxing |
