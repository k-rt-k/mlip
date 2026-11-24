# Prompt adherence guardrail

Genre agreement is CLAP-based (the audio vector's nearest genre text), so it is biased toward CLAP-heavy blends; it is a guardrail, not a selection criterion.

200 descriptive prompts (seed 0, chance genre agreement 0.083), 20 synthetic prompts. First config is the overlap reference. Configs use the standard title index (no title-out); c-fb* rows come from a second invocation with the same reference. Config map: a-current = `ft-std-prompt`; b-<name> / c-<name> = `adh-<name>` (`ft-out-<name>` without `title_exclude_buckets`). Regenerate with `python -m experiments.autoresearch.prompt_adherence --configs experiments/autoresearch/configs/ft-std-prompt.yaml experiments/autoresearch/configs/adh-<name>.yaml ... --out <file>`.

| config | routes (all) | genre agr@10 | pop median@5 | artist uniq@5 | overlap@10 |
|---|---|---|---|---|---|
| a-current | {'none': 140, 'tfidf': 80} | 0.325 | 11747 | 0.922 | 1.000 |
| b-clap-l0.95 | {'none': 175, 'semantic': 45} | 0.375 | 9328 | 0.908 | 0.582 |
| b-union-l0.95 | {'none': 120, 'tfidf': 80, 'semantic': 20} | 0.300 | 12092 | 0.922 | 0.916 |
| b-sim-l0.95-ad | {'none': 140, 'tfidf': 80} | 0.393 | 9848 | 0.939 | 0.876 |
| b-l0.7-ad | {'none': 140, 'tfidf': 80} | 0.326 | 11747 | 0.922 | 0.994 |
| c-fb0.8 | {'none': 140, 'tfidf': 80} | 0.359 | 10482 | 0.938 | 0.895 |
| c-fb0.5 | {'none': 140, 'tfidf': 80} | 0.406 | 9126 | 0.943 | 0.731 |

## Synthetic prompts: route and matched title

| prompt | a-current | b-clap-l0.95 | b-union-l0.95 | b-sim-l0.95-ad | b-l0.7-ad |
|---|---|---|---|---|---|
| Calm instrumental music for studying without distractions. | tfidf: instrumental music | none: None | tfidf: instrumental music | tfidf: instrumental music | tfidf: instrumental music |
| Joyful, upbeat songs for cooking with friends. | tfidf: upbeat songs | none: None | tfidf: upbeat songs | tfidf: upbeat songs | tfidf: upbeat songs |
| Sad, reflective songs for getting through a breakup. | tfidf: reflective | semantic: opm love songs | tfidf: reflective | tfidf: reflective | tfidf: reflective |
| Intense electronic music for a demanding workout. | tfidf: electronic music | none: None | tfidf: electronic music | tfidf: electronic music | tfidf: electronic music |
| Cozy acoustic songs for a rainy afternoon. | tfidf: afternoon acoustic | semantic: sunday music | tfidf: afternoon acoustic | tfidf: afternoon acoustic | tfidf: afternoon acoustic |
| Mellow jazz for a relaxed dinner. | tfidf: dinner jazz | semantic: slow jazz | tfidf: dinner jazz | tfidf: dinner jazz | tfidf: dinner jazz |
| Confident, energetic hip-hop for getting ready to go out. | tfidf: getting ready | semantic: hiphop rap | tfidf: getting ready | tfidf: getting ready | tfidf: getting ready |
| Upbeat Spanish-language songs for a sunny outdoor gathering. | none: None | semantic: brazilian music | semantic: brazilian music | none: None | none: None |
| Dreamy, atmospheric music for a late-night drive. | tfidf: atmospheric | semantic: depressing music | tfidf: atmospheric | tfidf: atmospheric | tfidf: atmospheric |
| Classic rock singalongs for a road trip with friends. | tfidf: singalongs | semantic: glam rock | tfidf: singalongs | tfidf: singalongs | tfidf: singalongs |
| Soft ambient music for winding down before sleep. | tfidf: winding down | none: None | tfidf: winding down | tfidf: winding down | tfidf: winding down |
| Gentle bossa nova for a slow Sunday morning with coffee. | tfidf: morning coffee | none: None | tfidf: morning coffee | tfidf: morning coffee | tfidf: morning coffee |
| Nostalgic 2000s pop songs for a reunion with old friends. | none: None | semantic: 2000s pop | semantic: 2000s pop | none: None | none: None |
| Warm, romantic R&B for a quiet evening with a partner. | none: None | semantic: calm music | semantic: calm music | none: None | none: None |
| Playful funk and disco songs for a living-room dance party. | tfidf: living room | none: None | tfidf: living room | tfidf: living room | tfidf: living room |
| Cheerful Hindi-language songs for a morning commute. | tfidf: morning commute | none: None | tfidf: morning commute | tfidf: morning commute | tfidf: morning commute |
| Angry, cathartic punk rock for letting off steam after a frustrating day. | none: None | semantic: rock alternativo | semantic: rock alternativo | none: None | none: None |
| Uplifting gospel songs for finding encouragement during a difficult week. | tfidf: encouragement | semantic: upbeat christian | tfidf: encouragement | tfidf: encouragement | tfidf: encouragement |
| Epic orchestral music for an adventurous tabletop game night. | tfidf: orchestral | semantic: epic soundtracks | tfidf: orchestral | tfidf: orchestral | tfidf: orchestral |
| Laid-back reggae for relaxing at the beach. | tfidf: relaxing | semantic: reggae jams | tfidf: relaxing | tfidf: relaxing | tfidf: relaxing |
