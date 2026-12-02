# Overleaf folder

This folder is synced to the Overleaf project "NLP Final Project". When a push to `main` changes files
here, a GitHub Action (`.github/workflows/overleaf-sync.yml`) copies those files into Overleaf.
`overleaf/main.tex` here becomes `main.tex` on Overleaf.

## Rules for people and AI agents

1. **Only work in this folder** for report work. Nothing outside `overleaf/` reaches Overleaf.
2. **Keep it modular.** `main.tex` holds only the preamble, the title block and one
   `\input{sections/<name>}` per section. Every section lives in its own file in `sections/`
   (for example `sections/introduction.tex`, `sections/method.tex`, `sections/results.tex`).
   Figures go in `figures/`. Edit the section file you are working on, not `main.tex`.
   The only reason to touch `main.tex` is to add the `\input` line for a new section.
3. **One section per person or agent at a time**, so two people never edit the same file.
4. **Never write the Overleaf token into any file.** It lives only as the repo secret
   `OVERLEAF_GIT_TOKEN`, and only the Action can use it. Agents cannot read it, and do not need to.
5. **The sync is one-way (GitHub to Overleaf).** A file changed here overwrites the same file on
   Overleaf. If someone edited that file directly on Overleaf, copy their changes into the repo first.
   Deleting a file here does not delete it on Overleaf.
6. Changes reach Overleaf only once they are on `main`. Check the "Sync to Overleaf" run under the
   repo's Actions tab, then recompile on Overleaf.

The token is revoked on Monday 7 December 2026. After that the sync stops working until a new token
is added as the secret.
