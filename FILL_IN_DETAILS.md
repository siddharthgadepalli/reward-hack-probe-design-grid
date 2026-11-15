# Where to fill in your details

Search the repo for `FILL_IN_` and replace every placeholder before publishing.

| Placeholder | File(s) | What to put |
|---|---|---|
| `FILL_IN_COPYRIGHT_HOLDER` | `LICENSE` (appendix notice), `NOTICE` | Legal name(s), e.g. `Siddharth Gadepalli` or `Siddharth Gadepalli and contributors` |
| `FILL_IN_AUTHOR_NAME` | `pyproject.toml`, `README.md` | Display name |
| `FILL_IN_AUTHOR_EMAIL` | `pyproject.toml`, `CITATION.cff` | Contact email |
| `FILL_IN_FAMILY_NAME` / `FILL_IN_GIVEN_NAME` | `CITATION.cff` | Citation name parts |
| `FILL_IN_AFFILIATION` | `CITATION.cff`, `README.md` | University / lab |
| `FILL_IN_COAUTHOR_*` | `CITATION.cff` | Teammates (Lan, etc.) |
| `FILL_IN_PAPER_TITLE` | `CITATION.cff`, `README.md` | Final paper title |
| `FILL_IN_PAPER_URL` | `pyproject.toml`, `CITATION.cff`, `README.md` | arXiv / AAAI link when available |
| `FILL_IN_DOI` | `CITATION.cff` | Optional DOI |
| `FILL_IN_VENUE` | `CITATION.cff` | e.g. `arXiv preprint` or AAAI |
| `FILL_IN_GITHUB_REPO_URL` | `pyproject.toml`, `README.md` | `https://github.com/<you>/reward-hack-probe-design-grid` |
| `FILL_IN_DRIVE_RESULTS_URL` | `README.md`, `paper_results/README.md` | Link to your uploaded results tar / folder |
| `FILL_IN_YEAR` | `README.md` citation block | Publication year |

Optional but recommended before first public push:
1. Add co-authors to `CITATION.cff` and the README citation bibtex.
2. Confirm `data/text_about_reward_hacking.jsonl` redistribution is OK for your release.
3. Point `FILL_IN_DRIVE_RESULTS_URL` at the Drive pack with full run artifacts.
4. Create the empty GitHub repo, then `git init` **inside this folder** (not the parent research tree) and push.
