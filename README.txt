Protecting a geolocation digital footprint against cross-platform account linkage

Code and results for the article "Development and study of a method for protecting a user's geolocation digital footprint against cross-platform de-anonymization based on information theory and machine learning" (Ivkova, Opirskyy, Zhuravchak, Zhuravchak, Zhuravchak).

A single file, osint_all_in_one.py, reproduces all experiments of the article: it loads the datasets, runs the attacks and defences, and builds the tables and figures. The datasets are not part of the repository (see DATASETS.txt).

> Archive DOI: 10.5281/zenodo.<number> | Repository: https://github.com/<user>/<repository> (fill in after publication; see docs/PUBLISHING.txt)

Note on language. The documentation, the code (comments, console output, table labels) and the result tables are in English. The original Ukrainian documentation is kept in docs/uk/. The raw run logs of the reported Colab runs were produced with an earlier, Ukrainian-language build of the same script (identical computations and numbers) and are kept unchanged in results/original_ukrainian/; a fresh run of the current script writes English logs and tables.

What is implemented
- Threat model. The attacker sees the protected check-in profiles (counts per grid cell) and the graph of spatio-temporal co-occurrences within one platform. The attacker knows a share of the true pairs (30%, "seed anchors") for training and is evaluated on the remaining pairs. The main evaluation is closed-world (candidates are only the test pairs); the open-world evaluation (all accounts of the second platform in the sample) is the "revision" stage. Results are not claimed for attackers who adapt to the defence.
- Exposure and leakage. Contribution of a cell: s(a,c) = n(a,c) * max(0, log2 p(c|a) / p(c)); account exposure Psi(a) (written E(a) in the code and in the older documentation); density D(a) = Psi(a) / (n(a) + 1). Posterior entropy and bits about the true identity are computed from a softmax with scaling parameter theta. Psi(a) is a ranking measure, not mutual information in the strict sense and not a count of leaked bits.
- Attackers: own, idf, context, linear (Procrustes on seed pairs) and an external GraphSAGE (gnn, requires torch).
- Defences (cost = number of edited check-ins): density-greedy (full suppression of accounts), NSGA-II, random, global PMI; graph-only: k-degree and edge-RR (randomized edge editing; no claim of a formal differential-privacy guarantee). Learned ranker (logistic regression; compared with gradient boosting).
- Statistics. 10 repetitions; mean +/- 95% CI; paired Wilcoxon test with Holm correction on a pre-specified family; bootstrap over users.

Quick start

pip install -r requirements.txt
python osint_all_in_one.py --help
python -c "import osint_all_in_one as m; m.selfcheck()"   # check on synthetic data, no data or network needed
pytest tests -q                                             # fast tests (no network)

Full run on all four datasets (hours; default presets: final for Twitter-Foursquare, robust for XSiteTraj):

python osint_all_in_one.py --mode all_datasets --datasets-root datasets --out-dir results --workers 4

Colab: paste the whole file into one cell and run it (CONFIG is at the top of section 8; by default Google Drive is mounted and progress is restored after a session break). Details: REPRODUCE.txt.

Structure

osint_all_in_one.py        # all code: data, attacks, defences, NSGA-II, statistics, tables, figures
tests/test_smoke.py        # fast tests on synthetic data
DATASETS.txt               # sources, format, dataset preparation parameters
REPRODUCE.txt              # commands, modes, table mapping, expected values
ETHICS.txt                 # ethics, dual use, limits of the conclusions
docs/PUBLISHING.txt        # how to publish on GitHub and Zenodo
docs/uk/                   # original Ukrainian documentation
results/                   # logs and tables of the runs the article relies on
  twitter_foursquare/revision_tables_M-Q.txt       # tables M-Q ("revision" stage)
  cross_dataset_summary.txt                        # table R
  entropy_diag/table_S_entropy_diag.txt            # table S (entropy diagnostic)
  revision2/tables_T_U.md                          # tables T, U (ranker feature check; theta calibrated on training pairs)
  original_ukrainian/logs/                         # raw logs of the reported runs (Ukrainian build): all_datasets_run.log (4 datasets, tables A-L, R), twitter_foursquare_revision_only.log, revision2_run.log

Main results (worst-case Hits@1, budget 20% of check-ins, n = 10)
| Dataset | no defence | density | NSGA-II | random | global PMI |
| Twitter-Foursquare | 0.331 +/- 0.020 | 0.151 +/- 0.015 | 0.164 +/- 0.016 | 0.294 +/- 0.012 | 0.305 +/- 0.022 |
| XSiteTraj Foursquare-Twitter | 0.147 +/- 0.012 | 0.058 +/- 0.011 | 0.059 +/- 0.011 | 0.129 +/- 0.009 | 0.106 +/- 0.011 |
| XSiteTraj Facebook-Twitter | 0.290 +/- 0.009 | 0.139 +/- 0.006 | 0.169 +/- 0.023 | 0.268 +/- 0.010 | 0.221 +/- 0.011 |
| XSiteTraj Facebook-Foursquare | 0.123 +/- 0.004 | 0.064 +/- 0.008 | 0.072 +/- 0.006 | 0.107 +/- 0.007 | 0.096 +/- 0.005 |

Selecting accounts by exposure density beats random and global-PMI suppression on all four datasets; NSGA-II does not outperform greedy density selection; the advantage of the learned ranker depends on the dataset. In the open world the attack success without protection is lower (0.204 vs 0.331 on Twitter-Foursquare), and the advantage of density selection is preserved. The main results were obtained on Twitter-Foursquare; the three XSiteTraj datasets reproduce them only in part.

Limitations
The ten repetitions are heavily overlapping subsamples of one dataset, so p-values describe consistency under resampling of check-ins; the three XSiteTraj datasets come from one source; all datasets are historical; adaptive attackers and loss of utility were not evaluated; there is no formal privacy guarantee. See ETHICS.txt.

License and citation
Code: MIT (LICENSE); dataset licenses are set by their sources. Cite using CITATION.cff (after publication: the Zenodo archive and the article).
