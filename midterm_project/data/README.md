# Data source and attribution

Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*.
UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

- Dataset: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- Download: https://archive.ics.uci.edu/static/public/468/data.csv
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
- Retrieval: run `python download_data.py` from the project folder.
- Original source: 12,330 sessions, 17 predictors, Boolean target `Revenue`.
- The downloaded CSV is unchanged. Cleaning and excluding `PageValues` happen in
  `common.py`; exact predictor duplicates are removed before splitting.

The raw CSV is ignored by Git and retrieved with the public downloader. Both new
and cached downloads are verified against SHA256
`b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.
Training also records its SHA256 in `reports/metrics.json` so source changes can be identified.
No account, API token, or private data is required.
