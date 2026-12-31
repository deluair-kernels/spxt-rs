# US Treasury zero-coupon curve

**VERIFIED 2026-12-31** against the staged Federal Reserve Board [nominal yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) file [feds200628.csv](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv). This is the Gürkaynak, Sack and Wright staff research series. Historical estimates can change on revision. The vintage below is identified by the last observation and archive checksum. The original download timestamp was unavailable.

| File | Observed dates | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| Staged feds200628.csv.gz | 1961-06-14 to 2026-12-18 | 17,093 | 100 | `7bef895bfc687ab9ac9c801cc6548c934a184d08b7abc4a662ec8e9199eaa0e5` |
| [curve.csv.gz](curve.csv.gz) | 1985-11-25 to 2026-12-18 | 10,252 | 31 | `9ef23d922d726a4f355b499b39af242f92b4ae5c2b693265c97e7c0052342472` |
| Decompressed curve.csv | 1985-11-25 to 2026-12-18 | 10,252 | 31 | `a40c56d18782ad76e38c2aad8c5f2cf96fcb2d229baf22caf9b108f38f587dc5` |
| Generated panel.csv | 2012-01-05 to 2026-12-18 | 112,200 | 4 | `f3c5cee2fe62964a77c426c570f938430ef3b3516d4ca3e3b81ac30a30deacc5` |
| Full panel.csv | 1985-11-27 to 2026-12-18 | 307,500 | 4 | `ae82a2cdac5ea0508a866649bfcf4858e72cc3b771c4bc0a9ed67a5abf4e99e3` |

Counts exclude headers and the source's nine preamble lines. The extract retains Date and SVENY01 through SVENY30 (continuously compounded zero-coupon yields in percent at annual maturities 1 through 30). It keeps dates with SVENY30 available. All 30 series are finite on every retained date. Original field text is preserved, with LF line endings.

Recreate from the staged archive with `python benchmarks/prepare.py extract /tmp/sota-data/feds200628.csv.gz`. The receipt uses Python 3.12.13. Gzip bytes can vary across compression libraries. Check the uncompressed hash when comparing extractions.

`python benchmarks/prepare.py target` uses observations from 2012-01-01 onward, beginning on 2012-01-03. With 3,742 dates, first differencing and taking one lag leave 3,740 observations per maturity. The CSV columns are maturity in years (id), consecutive observation index (time), yield change (y) and previous change (x), both in percentage points. Gaps such as weekends are skipped. The generated row-normalized path joins consecutive maturities. Passing `--full` includes all 10,252 source dates and yields 307,500 panel rows.
