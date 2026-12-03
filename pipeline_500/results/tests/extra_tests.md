# Extra tests (run 2026-11-25, extra_tests.py)

500 photos, 2,984 comparisons; same data, split (seed 42) and code as the final run. Main check reproduced: ρ 0.454, pairwise 0.664 on 601 pairs.

1. **Per round (leak-free):** 0.367, 0.483, 0.411, 0.493, 0.513; mean 0.453 (pooled 0.454). Original scoring mean 0.456.
2. **Ranges by resampling photos (not pairs):**
   - model pairwise 0.664 (0.594 to 0.737); model ρ 0.454 (0.384 to 0.522)
   - crowd pairwise 0.641 (0.569 to 0.708)
   - model minus crowd, pairwise: 0.023 (−0.065 to 0.110)
3. **Personal taste beyond the crowd:**
   - crowd vs me ρ 0.385; model vs crowd ρ 0.361
   - partial Spearman, model vs me controlling for the crowd: **0.366 (0.287 to 0.437)**
   - leftover model (crowd's part removed inside each round, leak-free): ρ 0.361 (0.279 to 0.435); luck test p = 0.001 (shuffles: mean −0.058, max 0.211; 1,000 shuffles)
4. **Luck test, ridge strength chosen inside each round:** observed 0.451; shuffles mean −0.063, max 0.171; p = 0.001 (1,000 shuffles)
5. **Overexposure** (share of pixels with any channel at 255): ρ with my score 0.012 (−0.083 to 0.105). Median share 0.7%; 215 photos at ≥1%, their average score minus the rest −0.02 SD (−0.22 to 0.15). Image check vs final run: 0 mismatches.
