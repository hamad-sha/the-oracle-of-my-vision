# Test results (2026-11-23 16:36:21)

500 photos, 2984 comparisons used, excluded: ref_034.jpg, ref_467.jpg.

## Main result
| version | ρ (95% CI) | pairwise agreement (95% CI) | test pairs |
|---|---|---|---|
| leak-free (headline) | 0.454 (0.388 to 0.527) | 0.664 (0.624 to 0.704) | 601 |
| original | 0.451 (0.380 to 0.521) | 0.656 (0.617 to 0.697) | 601 |

MAE 0.346 vs average guess 0.384.

## Repeated splits
- leak_free: ρ 0.431 ± 0.018 over 20 splits (range 0.398 to 0.458), pairwise 0.648
- original: ρ 0.430 ± 0.019 over 20 splits (range 0.400 to 0.460), pairwise 0.651

## Permutation test
Observed ρ 0.452; shuffled scores: mean -0.010, max 0.196; p = 0.0010

## Baselines
- brightness/contrast only: ρ 0.154 (0.066 to 0.240)
- AVA crowd rating: ρ 0.385 (0.315 to 0.462) on 500 photos; pairwise 0.639
- model minus crowd: 0.069 (-0.024 to 0.152)

## Pilot 200 vs full 500
- pilot: ρ 0.307 (0.182 to 0.426)
- full: ρ 0.454 (0.388 to 0.527)

## What it learns
- animal (49): your avg 0.416 (0.170 to 0.639); model minus you 0.226
- person / portrait (62): your avg 0.265 (0.052 to 0.482); model minus you 0.233
- reflection (14): your avg 0.052 (-0.307 to 0.447); model minus you -0.039
- nature / landscape (59): your avg 0.035 (-0.238 to 0.327); model minus you 0.258
- object / still life (244): your avg -0.114 (-0.251 to 0.015); model minus you -0.147
- pattern / architecture (64): your avg -0.121 (-0.325 to 0.116); model minus you -0.053
- night sky / space (8): your avg -0.498 (-1.117 to 0.098); model minus you -0.101
- near_white vs your score: ρ 0.035 (-0.052 to 0.121)
- short_side vs your score: ρ 0.192 (0.112 to 0.274)
- sharpness vs your score: ρ 0.106 (0.015 to 0.193)
- saturation vs your score: ρ 0.118 (0.034 to 0.201)
- brightness vs your score: ρ -0.037 (-0.124 to 0.046)
- contrast vs your score: ρ 0.141 (0.058 to 0.229)
- pairs where you picked the technically weaker photo: 582; model agrees 0.617 (all pairs 0.661)

## Limits
- CLIP + ridge (main): ρ 0.454 (0.388 to 0.527), pairwise 0.664
- CLIP + ranking loss: ρ 0.456 (0.390 to 0.526), pairwise 0.679
- CLIP + ridge, fixed strength 0.01: ρ 0.321, pairwise 0.612
- CLIP + ridge, fixed strength 1: ρ 0.458, pairwise 0.664
- CLIP + ridge, fixed strength 100: ρ 0.373, pairwise 0.614
- ImageNet ViT + ridge: ρ 0.196 (0.114 to 0.277), pairwise 0.559
- your own consistency: 0.850 (0.780 to 0.910) on 100 pairs

## Learning curve
- 100 photos: ρ 0.114 ± 0.129 (20 runs)
- 200 photos: ρ 0.254 ± 0.065 (20 runs)
- 300 photos: ρ 0.375 ± 0.049 (20 runs)
- 400 photos: ρ 0.408 ± 0.031 (20 runs)
- 500 photos: ρ 0.438 ± 0.000 (1 runs)

## Robustness (remove and rerun)
- without cropped: 157 removed, ρ 0.370 (0.285 to 0.460)
- without composites: 3 removed, ρ 0.407 (0.327 to 0.480)
- without black and white: 63 removed, ρ 0.437 (0.361 to 0.514)
- without extreme colours: 25 removed, ρ 0.405 (0.331 to 0.479)
- without low resolution: 9 removed, ρ 0.413 (0.333 to 0.485)
- without tired session (1 Nov): not testable: the log has no timestamps
- without close pairs: not testable: no pair was marked 'close' in the log
- near-duplicates (cosine ≥ 0.95): 0 pairs

## Reliability
- drift: first-half vs second-half scores ρ - (2 photos); model agreement 0.653 early vs 0.668 late
- bridge: pilot-era vs later scores for 62 pilot photos: ρ 0.576
- position bias: image A won 1465 of 2984 (49.1%), p = 0.3319
