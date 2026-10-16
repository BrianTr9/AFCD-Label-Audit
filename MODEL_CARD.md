# Model card: AFCD food-group suggestion and audit model

## Summary

A regularised multinomial logistic regression (`C=0.1`, class-balanced, on log1p-scaled and
standardised nutrient values, missing values filled with 0) that ranks the 19 AFCD food groups for a
food from its nutrient profile. Selected as the best of 11 candidates by mean macro-F1 over two
evaluation protocols (see `reports/RESULTS.md`).

## Intended use

- Suggest a shortlist of food groups for a food being added to a food composition database.
- Rank existing entries by how strongly their nutrients disagree with the assigned group, so a
  curator can review the most contradictory first.

Always with a human in the loop. The model proposes; a curator decides.

## Out of scope

- Automatic relabelling of database entries.
- Foods from other sources (branded or packaged products, other countries' databases).
- Any dietary, health, labelling or regulatory decision.
- Treating a flagged entry as an error: most top-ranked disagreements are boundary cases between
  taxonomy groups.

## Data

AFCD Release 3, `All solids & liquids per 100 g`: 1,567 foods after cleaning (see `DATA.md`), 19
groups, about 245 usable nutrient columns (the exact set is fitted inside each training fold).
Labels are the first two digits of the curator-assigned 5-digit classification code. 57% of nutrient
cells are missing and missingness correlates with food type.

## Performance (out-of-fold, 3x5-fold, primary model)

| Protocol | Accuracy | Balanced acc. | Macro-F1 [95% CI] | Top-3 |
|---|---|---|---|---|
| Random split (relatives in training) | 0.915 | 0.877 | 0.873 [0.838, 0.887] | 0.979 |
| Unseen sub-category (novel food type) | 0.752 | 0.617 | 0.613 [0.537, 0.651] | 0.916 |

Per-class results are in `reports/per_class.csv`. Weakest on unseen sub-categories: Confectionery &
snack bars (recall 0.16), Herbs, spices & seasonings (0.19), Legumes & pulses (0.27), Nuts & seeds
(0.36), Dairy & meat alternatives (0.36). Strongest: Alcoholic beverages (0.98), Meat & poultry
(0.96), Dairy (0.92), Fish & seafood (0.90).

By data provenance (`Derivation`), accuracy on random splits is 0.947 for Recipe, 0.914 for Analysed
and 0.767 for Borrowed entries.

## Calibration and abstention

Expected calibration error is 0.060 (random) and 0.031 (unseen sub-category). With a confidence
threshold chosen for 95% accuracy on random splits, 90.9% of entries are auto-suggested. On unseen
sub-categories essentially no entries (0.3%) reach 95% accuracy at any threshold.

## Known limitations

- Group names are inferred from food names, not taken from an official codebook.
- The rarest groups (Eggs: 11 foods, 2 sub-categories) cannot be evaluated reliably.
- Performance on novel food types is far lower than on foods with close relatives. Do not quote the
  random-split numbers for that use.
- Model selection and reporting share CV folds, so numbers are mildly optimistic; no external test set.
- Audit validation uses uniform synthetic label noise; real errors are likely harder to find.
- Nothing has been reviewed by a nutrition domain expert.

## Ethical considerations

No personal data. The main risk is automation bias: a confident suggestion being accepted without
review and then propagating into downstream statistics. Mitigations are the `needs_review` flag, the
top-3 shortlist and the guidance above to keep a human decision in the loop.
