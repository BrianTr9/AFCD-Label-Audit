# Data

## Source

Australian Food Composition Database (AFCD), Release 3 - Nutrient profiles, published by
Food Standards Australia New Zealand (FSANZ):
<https://www.foodstandards.gov.au/science-data/food-nutrient-databases/afcd>

Sheet used: `All solids & liquids per 100 g` (1,588 foods, 268 numeric nutrient columns).

## Licence and what this repository ships

FSANZ publishes website material under CC BY 4.0 Australia, with a required attribution of
"Food Standards Australia New Zealand" and an exclusion for third-party material
(<https://www.foodstandards.gov.au/legal-policies/copyright>). Some AFCD values are `Borrowed`
from other sources, so this repository does **not** redistribute the workbook. Download it
yourself and place it at:

```
data/raw/AFCD Release 3 - Nutrient profiles.xlsx
```

`afcd-audit check-data` prints a summary and the SHA-256 of the file. The results in `reports/`
were produced from a file with:

```
14cb3e73dbf58987b440e6299624c0fefd7a4e61591fc1f753995d9534e0efc9
```

A different release will change the numbers; the checksum is recorded in `reports/results.json`.

## How the target is built

`Classification` is a 5-digit code. The first two digits give the **food group** (the prediction
target); the first three give a **sub-category**, used only to build leakage-aware splits.

| Level | Distinct values | Median items per value |
|---|---|---|
| 5-digit code | 276 | 3 |
| 3-digit sub-category | 97 (after cleaning) | - |
| 2-digit food group | 23 raw, 19 after cleaning | - |

Group names in `src/afcd_audit/labels.py` are **inferred from `Food Name` values**, not from an
official codebook. Treat them as descriptive labels.

## Cleaning rules (and why)

| Step | Effect | Reason |
|---|---|---|
| Drop groups with fewer than 7 foods (`21`, `30`, `32`, `33`) | 14 rows | Cannot be stratified across folds |
| Drop exact duplicate nutrient vectors | 7 rows, 0 with conflicting labels | Identical feature rows would sit on both sides of a split |
| Drop columns with fewer than 2 distinct observed values, **inside each training fold** | 23 of 268 columns on the full data | 15 are constant; 8 each have exactly one observed value (e.g. glycerol, xylitol, maltitol) |
| Keep missing values as missing | 57% of cells are missing | How to treat them is a modelled choice, see `RESULTS.md` |

`Public Food Key`, `Derivation` and `Food Name` are never used as features.
`Derivation` (Analysed, Recipe, Borrowed, Imputed, Estimated, Label Data) is used only to report
accuracy by data provenance.

## Known properties that affect conclusions

- **Missingness is informative.** Which nutrients were measured depends on the type of food, so a
  model that sees only the missing/present pattern already beats the majority class by a wide
  margin. Imputing zero hides that pattern from the model but not from a reader of the data.
- **Items are not independent.** Many entries are variants of one food (cuts of beef, apple
  varieties), so a random split lets near-copies of a test item sit in training.
- **Severe imbalance.** The largest group (`18`) has 354 foods; the smallest (`17`, eggs) has 11
  foods covering only 2 sub-categories.
