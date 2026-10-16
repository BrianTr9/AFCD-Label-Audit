"""Human-readable names for the 2-digit AFCD classification prefixes.

Inferred from the Food Name values in each group, not taken from an official codebook.
"""

GROUP_LABELS = {
    "11": "Beverages (non-alcoholic)",
    "12": "Cereals, bread & flour",
    "13": "Bakery & cereal-based products",
    "14": "Fats & oils",
    "15": "Fish & seafood",
    "16": "Fruit",
    "17": "Eggs",
    "18": "Meat & poultry",
    "19": "Dairy",
    "20": "Dairy & meat alternatives",
    "22": "Nuts & seeds",
    "23": "Sauces & dressings",
    "24": "Vegetables",
    "25": "Legumes & pulses",
    "26": "Savoury snacks",
    "27": "Sugars & sweet spreads",
    "28": "Confectionery & snack bars",
    "29": "Alcoholic beverages",
    "31": "Herbs, spices & seasonings",
}


def label(code: str) -> str:
    return f"{code} {GROUP_LABELS.get(code, '?')}"
