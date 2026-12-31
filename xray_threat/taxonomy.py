"""One label list for seven datasets, and what each dataset did NOT label.

Each dataset labels only some items. HiXray bags hold phones, SIXray bags hold
phones too, but SIXray never marks them. `ANNOTATED` says which classes a dataset
really labels. Training and scoring both use it, so an unlabelled phone is
"unknown", not "background".
"""
CLASSES = ["Gun", "Bullet", "Knife", "Scissors", "Wrench", "Pliers", "Hammer", "Screwdriver", "Baton",
           "Handcuffs", "Dart", "Firework", "Sprayer", "Lighter",                       # threats
           "Powerbank", "Liquid", "Laptop", "Phone", "Tablet", "Cosmetic"]             # to declare or check
THREATS = CLASSES[:14]
INDEX = {c: i for i, c in enumerate(CLASSES)}

LABELS = {
    "pidray": {c: c for c in ("Gun", "Bullet", "Knife", "Wrench", "Pliers", "Scissors", "Hammer", "Sprayer",
                              "Powerbank", "Lighter", "Baton")} | {"HandCuffs": "Handcuffs"},
    "sixray": {c: c for c in ("Gun", "Knife", "Wrench", "Pliers", "Scissors")},
    "opixray": {"Folding_Knife": "Knife", "Straight_Knife": "Knife", "Utility_Knife": "Knife",
                "Multi-tool_Knife": "Knife", "Scissor": "Scissors"},
    "clcxray": {"blade": "Knife", "dagger": "Knife", "knife": "Knife", "SwissArmyKnife": "Knife",
                "scissors": "Scissors", "SprayCans": "Sprayer", "Cans": "Liquid", "CartonDrinks": "Liquid",
                "GlassBottle": "Liquid", "PlasticBottle": "Liquid", "Tin": "Liquid", "VacuumCup": "Liquid"},
    "dvxray": {"Gun": "Gun", "Knife": "Knife", "Razor_blade": "Knife", "Saw_blade": "Knife", "Scissors": "Scissors",
               "Wrench": "Wrench", "Pliers": "Pliers", "Hammer": "Hammer", "Screwdriver": "Screwdriver",
               "Bat": "Baton", "Dart": "Dart", "Fireworks": "Firework", "Pressure_vessel": "Sprayer",
               "Lighter": "Lighter", "Battery": "Powerbank"},
    "hixray": {"Portable_Charger_1": "Powerbank", "Portable_Charger_2": "Powerbank", "Water": "Liquid",
               "Laptop": "Laptop", "Mobile_Phone": "Phone", "Tablet": "Tablet", "Cosmetic": "Cosmetic",
               "Nonmetallic_Lighter": "Lighter"},
}
LABELS["pixray"] = LABELS["dvxray"]            # same authors, same item names. Used from version 3 on
SOURCES = list(LABELS)
CORE = SOURCES[:6]                              # the six test scanners of version 2, so versions can be compared
ANNOTATED = {s: sorted(set(m.values()), key=INDEX.get) for s, m in LABELS.items()}
WHERE = {"pidray": "metro and airport style scanner, China", "sixray": "subway", "opixray": "airport",
         "clcxray": "subway and lab", "dvxray": "two-view scanner", "hixray": "airport", "pixray": "same kind of scanner as DvXray"}
