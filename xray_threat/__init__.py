"""X-ray threat detection with synthetic data for rare classes."""

CLASSES = [
    "Gun", "Bullet",                                   # rare: only 50 training images each
    "Knife", "Wrench", "Pliers", "Scissors", "Hammer",
    "Sprayer", "Powerbank", "Lighter",                 # common
]
RARE = ["Gun", "Bullet"]
UNSEEN = ["Baton", "HandCuffs"]                        # never used in training
