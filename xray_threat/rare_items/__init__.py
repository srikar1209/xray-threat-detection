"""Study: only 50 pictures of guns and 50 of bullets. Which extra training data helps?

It uses its own list of 10 common items, from one scanner (PIDray).
"""
from pathlib import Path

CLASSES = [
    "Gun", "Bullet",                                   # rare: only 50 training images each
    "Knife", "Wrench", "Pliers", "Scissors", "Hammer",
    "Sprayer", "Powerbank", "Lighter",                 # common
]
RARE = ["Gun", "Bullet"]
UNSEEN = ["Baton", "HandCuffs"]                        # never used in training
CPU_CONFIG = str(Path(__file__).parent / "configs/cpu.yaml")       # the settings behind the reported numbers
