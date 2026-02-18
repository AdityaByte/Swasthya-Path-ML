import random
import pandas as pd
import itertools

ROWS = 5000

def decide_prakruti(body, skin, digestion, activity, sleep):
    score = {"Vata": 0, "Pitta": 0, "Kapha": 0}

    # body type signals
    if body == "thin":      score["Vata"] += 2
    if body == "medium":    score["Pitta"] += 2
    if body == "heavy":     score["Kapha"] += 2

    # skin signals
    if skin == "dry":       score["Vata"] += 2
    if skin == "normal":    score["Pitta"] += 2
    if skin == "oily":      score["Kapha"] += 2

    # digestion signals
    if digestion == "weak":     score["Vata"] += 1
    if digestion == "strong":   score["Pitta"] += 2
    if digestion == "medium":   score["Kapha"] += 1

    # activity signals
    if activity == "high":      score["Pitta"] += 1
    if activity == "low":       score["Kapha"] += 1
    if activity == "moderate":  score["Vata"] += 1

    # sleep signals
    if sleep == "light":    score["Vata"] += 1
    if sleep == "normal":   score["Pitta"] += 1
    if sleep == "deep":     score["Kapha"] += 1

    return max(score, key=score.get)


def decide_vikruti(concern, food_pref):
    if concern in ["stress", "insomnia"]:
        return "Vata imbalance"
    if concern in ["acidity"] or food_pref == "spicy":
        return "Pitta imbalance"
    if concern == "weight_gain" or food_pref == "sweet":
        return "Kapha imbalance"
    if concern == "fatigue":
        return random.choice(["Vata imbalance", "Kapha imbalance"])
    return "balanced"


def decide_rasa(prakruti):
    mapping = {
        "Vata": "sweet_salty_sour",
        "Pitta": "bitter_sweet",
        "Kapha": "pungent_bitter"
    }
    return mapping[prakruti]


def decide_guna(prakruti):
    mapping = {
        "Vata": "light_dry",
        "Pitta": "hot_sharp",
        "Kapha": "heavy_oily"
    }
    return mapping[prakruti]

combinations = list(itertools.product(
    ["low", "moderate", "high"],
    ["thin", "medium", "heavy"],
    ["dry", "normal", "oily"],
    ["weak", "medium", "strong"],
    ["light", "normal", "deep"],
    ["veg", "spicy", "sweet", "mixed"],
    ["stress", "acidity", "weight_gain", "fatigue", "insomnia"]
))

rows = []
for activity, body, skin, digestion, sleep, food_pref, concern in combinations:
    prakruti = decide_prakruti(body, skin, digestion, activity, sleep)
    vikruti = decide_vikruti(concern, food_pref)
    rasa = decide_rasa(prakruti)
    guna = decide_guna(prakruti)

    rows.append({
        "activity": activity,
        "body_type": body,
        "skin": skin,
        "digestion": digestion,
        "sleep": sleep,
        "food_pref": food_pref,
        "concern": concern,
        "prakruti": prakruti,
        "vikruti": vikruti,
        "rasa": rasa,
        "guna": guna
    })

df = pd.DataFrame(rows)
print(len(df))
print(df.duplicated().sum())
df.to_csv("../data/ayurvedic_dataset.csv", index=False)