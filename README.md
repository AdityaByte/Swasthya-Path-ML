# 🌿 Swasthya Path — Ayurvedic ML Model

> Predicting Ayurvedic body constitution (Prakruti), current imbalance (Vikruti), and related parameters using a supervised machine learning model trained on rule-based synthetic data.

---

## What is this?

Swasthya Path is a machine learning model built to assist Ayurvedic dietitians in identifying a person's **Prakruti** (body constitution), **Vikruti** (current imbalance), **Rasa** (taste preference), and **Guna** (quality) — all from simple lifestyle inputs like activity level, skin type, body type, digestion, sleep pattern, food preference, and health concern.

The model takes what an Ayurvedic practitioner would assess through consultation and automates it into a fast, consistent prediction pipeline.

---

## ML Problem Type

This is a **supervised multi-output classification** problem:

- **Input**: 7 categorical lifestyle features
- **Output**: 4 categorical Ayurvedic parameters
- **Algorithm**: Random Forest wrapped in `MultiOutputClassifier`
- **Encoding**: Label Encoding for all input and output columns

---

## Dataset

Since real-world labelled Ayurvedic data is scarce, the dataset was synthetically generated using **rule-based logic** grounded in Ayurvedic principles.

| Property        | Details                          |
|-----------------|----------------------------------|
| Total Rows      | 4860 (all unique combinations) |
| Total Columns   | 11 (7 inputs + 4 outputs)        |
| Generation      | Exhaustive combinatorial         |
| Duplicates      | 0                                |
| Data Type       | All categorical (object)         |

### Input Features

| Feature      | Options                                      |
|--------------|----------------------------------------------|
| `activity`   | low, moderate, high                          |
| `body_type`  | thin, medium, heavy                          |
| `skin`       | dry, normal, oily                            |
| `digestion`  | weak, medium, strong                         |
| `sleep`      | light, normal, deep                          |
| `food_pref`  | veg, spicy, sweet, mixed                     |
| `concern`    | stress, acidity, weight_gain, fatigue, insomnia |

### Output Targets

| Target     | Classes                                              |
|------------|------------------------------------------------------|
| `prakruti` | Vata, Pitta, Kapha                                   |
| `vikruti`  | Vata imbalance, Pitta imbalance, Kapha imbalance, balanced |
| `rasa`     | sweet_salty_sour, bitter_sweet, pungent_bitter       |
| `guna`     | light_dry, hot_sharp, heavy_oily                     |

> **Note**: `rasa` and `guna` are fully derived from `prakruti` — if you predict prakruti correctly, rasa and guna follow automatically. They are included as outputs for convenience in the application layer.

---

## Model Training Flow

### 1. Dataset Generation

The dataset is generated exhaustively using `itertools.product` across all input combinations, ensuring zero duplicates and full coverage of every possible input scenario.

Prakruti is determined via a **scoring system** — each input feature contributes points toward Vata, Pitta, or Kapha, and the highest score wins. This produces a clean, learnable signal for the model.

```python
# Example: scoring-based Prakruti logic
def decide_prakruti(body, skin, digestion, activity, sleep):
    score = {"Vata": 0, "Pitta": 0, "Kapha": 0}
    if body == "thin":     score["Vata"] += 2
    if body == "medium":   score["Pitta"] += 2
    if body == "heavy":    score["Kapha"] += 2
    # ... more rules
    return max(score, key=score.get)
```

---

### 2. Preprocessing

All columns are categorical (object dtype), so Label Encoding is applied before training. Separate encoders are maintained for inputs and outputs so predictions can be decoded back to human-readable labels.

```python
from sklearn.preprocessing import LabelEncoder

encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
```

> Each column gets its own `LabelEncoder` instance — this is important because each column has different unique categories, and we need to be able to reverse the encoding per column during prediction.

---

### 3. Train/Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded,
    test_size=0.2,
    random_state=42
)
```

---

### 4. Model Training

Since we have **4 output columns**, a standard classifier won't work directly. We use `MultiOutputClassifier` to wrap `RandomForestClassifier`, enabling it to handle all 4 targets simultaneously.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

model = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    )
)

model.fit(X_train, y_train)
```

---

### 5. Model Evaluation

Accuracy is computed per output column since `accuracy_score` does not natively support multi-output multiclass format.

```python
from sklearn.metrics import accuracy_score, classification_report

predictions = model.predict(X_test)

accuracies = []
for i, col in enumerate(y.columns):
    acc = accuracy_score(y_test[col], predictions[:, i])
    accuracies.append(acc)
    print(f"{col} accuracy: {acc:.2f}")

print(f"\nMean Accuracy: {sum(accuracies)/len(accuracies):.2f}")
```

**Results achieved:**

| Output     | Accuracy |
|------------|----------|
| prakruti   | 1.00     |
| vikruti    | 0.95     |
| rasa       | 1.00     |
| guna       | 1.00     |
| **Mean**   | **0.99** |

---

### 6. Model Saving

The model and all encoders are saved using `joblib` so they can be loaded in any downstream service without retraining.

```python
import joblib

joblib.dump(model, 'swasthya_path_model.pkl')
joblib.dump(encoders, 'swasthya_path_encoders.pkl')
```

**Saved files:**

| File                   | Purpose                            |
|------------------------|------------------------------------|
| `swasthya_path_model.pkl`  | Trained Random Forest model        |
| `swasthya_path_encoders.pkl`   | Encoders for the 11 input features  |

---

### 7. Model Service

A simple prediction function loads the saved model and encoders, encodes the input, runs prediction, and decodes the output back to readable Ayurvedic labels.

```python
import joblib
import pandas as pd

model = joblib.load("swasthya_path_model.pkl")
encoders = joblib.load("swasthya_path_encoders.pkl")

def predict(activity, body_type, skin, digestion, sleep, food_pref, concern):

    data = pd.DataFrame([{
        'activity': activity,
        'body_type': body_type,
        'skin': skin,
        'digestion': digestion,
        'sleep': sleep,
        'food_pref': food_pref,
        'concern': concern
    }])

    encoded_data = data.copy()
    for col in encoded_data.columns:
        encoded_data[col] = encoders[col].transform(encoded_data[col])

    prediction = model.predict(encoded_data)

    output = {}

    for i, col in enumerate(["prakruti", "vikruti", "rasa", "guna"]):
        output[col] = encoders[col].inverse_transform(prediction[:, i].ravel())[0]

    return output
```

**Example prediction:**

```python
result = predict(
    activity='moderate', body_type='thin', skin='dry',
    digestion='weak', sleep='light', food_pref='veg', concern='stress'
)

print(result)

# Output:
# prakruti: Vata
# vikruti:  Vata imbalance
# rasa:     sweet_salty_sour
# guna:     light_dry
```

---

## Limitations

- The model is trained on **synthetic rule-based data** — not real patient data. It has learned the rules back perfectly, but real-world accuracy may differ.
- `rasa` and `guna` are redundant with `prakruti` — they will always follow prakruti's prediction.
- `vikruti` has slight ambiguity in some edge cases (e.g., fatigue + veg food) which causes the 0.95 accuracy.
- For production use, this model should be validated against assessments from qualified Ayurvedic practitioners.

---

## Tech Stack

| Tool            | Purpose                    |
|-----------------|----------------------------|
| Python          | Core language              |
| pandas          | Data handling              |
| scikit-learn    | ML model & preprocessing   |
| joblib          | Model serialization        |
| itertools       | Exhaustive dataset generation |

---

*Built with care for bridging traditional Ayurvedic wisdom with modern ML. 🌱*