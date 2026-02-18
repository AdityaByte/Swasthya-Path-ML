import pandas as pd
import joblib

def predict(activity, body_type, skin, digestion, sleep, food_pref, concern):

    model = joblib.load("swasthya_path_model.pkl")
    encoders = joblib.load("swasthya_path_encoders.pkl")

    data = pd.DataFrame([{
        'activity': activity,
        'body_type': body_type,
        'skin': skin,
        'digestion': digestion,
        'sleep': sleep,
        'food_pref': food_pref,
        'concern': concern
    }])

    # Then we have to encode the columns as per the encoder.
    encoded_data = data.copy()
    for col in encoded_data.columns:
        encoded_data[col] = encoders[col].transform(encoded_data[col])

    # Now we have to predict the output.
    prediction = model.predict(encoded_data)

    # Now we have to decode the output and return it.
    output = {}

    for i, col in enumerate(["prakruti", "vikruti", "rasa", "guna"]):
        output[col] = encoders[col].inverse_transform(prediction[:, i].ravel())[0]

    return output

def main():
    result = predict(activity="moderate", body_type="thin", skin="dry", digestion="weak", sleep="light", food_pref="veg", concern="stress")
    print(result)

if __name__ == "__main__":
    main()