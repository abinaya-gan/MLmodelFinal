
from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

sc = pickle.load(open("models/scaler.sav", "rb"))

loaded_model = pickle.load(
    open("models/finalized_model_random_forest.sav", "rb")
)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    Customer_care_calls = int(request.form['Customer_care_calls'])
    Cost_of_the_Product = int(request.form['Cost_of_the_Product'])
    Prior_purchases = int(request.form['Prior_purchases'])
    Discount_offered = int(request.form['Discount_offered'])
    Weight_in_gms = int(request.form['Weight_in_gms'])

    Future_Prediction = sc.transform([[
        Customer_care_calls,
        Cost_of_the_Product,
        Prior_purchases,
        Discount_offered,
        Weight_in_gms
    ]])

    result = loaded_model.predict(Future_Prediction)

    if result[0] == 0:
        prediction_text = "Product Reached On Time"
    else:
        prediction_text = "Product Delayed"

    return render_template('result.html',
                           prediction_text=prediction_text)

if __name__ == '__main__':
    app.run(debug=True)
