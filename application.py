from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

model = pickle.load(open('LinearRegressionModel.pkl', 'rb'))
car_data = pd.read_csv('Cleaned_car.csv')


@app.route('/')
def home():
    companies = sorted(car_data['company'].unique())
    car_models = sorted(car_data['name'].unique())
    fuel_types = car_data['fuel_type'].unique()

    return render_template('index.html', 
                           companies=companies, 
                           car_models=car_models,
                           fuel_types=fuel_types,
                           prediction_text="")


@app.route('/predict', methods=['POST'])
def predict():
    
    company = request.form['company']
    car_name = request.form['car_name']
    model_year = int(request.form['model_year'])
    kms_driven = int(request.form['kms_driven'])
    fuel_type = request.form['fuel_type']

    
    input_data = pd.DataFrame(
        [[car_name, company, model_year, kms_driven, fuel_type]], 
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
    )

    
    prediction = model.predict(input_data)[0]
    result_text = f"Predicted Price: ₹ {np.round(prediction, 2)} Lakh"

    
    companies = sorted(car_data['company'].unique())
    car_models = sorted(car_data['name'].unique())
    fuel_types = car_data['fuel_type'].unique()
    
    return render_template('index.html', 
                           companies=companies, 
                           car_models=car_models,
                           fuel_types=fuel_types,
                           prediction_text=result_text,
                           
                           selected_company=company,
                           selected_model=car_name,
                           selected_year=model_year,
                           selected_kms=kms_driven,
                           selected_fuel=fuel_type
                           )


if __name__ == '__main__':
    app.run(debug=True)