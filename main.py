import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import numpy as np
import pickle
car=pd.read_csv("quikr_car.csv")
car=car[car['year'].str.isnumeric()]
car['year']=car['year'].astype(int)
car=car[car['Price']!='Ask For Price']
car['Price']=car['Price'].str.replace(',','').astype(int)
car['kms_driven']=car['kms_driven'].str.split(' ').str.get(0).str.replace(',','')
car=car[car['kms_driven'].str.isnumeric()]
car['kms_driven']=car['kms_driven'].astype(int)
print(car['kms_driven'])
car=car[~car['fuel_type'].isna()]
car['fuel_type']=car['fuel_type'].str.lower()
car['name']=car['name'].str.split(' ').str.slice(0,3).str.join(' ')
car=car.reset_index(drop=True)
car=car[car['Price']<6e6].reset_index(drop=True)
x=car.drop(columns=['Price'])
y=car['Price']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=4)
ohe=OneHotEncoder()
ohe.fit(x[['name','company','fuel_type']])
column_trans=make_column_transformer((OneHotEncoder(categories=ohe.categories_),['name','company','fuel_type']),remainder='passthrough')
lr=LinearRegression()
pipe=make_pipeline(column_trans,lr)
pipe.fit(x_train,y_train)
y_pred=pipe.predict(x_test)
r2=r2_score(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)

def prediction():
    name=input("enter a car name:")
    company=input("enter a company name:")
    year=int(input("enter a year:"))
    kms_drive=int(input("enter a value how many km your car driven:"))
    fuel_type=input("enter a fuel type(petrol/diesel):").lower()
    x_value=pd.DataFrame([[name,company,year,kms_drive,fuel_type]],columns=['name','company','year','kms_driven','fuel_type'])
    prediction=pipe.predict(x_value)

    print(f"Your car predicted price is {prediction}")
prediction()





