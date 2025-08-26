import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from math import sqrt

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.markdown("""
    <style>
        body {
            background: linear-gradient(to right, #fce4ec, #e0f7fa);
        }
        .stApp {
            background: linear-gradient(to bottom right, #ffe0f0, #d0f0ff);
        }
        .stSidebar .sidebar-content {
            background: linear-gradient(to bottom, #f8bbd0, #b2ebf2);
            color: #000000;
        }
        h1 {
            color: #d81b60;
        }
        h2, h3, h4 {
            color: #00838f;
        }
        .stButton>button {
            background-color: #f48fb1;
            color: white;
            border-radius: 12px;
            padding: 10px 20px;
            font-weight: 600;
            border: none;
            transition: all 0.3s ease-in-out;
        }
        .stButton>button:hover {
            background-color: #81d4fa;
            transform: scale(1.05);
        }
    </style>
""", unsafe_allow_html=True)

st.title(" Tooba's House Price Predictor App")
st.write(" Estimate house prices based on location, square footage, bedrooms, bathrooms, floors, and house age.")


cities = ['Islamabad', 'Karachi', 'Lahore', 'Peshawar', 'Quetta', 'Faisalabad',
          'Multan', 'Rawalpindi', 'Abbottabad', 'Mansehra', 'Mardan', 'Other']
area_types = ['Urban', 'Rural']


@st.cache_data
def create_sample_data():
    np.random.seed(42)
    n_samples = 2000


    sqft_living = np.random.randint(800, 5000, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.uniform(1, 4, n_samples).round(1)
    floors = np.random.randint(1, 4, n_samples)
    yr_built = np.random.randint(1950, 2020, n_samples)


    cities_list = np.random.choice(cities, n_samples,
    p=[0.15, 0.15, 0.15, 0.08, 0.05, 0.08, 0.07, 0.07, 0.05, 0.05, 0.05, 0.05])
    area_types_list = np.random.choice(area_types, n_samples, p=[0.7, 0.3])


    city_multipliers = {
        'Islamabad': 1.8, 'Karachi': 1.5, 'Lahore': 1.6, 'Peshawar': 1.2,
        'Quetta': 1.1, 'Faisalabad': 1.2, 'Multan': 1.1, 'Rawalpindi': 1.3,
        'Abbottabad': 1.0, 'Mansehra': 0.9, 'Mardan': 0.9, 'Other': 0.8
    }


    area_multipliers = {'Urban': 1.3, 'Rural': 0.7}


    base_price = 50000
    price = base_price + (sqft_living * 200) + (bedrooms * 15000) + (bathrooms * 10000) + (floors * 25000) - (
                (2025 - yr_built) * 1000)


    for i in range(n_samples):
        city_mult = city_multipliers[cities_list[i]]
        area_mult = area_multipliers[area_types_list[i]]
        price[i] = price[i] * city_mult * area_mult


    price = price + np.random.normal(0, 50000, n_samples)
    price = np.maximum(price, 50000)

    df = pd.DataFrame({
        'sqft_living': sqft_living,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'floors': floors,
        'yr_built': yr_built,
        'city': cities_list,
        'area_type': area_types_list,
        'price': price
    })

    return df


df = create_sample_data()

df['age'] = 2025 - df['yr_built']


le_city = LabelEncoder()
le_area = LabelEncoder()
df['city_encoded'] = le_city.fit_transform(df['city'])
df['area_encoded'] = le_area.fit_transform(df['area_type'])


X = df[['sqft_living', 'bedrooms', 'bathrooms', 'floors', 'age', 'city_encoded', 'area_encoded']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

st.sidebar.header(" Dataset Info")
st.sidebar.write(f"Total samples: {len(df):,}")
st.sidebar.write(f"Price range: ₹{df['price'].min():,.0f} - ₹{df['price'].max():,.0f}")

st.sidebar.header("Enter House Features")

city = st.sidebar.selectbox(" City", options=cities)
area_type = st.sidebar.radio("Area Type", options=area_types, horizontal=True)


sqft = st.sidebar.number_input("Living Area (sq ft)", min_value=300, max_value=10000, value=1500)
bedrooms = st.sidebar.slider(" Bedrooms", 1, 10, 3)
bathrooms = st.sidebar.slider("Bathrooms", 1.0, 5.0, 2.0, step=0.5)
floors = st.sidebar.slider("Floors", 1, 4, 2)
age = st.sidebar.slider("Age of House (years)", 0, 150, 20)

if st.sidebar.button("Predict Price"):

    city_encoded = le_city.transform([city])[0]
    area_encoded = le_area.transform([area_type])[0]

    input_data = np.array([[sqft, bedrooms, bathrooms, floors, age, city_encoded, area_encoded]])
    predicted_price = model.predict(input_data)[0]
    st.success(f" Estimated House Price: Rs.{int(predicted_price):,}")

    st.markdown("Model Evaluation Metrics")
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**RMSE:** Rs.{rmse:,.2f}")
    with col2:
        st.info(f"**MAE:** Rs.{mae:,.2f}")

    st.markdown("Sample Data Preview")
    st.dataframe(df.head())

st.markdown("Average Prices by City")
city_avg_prices = df.groupby('city')['price'].mean().sort_values(ascending=False)
st.bar_chart(city_avg_prices)

st.markdown("Urban vs Rural Price Comparison")
area_avg_prices = df.groupby('area_type')['price'].mean()
st.bar_chart(area_avg_prices)

st.markdown("Feature Importance")
coefficients = pd.DataFrame({
    'Feature': ['Sqft Living', 'Bedrooms', 'Bathrooms', 'Floors', 'Age', 'City', 'Area Type'],
    'Coefficient': model.coef_
})
st.bar_chart(coefficients.set_index('Feature'))