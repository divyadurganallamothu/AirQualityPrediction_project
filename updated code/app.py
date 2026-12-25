import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

warnings.filterwarnings("ignore")

# Load dataset
df = pd.read_csv('data.csv', encoding='unicode_escape')

# Streamlit UI
st.title("Air Quality Analysis and Prediction")

if st.checkbox("Show raw data"):
    st.write(df.head())

# Data Preprocessing
st.subheader("Dataset Information")

# Drop rows where critical columns (SO2, NO2, SPM) have NaN values
df.dropna(subset=['so2', 'no2', 'spm'], inplace=True)

# Recalculate AQI Components
def cal_SOi(so2):
    if so2 <= 40:
        return so2 * (50/40)
    elif so2 <= 80:
        return 50 + (so2-40)*(50/40)
    elif so2 <= 380:
        return 100 + (so2-80)*(100/300)
    elif so2 <= 800:
        return 200 + (so2-380)*(100/420)
    elif so2 <= 1600:
        return 300 + (so2-800)*(100/800)
    return 400 + (so2-1600)*(100/800)

df['SOi'] = df['so2'].apply(cal_SOi)

def cal_Noi(no2):
    if no2 <= 40:
        return no2 * 50 / 40
    elif no2 <= 80:
        return 50 + (no2-40)*(50/40)
    elif no2 <= 180:
        return 100 + (no2-80)*(100/100)
    elif no2 <= 280:
        return 200 + (no2-180)*(100/100)
    elif no2 <= 400:
        return 300 + (no2-280)*(100/120)
    return 400 + (no2-400)*(100/120)

df['Noi'] = df['no2'].apply(cal_Noi)

def cal_SPMi(spm):
    if spm <= 50:
        return spm * 50 / 50
    elif spm <= 100:
        return 50 + (spm-50)*(50/50)
    elif spm <= 250:
        return 100 + (spm-100)*(100/150)
    elif spm <= 350:
        return 200 + (spm-250)*(100/100)
    elif spm <= 430:
        return 300 + (spm-350)*(100/80)
    return 400 + (spm-430)*(100/430)

df['SPMi'] = df['spm'].apply(cal_SPMi)

def cal_aqi(si, ni, spmi):
    return max(si, ni, spmi)

df['AQI'] = df.apply(lambda x: cal_aqi(x['SOi'], x['Noi'], x['SPMi']), axis=1)

def AQI_Range(x):
    if x <= 50:
        return "Good"
    elif x <= 100:
        return "Moderate"
    elif x <= 200:
        return "Poor"
    elif x <= 300:
        return "Unhealthy"
    elif x <= 400:
        return "Very Unhealthy"
    return "Hazardous"

df['AQI_Range'] = df['AQI'].apply(AQI_Range)

# Display Cleaned Data Information
st.write("Missing values after cleaning:", df.isnull().sum())
st.write("Summary Statistics (Cleaned Data):")
st.write(df.describe())

# Data Visualization
st.subheader("Data Visualizations")
fig, ax = plt.subplots(figsize=(15, 6))
df['state'].value_counts().plot(kind='bar', ax=ax)
plt.xlabel('State')
plt.ylabel('Frequency')
st.pyplot(fig)

# Machine Learning Model Training
X = df[['SOi', 'Noi', 'SPMi']]
Y = df['AQI']

# Ensure no NaN values in the final dataset before training
X.dropna(inplace=True)
Y = Y.loc[X.index]  # Ensure Y matches X after dropping NaN rows

# Splitting Data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=70)

# Model Training
model = LinearRegression()
model.fit(X_train, Y_train)
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Model Evaluation
st.subheader("Model Performance")
st.write("RMSE on Training Data:", np.sqrt(metrics.mean_squared_error(Y_train, train_pred)))
st.write("RMSE on Test Data:", np.sqrt(metrics.mean_squared_error(Y_test, test_pred)))
st.write("R-Squared on Training:", model.score(X_train, Y_train))
st.write("R-Squared on Test:", model.score(X_test, Y_test))

# Prediction Input
st.subheader("Make a Prediction")
so2_input = st.number_input("SO2 Level", min_value=0.0, max_value=2000.0, value=50.0)
no2_input = st.number_input("NO2 Level", min_value=0.0, max_value=2000.0, value=50.0)
spm_input = st.number_input("SPM Level", min_value=0.0, max_value=2000.0, value=50.0)

if st.button("Predict AQI"):
    prediction = model.predict([[so2_input, no2_input, spm_input]])[0]
    st.write("Predicted AQI:", prediction)
    st.write("AQI Category:", AQI_Range(prediction))
