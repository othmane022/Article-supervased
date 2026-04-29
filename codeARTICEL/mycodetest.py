
# on ajouter un nouvelle modele et nouvelle parameter (les colone) et nous maintenons la meme structer de code 

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor # nouvell modele
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
#preparation les donnes 
df = pd.read_csv("energy.csv")

#  
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.dayofweek
print(" Missing Values Check:")
print(df.isnull().sum())

df['lag_1'] = df['Appliances'].shift(1)
df.dropna(inplace=True) #supremier premair line existe valeur  NaN
features = ["T1", "RH_1", "T_out", "RH_out", "Windspeed", "hour", "day_of_week", "lag_1"]
#   Outliers
df = df[df["Appliances"] < 400]


# Histogram: 
#  (Appliances)
df[features + ["Appliances"]].hist(figsize=(12,10))
plt.suptitle("Distribution des 8 variables clés et de la cible")
plt.show()

# Correlation Heatmap: 
correlation_matrix = df[features + ["Appliances"]].corr()

#
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)

plt.title("Matrice de Corrélation des variables sélectionnées")
plt.show()

# 4. (Outliers)
# figure Boxplot 
# plt.figure(figsize=(8,4))
# sns.boxplot(x=df["Appliances"])
# plt.title("Boxplot with Outliers")
# plt.show()

df = df[df["Appliances"] < 400] # supremai les valeurs infiriure a  400

plt.figure(figsize=(8,4))
sns.boxplot(x=df["Appliances"])
plt.title("Boxplot after Filtering Outliers")
plt.show()

# les chiox varaible
features = ["T1", "RH_1", "T_out", "RH_out", "Windspeed", "hour", "day_of_week", "lag_1"]
X = df[features]
y = np.log1p(df["Appliances"]) # Log Transformation






#---------- divesir le donnees-------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
#----------- apprentissage les model----# 1. Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

# 2. KNN
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# 3. Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# 4. XGBoost (The King)
xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train_scaled, y_train)

#--------------calculaier ou evaluation et prediction des rusl--------
models = {"Linear Regression": lr, "KNN": knn, "Random Forest": rf, "XGBoost": xgb}
results_list = []

for name, model in models.items():
    predictions = model.predict(X_test_scaled)
    
    #calculair les matric
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    
    results_list.append({"Model": name, "R2 Score": r2, "RMSE": rmse, "MAE": mae})
# transforme  rusult
results_df = pd.DataFrame(results_list).sort_values(by="R2 Score", ascending=False)
print("\n la comparissont finale:")
print(results_df)
#-------------- visaulisation------------
plt.figure(figsize=(10,5))
#  hue="Model"  legend=False  Warning
sns.barplot(x="Model", y="R2 Score", data=results_df, hue="Model", palette="magma", legend=False)
plt.title("Comparison of Model Performance (R2 Score)")
plt.show()

# figure le modele XGBoost
y_pred_xgb = xgb.predict(X_test_scaled)
plt.scatter(y_test, y_pred_xgb, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r')
plt.title("XGBoost: Real vs Predicted")
plt.show() 
