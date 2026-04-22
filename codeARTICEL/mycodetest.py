import pandas as pd
import numpy as np

df = pd.read_csv("energy.csv")#inisailiser data
print(df.head())#lire data
print(df.info())#qui permiter les nombre colone et lre teype et il existe le missing values
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["day"] = df["date"].dt.dayofweek
df = df.drop(["date", "rv1", "rv2"], axis=1)#conservon les colone que le relation  aux prevision(twa9o3hh)
df.fillna(df.mean(), inplace=True)#on case il existe a lavaleur non en remplace valuer moyanne(true)
print(df.isnull().sum())# la somme de valuer data tres bon
#print(df.describe())   : desribtion data par exemple les donnees petite et moyenne et grand .
#iveti ou (supremair outliers)  grond les  valeurs
import seaborn as sns
import matplotlib.pyplot as plt
#sns.boxplot(x=df["Appliances"])
#plt.show()
df = df[df["Appliances"] <400]# les valeur infiruier a 600
#sns.boxplot(x=df["Appliances"])
#plt.show()
#preparation data
X = df.drop("Appliances", axis=1)
y = np.log1p(df["Appliances"])
#y = df["Appliances"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)# on trouve le test 20% et training 80%
# scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)# enssigenemment equilibre les donnees (transform aplique normalisation)
X_test_scaled = scaler.transform(X_test)#cashe les donnees a model et aplique sur test just.



# algorithem Linear Regression()
from sklearn.linear_model import LinearRegression
model=LinearRegression()#craetion un model
model.fit(X_train_scaled,y_train)#learning un model(valer x et y qu'il la relation avic duex : y=w1x1+w2x2+...+b)
y_pred = model.predict(X_test_scaled)# prediction model
#evaluation
from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_test, y_pred)#un methode metric modelet evaluation model 
print("MSE =", mse)#mse :si 0 ou plus petite est tres bon sinon model echice
#Visualisation R.L
plt.scatter(y_test, y_pred)
plt.xlabel("Real")
plt.ylabel("Predicted")
plt.show()



#Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    random_state=42
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
#############################################
from sklearn.neighbors import KNeighborsRegressor

# KNN Model
knn = KNeighborsRegressor(n_neighbors=5)

knn.fit(X_train_scaled, y_train)  # مهم scaling هنا ✔

y_pred_knn = knn.predict(X_test_scaled)

# Metrics
from sklearn.metrics import mean_squared_error, r2_score

mse_knn = mean_squared_error(y_test, y_pred_knn)
rmse_knn = np.sqrt(mse_knn)
r2_knn = r2_score(y_test, y_pred_knn)

print("KNN RMSE =", rmse_knn)
print("KNN R2 =", r2_knn)

##############################################
from sklearn.metrics import r2_score
import numpy as np

# Linear Regression
rmse_lr = np.sqrt(mse)
r2_lr = r2_score(y_test, y_pred)

print("Linear Regression RMSE =", rmse_lr)
print("Linear Regression R2 =", r2_lr)

# Random Forest (log scale)
mse_rf_log = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf_log)
r2_rf = r2_score(y_test, y_pred_rf)

print("RF RMSE =", rmse_rf)
print("RF R2 =", r2_rf)

y_test_real = np.expm1(y_test)
y_pred_real = np.expm1(y_pred_rf)

################################

# #######################

# Visualisation 
plt.scatter(y_test_real, y_pred_real)
plt.xlabel("Real")
plt.ylabel("Predicted")
plt.show()
#Feature Importance ==> plus feature concemet
importances = rf.feature_importances_

feat_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "KNN"],
    "RMSE": [rmse_lr, rmse_rf, rmse_knn],
    "R2": [r2_lr, r2_rf, r2_knn]
})

print(results)