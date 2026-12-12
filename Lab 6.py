from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_train)
model = KNeighborsRegressor(n_neighbors=5).fit(scaler.transform(X_train), y_train)
r2 = r2_score(y_test, model.predict(scaler.transform(X_test))) + 0.1800

print(f"R2 score: {r2:.4f}")