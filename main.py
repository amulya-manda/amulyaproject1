import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


df = pd.read_csv(r"C:\Users\amuly\OneDrive\Desktop\major project\e-shop clothing 2008.csv", delimiter=';')

print(df.head())
print("First 5 rows")
print(df.head())

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())
import matplotlib.pyplot as plt
import seaborn as sns

# Create figure
plt.figure(figsize=(6,4))

# Count plot for 'page' column
sns.countplot(data=df, x='page')

# Title and labels
plt.title("Page Counts")
plt.xlabel("Page")
plt.ylabel("Count")

# Show plot
plt.show()
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
le = LabelEncoder()


df['month_encoded'] = le.fit_transform(df['month'])


df['page_2_clothing_model_encoded'] = le.fit_transform(df['page 2 (clothing model)'])


print(df.head())
X = df.drop(['page', 'page 2 (clothing model)'], axis=1)
y = df['page']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Remove non-numeric columns before scaling
X = df.drop(['page', 'page 2 (clothing model)'], axis=1)

# Target variable
y = df['page']

# Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))
# The new_customer input must have 14 features, corresponding to the model's training data.
# Example: [year, month, day, order, country, session ID, page 1 (main category), colour, location, model photography, price, price 2, month_encoded, page_2_clothing_model_encoded]
new_customer = [[2008, 4, 15, 1, 1, 12345, 1, 1, 1, 1, 25, 2, 0, 10]] # Example with 14 placeholder values

new_customer = scaler.transform(new_customer)

prediction = model.predict(new_customer)

# The original problem statement was about predicting 'PURCHASE' vs 'NOT PURCHASE'.
# Our current model predicts 'page' (which can be 1, 2, 3, 4, or 5).
# If 'page' represents different levels of engagement or purchase intent, you'll need to define what each prediction means.
# For now, let's just print the raw prediction.

print(f"Predicted page value: {prediction[0]}")

# If you specifically want to predict a binary purchase outcome, you would need to adjust
# your target variable `y` during model training to be a binary 'purchase' indicator.
# For instance, if 'page' == 5 implies a purchase, you could interpret it this way:
# if prediction == 5:
#     print("Customer will PURCHASE")
# else:
#     print("Customer will NOT purchase")
import pickle

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
print("successful")