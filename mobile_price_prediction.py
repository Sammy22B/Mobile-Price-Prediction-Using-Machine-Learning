
#%%
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split, GridSearchCV 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.svm import SVC 
from xgboost import XGBClassifier
#%%
#load data
df = pd.read_csv("D:\zoology download\Projects-20240722T093004Z-001\Projects\mobile_phone_pricing\Mobile Phone Pricing\dataset.csv")
# %%
df.head()
print("Shape:", df.shape) 
print("Missing values:\n", df.isnull().sum()) 
df.info()
# %%
# Target distribution 
sns.countplot(x='price_range', data=df, palette='Set2') 
plt.title("Distribution of Mobile Price Ranges") 
plt.show() 
#%%
# Correlation matrix 
plt.figure(figsize=(12, 10)) 
sns.heatmap(df.corr(), annot=False, cmap='coolwarm') 
plt.title("Feature Correlation Heatmap") 
plt.show() 
#%%
# RAM vs price range 
sns.boxplot(x='price_range', y='ram', data=df) 
plt.title("RAM vs Price Range") 
plt.show() 
#%%
# Battery vs Price 
sns.boxplot(x='price_range', y='battery_power', data=df) 
plt.title("Battery Power vs Price Range") 
plt.show() 
# %%
X = df.drop('price_range', axis=1) 
y = df['price_range'] 
# Standardize features 
scaler = StandardScaler() 
X_scaled = scaler.fit_transform(X) 
# Train-test split 
X_train, X_test, y_train, y_test = train_test_split( X_scaled, y, test_size=0.2, random_state=42, stratify=y )
# %%
#hyperparameter tuning
param_grid = { 
'n_estimators': [100, 200], 
'max_depth': [10, 20, None] 
} 
grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3, scoring='accuracy') 
grid.fit(X_train, y_train) 
print("Best Params:", grid.best_params_) 
print("Best CV Accuracy:", grid.best_score_) 
# %%
#Logistic Regression Model Training
lr = LogisticRegression(max_iter=1000) 
lr.fit(X_train, y_train) 
y_pred_lr = lr.predict(X_test) 
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr)) 
print(classification_report(y_test, y_pred_lr)) 
#%%
#create picklefile
import pickle
with open('LogisticR_M.pkl', 'wb') as file3:
    pickle.dump(lr, file3)
#%%
#Random Forest
rf = RandomForestClassifier(**grid.best_params_, random_state=42) 
rf.fit(X_train, y_train) 
y_pred_rf = rf.predict(X_test) 
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf)) 
print(classification_report(y_test, y_pred_rf)) 
#%%
#create picklefile
with open('RandomForest_M.pkl', 'wb') as file2:
    pickle.dump(rf, file2)
# %%
#SVM
svm = SVC() 
svm.fit(X_train, y_train) 
y_pred_svm = svm.predict(X_test) 
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm)) 
print(classification_report(y_test, y_pred_svm)) 
#%%
#create picklefile
with open('SVM_M.pkl', 'wb') as file:
    pickle.dump(svm, file)

# %%
#XGBoost
xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss') 
xgb.fit(X_train, y_train) 
y_pred_xgb = xgb.predict(X_test) 
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb)) 
print(classification_report(y_test, y_pred_xgb)) 
#%%
#create picklefile
with open('XGB_M.pkl', 'wb') as file4:
    pickle.dump(xgb, file4)
# %%
#model comparison
models = { 
'Logistic Regression': y_pred_lr, 
'Random Forest': y_pred_rf, 
'SVM': y_pred_svm, 
'XGBoost': y_pred_xgb 
} 
for name, preds in models.items(): 
    print(f"{name}: Accuracy = {accuracy_score(y_test, preds):.4f}") 

# %%
