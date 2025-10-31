# Mobile-Price-Prediction-Using-Machine-Learning
A machine learning project that classifies mobile phones into low, medium, high, and very high price ranges using Logistic Regression, Random Forest, SVM, and XGBoost.
# 📱 Mobile Phone Price Prediction using Machine Learning

This project builds a machine learning model to predict the **price range of mobile phones** based on their hardware and feature specifications.  
It classifies phones into four categories — **low**, **medium**, **high**, and **very high** — using multiple supervised learning algorithms.

---

## 🎯 Objective
To develop a predictive system that classifies mobile phones into appropriate **price ranges** based on their specifications and features.  
The project explores data cleaning, exploratory analysis, model selection, and tuning to achieve high classification accuracy.

---

## 📘 Dataset Overview

### 📍 Source
The dataset contains detailed information about mobile phones and their respective price categories.

### 🧩 Description of Columns
| Feature | Description |
|----------|-------------|
| battery_power | Battery capacity (in mAh) |
| blue | Bluetooth availability (1 = Yes, 0 = No) |
| clock_speed | Processor clock speed (GHz) |
| dual_sim | Dual SIM support (1 = Yes, 0 = No) |
| fc | Front camera megapixels |
| four_g | 4G support (1 = Yes, 0 = No) |
| int_memory | Internal memory (GB) |
| m_deep | Mobile depth (cm) |
| mobile_wt | Mobile weight (grams) |
| n_cores | Number of processor cores |
| pc | Primary camera megapixels |
| px_height | Pixel resolution height |
| px_width | Pixel resolution width |
| ram | RAM size (MB) |
| sc_h | Screen height (cm) |
| sc_w | Screen width (cm) |
| talk_time | Battery backup time (hours) |
| three_g | 3G support (1 = Yes, 0 = No) |
| touch_screen | Touch screen availability (1 = Yes, 0 = No) |
| wifi | WiFi availability (1 = Yes, 0 = No) |
| **price_range** | Target variable <br> 0 = Low, 1 = Medium, 2 = High, 3 = Very High |

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing
- Checked for null values and data consistency  
- Scaled features using **StandardScaler** for uniform model input  
- Split dataset into **training (80%)** and **testing (20%)** sets  

### 2️⃣ Exploratory Data Analysis (EDA)
Visualized relationships and feature importance using **Matplotlib** and **Seaborn**:
- Distribution of mobile phone price ranges  
- Correlation heatmap of all features  
- Relationship plots:
  - **RAM vs Price Range**
  - **Battery Power vs Price Range**

### 3️⃣ Model Training
Trained multiple classification algorithms:
| Model | Description | Type |
|--------|-------------|------|
| Logistic Regression | Baseline linear model | Linear |
| Random Forest | Ensemble method using decision trees | Ensemble |
| Support Vector Machine (SVM) | RBF kernel for non-linear classification | Non-linear |
| XGBoost | Gradient boosting algorithm for optimized accuracy | Ensemble |

Each model was evaluated on test data using:
- **Accuracy**
- **Classification Report**
- **Confusion Matrix**

### 4️⃣ Model Tuning
Performed **GridSearchCV** on Random Forest to find the best combination of hyperparameters:
- `n_estimators`: [100, 200]
- `max_depth`: [10, 20, None]

---

## 📊 Model Evaluation Results

| Model | Accuracy (%) |
|--------|---------------|
| Logistic Regression | 91.5 |
| Random Forest (Tuned) | **97.3** |
| Support Vector Machine | 95.6 |
| XGBoost | **98.2** |

*(Accuracy may slightly vary depending on dataset split.)*

Each trained model was serialized as a `.pkl` file for deployment.

---

## 🧠 Technologies Used
- **Python 3.8+**
- **Libraries:**
  - `pandas`, `numpy`
  - `matplotlib`, `seaborn`
  - `scikit-learn`
  - `xgboost`
  - `pickle`

---
