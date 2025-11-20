#  Credit Scoring Model — German Credit Dataset

This project implements a complete machine learning pipeline for predicting credit default risk using the classical **Statlog German Credit Dataset**.

The goal of the model is to estimate the probability that a customer will default on a loan.  
This type of solution is widely used in:

- banking credit decision automation  
- risk management  
- portfolio monitoring  
- early detection of risky customers  

The project follows best practices used in the financial industry:  
**interpretability**, **stability**, and **explainability**.

---

##  Project Structure

project/
│
├── data/
│ ├── german.data
│ └── german_credit.csv
│
├── main_structured.ipynb # Main ML notebook
├── README.md # Project description (Russian)
├── README_EN.md # Project description (English)
└── requirements.txt # Dependencies

---

##  Dataset Description

The dataset contains:

- **1000 customers**
- **20 input features**
- **1 target variable**:
  - `1` — default  
  - `0` — no default  

Feature types:

- **7 numerical features**
- **13 categorical features**

After preprocessing and One-Hot Encoding, the feature space becomes:

 **61 numerical features**

---

##  Methodology

### 1. Exploratory Data Analysis (EDA)
- checking for missing values  
- analyzing distributions  
- identifying outliers  
- examining class imbalance  

### 2. Preprocessing
- train/test split  
- scaling numerical features  
- One-Hot Encoding of categorical variables  
- ensuring all features become numeric  

### 3. Handling Class Imbalance
The dataset is imbalanced (70% good clients, 30% bad).

We applied **SMOTE** to oversample the minority class (default = 1), increasing it from 240 to 560 samples.

### 4. Model: XGBoost
Hyperparameters used:

- n_estimators = 150  
- max_depth = 5  
- learning_rate = 0.05  
- subsample = 0.9  
- colsample_bytree = 0.9  

### 5. Evaluation Metrics

| Metric | Value |
|--------|--------|
| **AUC-ROC** | **0.7857** |
| Recall (class 1) | 0.55 |
| Precision (class 1) | 0.59 |
| F1-score | 0.57 |

 The model distinguishes risky customers well, although further tuning could improve recall.

---

Optimized model

| Metric | Value |
|--------|--------|
| **AUC-ROC** | **0.7932** |
| Recall (class 1) | 0.75 |
| Precision (class 1) | 0.51 |
| F1-score | 0.60 |

##  Key Risk Drivers (SHAP Summary)

The most impactful features identified by SHAP:

1. **Status** — checking account status  
2. **Duration** — loan duration  
3. **CreditAmount** — loan amount  
4. **CreditHistory** — customer credit history  

These features are typical risk indicators used in real banking scoring models.

---

##  Local Explanation of a Single Prediction (SHAP Force Plot)

Example:

**Customer #0** has a higher predicted risk of default due to:

- a long loan duration  
- low bank account balance  
- high credit amount  

However, the risk is partially reduced by:

- stable employment  
- ownership of valuable property  

This type of explanation makes the model transparent and suitable for financial institutions.

---

##  How to Run the Project

### 1. Install dependencies

### 2. Run Jupyter Notebook

### 3. Open

---

##  Possible Improvements

To further enhance the model:

- hyperparameter tuning (Optuna, GridSearchCV)
- adjusting classification threshold
- more advanced feature engineering
- model calibration (Platt scaling, isotonic regression)
- cross-validation  
- ensemble models  

---

# Credit Scoring Model — German Credit Dataset

Этот проект представляет собой полный ML-пайплайн для построения модели предсказания кредитного риска (default / non-default) на основе классического датасета **Statlog German Credit**.

Модель автоматически оценивает вероятность дефолта клиента и может использоваться для:
- автоматизации принятия кредитных решений,
- оценки рисков портфеля,
- выявления проблемных клиентов заранее.

Проект ориентирован на требования финансовых организаций: интерпретируемость, стабильность и объяснимость модели.

---

##  Структура проекта

project/
│
├── data/
│ ├── german.data
│ └── german_credit.csv
│
├── main_structured.ipynb # Основной ML-ноутбук
├── README.md # Описание проекта
└── requirements.txt # Зависимости

---

##  Описание данных

Датасет содержит:

- **1000 клиентов**
- **20 входных признаков**
- **1 целевая переменная**:  
  - `1` — default  
  - `0` — no default  

Типы признаков:

- **Числовых**: 7  
- **Категориальных**: 13  
- После OneHotEncoding итоговая размерность: **61 признаков**.

---

##  Методология

### 1. EDA  
- проверка пропусков  
- распределение признаков  
- поиск выбросов  
- дисбаланс классов  

### 2. Предобработка  
- разделение train/test  
- масштабирование числовых признаков  
- кодирование категориальных  
- проверка, что все признаки → числовые  

### 3. Борьба с дисбалансом  
Использован **SMOTE**, который увеличил количество примеров класса 1 с 240 до 560.

### 4. Модель: XGBoost  
Гиперпараметры:

- n_estimators = 150  
- max_depth = 5  
- learning_rate = 0.05  
- subsample = 0.9  
- colsample_bytree = 0.9  

### 5. Оценка качества  

| Метрика | Значение |
|--------|----------|
| **AUC-ROC** | **0.7857** |
| Recall (класс 1) | 0.55 |
| Precision (класс 1) | 0.59 |
| F1-score | 0.57 |

 Модель хорошо различает классы, но ещё может быть улучшена через tuning.

---

Оценка оптимизированной модели

| Метрика | Значение |
|--------|----------|
| **AUC-ROC** | **0.7923** |
| Recall (класс 1) | 0.75 |
| Precision (класс 1) | 0.51 |
| F1-score | 0.60 |

##  Ключевые факторы риска (SHAP Summary)

ТОП-признаки:

1. **Status** — статус банковского счёта  
2. **Duration** — срок кредита  
3. **CreditAmount** — сумма кредита  
4. **CreditHistory** — кредитная история  

Эти признаки дают наибольший вклад в риск дефолта.

---

##  Объяснение решения для конкретного клиента (SHAP Force Plot)

Пример:

**Клиент №0** получил повышенный риск дефолта из-за:

- длительного срока займа  
- низкого баланса на счёте  
- высокой суммы кредита  

Однако его риск частично снизили:

- стабильное трудоустройство  
- наличие имущества  

Это делает модель полностью интерпретируемой для банков.

---

## ▶ Как запустить

### 1. Установка зависимостей
### 2. Запуск Jupyter Notebook
### 3. Открыть проект

---

## 🚀 Как улучшить модель

- подбор порога классификации  
- подбор гиперпараметров (Optuna)  
- кросс-валидация  
- расширенный feature engineering  
- ансамбли моделей  
- калибровка вероятностей  

---