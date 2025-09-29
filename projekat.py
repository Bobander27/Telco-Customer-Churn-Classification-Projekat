
# UVOZ BIBLIOTEKA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Import modela
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Postavke za bolji prikaz grafika
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)
pd.options.display.float_format = '{:.3f}'.format




# FAZA 1: UCITAVANJE I CISCENJE PODATAKA


try:
    
    df = pd.read_csv("telco_data.csv")
    print(f"Podaci uspesno ucitani. Oblik: {df.shape}")
except FileNotFoundError:
    print("Greska")
    exit()

# Uklanjanje nepotrebne kolone i obrada anomalija u TotalCharges
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna({'TotalCharges': 0}, inplace=True)

# Standardizacija vrednosti radi smanjenja broja kategorija
df.replace('No internet service', 'No', inplace=True)
df.replace('No phone service', 'No', inplace=True)
print("Podaci su  pripremljeni za analizu.")



# FAZA 2: EKSPLORATIVNA ANALIZA PODATAKA (EDA)



#  Analiza ciljne promenljive (Churn) - Potvrda disbalansa
plt.figure(figsize=(8, 5))
# ISPRAVKA WARNING-a: Dodat hue i legend=False da se izbegne FutureWarning
sns.countplot(data=df, x='Churn', hue='Churn', palette="viridis", legend=False)
plt.title('Distribucija Odliva Korisnika (Churn)')
plt.ylabel('Broj korisnika')
plt.xlabel('Churn')
plt.savefig("churn_distribucija.png")
plt.show()

#  Korelaciona matrica za numericke atribute
plt.figure(figsize=(10, 8))
# Konvertovanje 'Churn' u numericki format za korelaciju
df_corr = df.copy()
df_corr['Churn'] = df_corr['Churn'].map({'Yes': 1, 'No': 0})
numerical_features_corr = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
correlation_matrix = df_corr[numerical_features_corr].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Korelaciona matrica numerickih atributa')
plt.savefig("korelaciona_matrica.png")
plt.show()


#  Numericki Atributi vs. Churn
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
for col in numerical_features:
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x=col, hue='Churn', kde=True, multiple="stack", palette="husl")
    plt.title(f'Distribucija "{col}" u odnosu na Churn')
    plt.savefig(f"distribucija_{col}_vs_churn.png")
    plt.show()

#  Kategoricki Atributi vs. Churn
categorical_features = ['Contract', 'InternetService', 'TechSupport', 'OnlineSecurity', 'PaymentMethod', 'gender']
for col in categorical_features:
    plt.figure(figsize=(12, 7))
    sns.countplot(data=df, x=col, hue='Churn', palette="mako")
    plt.title(f'Odnos između "{col}" i Churn-a')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(f"odnos_{col}_vs_churn.png")
    plt.show()
print(" Kraj EDA ")



# FAZA 3: PRIPREMA PODATAKA (PREPROCESSING)


df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
X = df.drop('Churn', axis=1)
y = df['Churn']

# Definisanje numerickih i kategorickih kolona
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

# Kreiranje pajplajna za transformaciju
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='passthrough'
)

# Podela podataka
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fitovanje preprocesora i transformacija podataka
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Cuvanje imena kolona nakon OneHotEncoding-a
feature_names = numeric_cols + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols))
X_train_processed = pd.DataFrame(X_train_processed, columns=feature_names)
X_test_processed = pd.DataFrame(X_test_processed, columns=feature_names)
print(f"Podaci su obrađeni. Broj atributa nakon enkodiranja: {X_train_processed.shape[1]}")

# Primena SMOTE samo na trening set za rešavanje disbalansa
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)
print(f"Balansiran trening set sa SMOTE. Novi oblik: {X_train_smote.shape}")
print(" Kraj pripreme podataka")



# FAZA 4: HIPERPARAMETRIZACIJA I EVALUACIJA MODELA



# Definicija modela i njihovih pretraga parametara
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    # ISPRAVKA WARNING-a: Uklonjen use_label_encoder=False 
    "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss'),
    "LightGBM": LGBMClassifier(random_state=42, verbosity=-1)
}

param_grids = {
    "Logistic Regression": {'C': [0.1, 1, 10], 'penalty': ['l1', 'l2'], 'solver': ['liblinear', 'saga']},
    "Decision Tree": {'max_depth': [5, 10, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]},
    "Random Forest": {'n_estimators': [100, 200], 'max_depth': [10, 20], 'min_samples_split': [2, 5], 'min_samples_leaf': [1, 2]},
    "XGBoost": {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5, 7]},
    "LightGBM": {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'num_leaves': [20, 31, 40]}
}

best_estimators = {}
results_list = []

for model_name in models.keys():
    print(f"\n Treniranje modela: {model_name} ")
    model = models[model_name]
    param_grid = param_grids[model_name]

    # Koristimo RandomizedSearchCV za brze modele sa velikim prostorom pretrage
    if model_name in ["Random Forest", "XGBoost", "LightGBM"]:
        search = RandomizedSearchCV(estimator=model, param_distributions=param_grid, n_iter=10, scoring='f1', cv=5, n_jobs=-1, random_state=42, verbose=0)
    else:
        search = GridSearchCV(estimator=model, param_grid=param_grid, scoring='f1', cv=5, n_jobs=-1, verbose=0)

    search.fit(X_train_smote, y_train_smote)
    best_estimators[model_name] = search.best_estimator_

    print(f"Najbolji parametri: {search.best_params_}")
    y_pred_tuned = search.best_estimator_.predict(X_test_processed)

    # Cuvanje rezultatata
    results_list.append({
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred_tuned),
        'Precision': precision_score(y_test, y_pred_tuned),
        'Recall': recall_score(y_test, y_pred_tuned),
        'F1-Score': f1_score(y_test, y_pred_tuned)
    })
    print(f"\nIzveštaj o klasifikaciji za optimizovani model: {model_name}")
    print(classification_report(y_test, y_pred_tuned))

# Kreiranje DataFrame-a za poredjenje rezultata
results_df = pd.DataFrame(results_list).sort_values(by='F1-Score', ascending=False)
print("\n Uporedni prikaz performansi optimizovanih modela ")
print(results_df)



# FAZA 5: FINALNA EVALUACIJA I ANALIZA NAJBOLJEG MODELA



# Odabir najboljeg modela na osnovu F1-skora
best_model_name = results_df.iloc[0]['Model']
final_model = best_estimators[best_model_name]
print(f"Pobednicki model je: {best_model_name}")

# Unakrsna validacija za potvrdu stabilnosti modela
cv_scores = cross_val_score(final_model, X_train_smote, y_train_smote, cv=5, scoring='f1')
print(f"\nRezultati unakrsne validacije (F1-skor) za {best_model_name}:")
print(f"Skorovi: {cv_scores}")
print(f"Prosečan F1-skor: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# Analiza najuticajnijih atributa (Feature Importance)
if hasattr(final_model, 'feature_importances_'):
    importances = final_model.feature_importances_
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values('importance', ascending=False).head(15)

    plt.figure(figsize=(12, 8))
    # ISPRAVKA WARNING-a: Dodat 'hue' i 'legend=False' da se izbegne FutureWarning
    sns.barplot(x='importance', y='feature', data=feature_importance_df, hue='feature', palette='rocket', legend=False, dodge=False)
    plt.title(f'Top 15 najuticajnijih atributa za model {best_model_name}')
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()
else:
    print(f"\nModel {best_model_name} ne podržava direktno 'feature_importances_'.")
    if isinstance(final_model, LogisticRegression):
        # Prikaz koeficijenata za Logističku Regresiju
        coeffs = pd.DataFrame(final_model.coef_[0], index=feature_names, columns=['Coefficient'])
        coeffs_sorted = coeffs.reindex(coeffs.Coefficient.abs().sort_values(ascending=False).index).head(15)
        print("\nTop 15 najuticajnijih koeficijenata (Logisticka Regresija):")
        print(coeffs_sorted)



# FAZA 6: CUVANJE ARTEFAKATA (MODEL I PREPROCESOR)

# Cuvamo i model i preprocesor zajedno u jednom fajlu radi lakse upotrebe
artifacts = {
    'preprocessor': preprocessor,
    'model': final_model
}
model_filename = f"{best_model_name.replace(' ', '_').lower()}_churn_predictor.pkl"
with open(model_filename, 'wb') as file:
    pickle.dump(artifacts, file)

print(f"Pobednicki model ({best_model_name}) i preprocesor su sačuvani u fajl: '{model_filename}'")
print("\n--- KRAJ  ---")