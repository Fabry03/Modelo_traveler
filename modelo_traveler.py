import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# Cargar los datos
data = pd.read_csv('c:/Users/salas/Desktop/UTB/9no/IA/3er corte/Traveler/test.csv')

# Seleccionar las columnas relevantes y eliminar filas con valores nulos
data = data[['Comentario', 'Sentimiento']].dropna()

# Separar los datos en características (X) y etiquetas (y)
X = data['Comentario']
y = data['Sentimiento']

# Dividir los datos en conjuntos de entrenamiento y prueba
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_df=0.9)),
    ('clf', LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=2000)),
])

param_grid = {
    'tfidf__ngram_range': [(1, 1), (1, 2)],
    'tfidf__min_df': [1, 2],
    'clf__C': [0.5, 1.0, 2.0],
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1,
)

grid.fit(X, y)

print("Mejores hiperparámetros:", grid.best_params_)
print("Mejor F1 macro (CV):", grid.best_score_)

best_model = grid.best_estimator_

y_pred_cv = cross_val_predict(best_model, X, y, cv=cv, n_jobs=-1)
print(classification_report(y, y_pred_cv, zero_division=0))

best_model.fit(X, y)

# Guardar el modelo entrenado
joblib.dump(best_model, 'sentiment_model.pkl')

test_data = pd.read_csv('c:/Users/salas/Desktop/UTB/9no/IA/3er corte/Traveler/test.csv')
test_texts = test_data['Comentario'].fillna('')
test_ids = test_data['ID']

test_predictions = best_model.predict(test_texts)

label_to_code = {
    'negativo': 0,
    'neutral': 1,
    'positivo': 2,
}

test_predictions_codes = [label_to_code[label] for label in test_predictions]

submission = pd.DataFrame({
    'ID': test_ids,
    'Sentimiento': test_predictions_codes,
})
submission.to_csv('submission_traveler.csv', index=False)

print("Modelo entrenado y guardado como sentiment_model.pkl")
print("Archivo de envío generado: submission_traveler.csv")
