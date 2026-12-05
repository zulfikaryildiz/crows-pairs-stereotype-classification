# Bron: thesiss.ipynb, cel 197, de originele create_model-functie.
# Vereist de imports hieronder; dit bestand definieert de oorspronkelijke modellen.
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

def create_model(name):

    if name == "Dummy":
        return DummyClassifier(
            strategy="stratified",
            random_state=42
        )

    if name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                random_state=42
            )
        )

    if name == "RBF-SVM":
        return make_pipeline(
            StandardScaler(),
            SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale"
            )
        )

    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=2
        )

    if name == "MLP":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="lbfgs",
                alpha=0.01,
                max_iter=500,
                random_state=42
            )
        )

    raise ValueError(f"Unknown model: {name}")

