from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from conformalpy.classifier.conformal_classifier import ConformalClassifier
from conformalpy.nonconformity.classification import prob_complement_nonconformity

def test_conformal_classifier_predict_basic():
    # Generate toy binary classification dataset
    X, y = make_classification(
        n_samples=200, n_features=5, n_informative=3, n_redundant=0,
        random_state=42, n_classes=2
    )

    # Split into train / calibration / test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Train a simple classifier
    model = LogisticRegression(solver="liblinear")
    model.fit(X_train, y_train)

    # Initialize conformal classifier
    conformal = ConformalClassifier(
        model=model,
        alpha=0.1,
        nonconformity_function=prob_complement_nonconformity,
        mondrian=False  # test ICP
    )

    # Calibrate
    conformal.calibrate(X_calib, y_calib)

    # Predict
    prediction_sets = conformal.predict(X_test)

    # Assertions
    assert isinstance(prediction_sets, list)
    assert len(prediction_sets) == len(X_test)
    assert all(isinstance(s, list) for s in prediction_sets)
    assert all(all(isinstance(label, int) for label in s) for s in prediction_sets)
    assert all(all(label in [0, 1] for label in s) for s in prediction_sets)

    # Optional: At least some predictions should be of size 1 or 2
    set_sizes = [len(s) for s in prediction_sets]
    assert any(size == 1 for size in set_sizes)
