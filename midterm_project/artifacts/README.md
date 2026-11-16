# Trained model

Run `python train.py` after downloading data and installing the development
dependencies. This creates `model.joblib` with the fitted preprocessing pipeline,
classifier, validation-selected threshold, feature schema, and provenance metadata.
The notebook creates the same artifact using the same training function.

`model.joblib` is generated locally and ignored by Git. Train it before starting
the API or building Docker. Use the pinned runtime dependency versions when
loading the model. Only load artifacts from trusted training runs: joblib/pickle
files can execute Python code.
