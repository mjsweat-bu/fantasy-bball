"""Machine-learning models for fantasy-bball (player projections, availability) and their MLflow tracking.

MLflow and the model libraries are imported lazily inside functions, so `import fbb.ml...` works in the
slim cloud install (requirements-analysis.txt), which has no ML libraries.
"""
