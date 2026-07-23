"""
Machine-learning package for the House Price Prediction Platform.

This package is intentionally decoupled from Django: it contains no Django
imports and can be run or tested as a standalone pipeline. The Django layer
consumes it through a thin service boundary.

Modules
-------
preprocessing : data cleaning, encoding, scaling, and train/test splitting.
trainer       : training of the candidate regression models.
evaluator     : metric computation and best-model selection.
predictor     : loading the persisted model and running inference.
"""
