"""Sequential benchmark runner.

Runs T1 -> ... -> TN with caller-supplied train and evaluate callables,
applies the evaluation schedule (including FWT pre-evaluations and the
initial-model baseline), and records run metadata.
"""
