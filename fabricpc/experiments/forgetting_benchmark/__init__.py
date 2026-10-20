"""Continual-learning forgetting benchmark for FabricPC.

Implements the Task 1 protocol: sequential training T1 -> ... -> TN, a
stage-by-task performance matrix A(i, j), and forgetting, ACC, BWT and FWT
metrics. The public API is exported here as the modules are implemented.
"""
