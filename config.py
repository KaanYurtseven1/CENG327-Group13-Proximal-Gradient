"""Proposed starting settings; agree as a team before experiments."""
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_ITER = 5000
TOL = 1e-6
SPARSITY_TOL = 1e-6
# Select lambda using training/validation data for each dataset.
# Use the same selected lambda for all solvers on that dataset.
