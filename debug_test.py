import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, '/workspace/conformalpy')
from conformalpy.plots.classification import plot_conformal_coverage_vs_confidence
print("Import successful")

# Try to call the function
calibration_scores = np.random.uniform(0, 1, 50)
probs_test = np.random.dirichlet([1, 1], 50)
y_test = np.random.randint(0, 2, 50)

try:
    fig, ax = plot_conformal_coverage_vs_confidence(
        calibration_scores=calibration_scores,
        probs_test=probs_test,
        y_test=y_test,
        alphas=np.arange(0.1, 1.0, 0.2),
    )
    print("Function call successful")
    print(f"Type of fig: {type(fig)}")
    print(f"Type of ax: {type(ax)}")
except Exception as e:
    print(f"Error calling function: {e}")
    import traceback
    traceback.print_exc()