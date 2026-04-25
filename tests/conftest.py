import matplotlib
import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True, scope="function")
def matplotlib_setup():
    # Switch to Agg backend for non-interactive testing
    matplotlib.use("Agg")
    yield
    # Close all figures to prevent memory leaks
    plt.close("all")
