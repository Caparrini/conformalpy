Publishing conformalpy to TestPyPI and PyPI
===========================================

This document describes how to trigger the GitHub Actions workflows that
publish the ``conformalpy`` package to TestPyPI and PyPI.

There are two independent workflows defined in the repository:

* ``publish-testpypi.yml`` – uploads to **TestPyPI**
* ``publish-pypi.yml`` – uploads to **PyPI**

Both workflows are fully automated and only require pushing specific tags
or publishing a GitHub release.


Triggering the TestPyPI workflow
--------------------------------

**Workflow file:** ``.github/workflows/publish-testpypi.yml``

**Purpose:**
Used to verify that the package builds and uploads correctly to the
`TestPyPI <https://test.pypi.org/>`_ environment before performing a
real release.

**Trigger condition:**
A Git tag that ends with ``-test`` is pushed to the repository.

**How to trigger it:**

.. code-block:: bash

    # Create a tag for the test release
    git tag v0.1.0-test

    # Push the tag to GitHub to start the workflow
    git push origin v0.1.0-test

Once the workflow runs successfully, the new test package will appear at:

https://test.pypi.org/project/conformalpy/


Triggering the PyPI workflow
----------------------------

**Workflow file:** ``.github/workflows/publish-pypi.yml``

**Purpose:**
Publishes the official ``conformalpy`` release to the
`Python Package Index <https://pypi.org/>`_.

**Trigger condition:**
A new **GitHub release** is published (for example, tag ``v0.1.0``).

**How to trigger it:**

1. Go to the project’s `GitHub Releases page
   <https://github.com/caparrini/conformalpy/releases>`_.
2. Click **“Draft a new release”**.
3. Set the tag name (e.g. ``v0.1.0``) and title for the release.
4. Click **“Publish release”**.

Once published, the GitHub Action *Publish conformalpy to PyPI* will run
automatically and upload the package to:

https://pypi.org/project/conformalpy/


Notes
-----

* The necessary authentication tokens are stored as GitHub Secrets:
  * ``TEST_PYPI_API_TOKEN`` – used by the TestPyPI workflow.
  * ``PYPI_API_TOKEN`` – used by the PyPI workflow.
* These workflows are intended to be triggered **only** from tags or
  releases — there is no need to run them manually.
* Tags ending with ``-test`` → **TestPyPI**
* Regular version tags (e.g. ``v0.1.0``) → **PyPI**

