"""
Shared pytest setup for the prototype/ test suite.

test_regression_suite.py never imports Django models (it only exercises
taxonomy.classification.classifier, which is framework-agnostic), so it
never needed this. test_image_classification.py imports taxonomy.tasks,
which pulls in taxonomy.models -- Django needs to be configured before
that import happens, or it raises AppRegistryNotReady.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402
django.setup()
