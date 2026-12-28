"""Reproduce the INSP recommendation benchmark (same as ``nlsexplorer reproduce``)."""
from nlsexplorer.reproduce import reproduce_recommendation

result = reproduce_recommendation()
raise SystemExit(0 if result.passed else 1)
