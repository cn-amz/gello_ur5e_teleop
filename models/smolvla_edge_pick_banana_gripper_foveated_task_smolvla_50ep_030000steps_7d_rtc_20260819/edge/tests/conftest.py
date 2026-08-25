import os
import sys

# Add BOTH deploy/ (so `edge.xxx` package-style imports resolve) and deploy/edge/
# (so top-level imports work as a fallback).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))          # deploy/edge/
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))  # deploy/
