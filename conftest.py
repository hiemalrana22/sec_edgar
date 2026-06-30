"""Make the project root importable so `import config` / `from src...` work under pytest."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
