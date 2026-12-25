"""PrognoGen: predicting breast-cancer mortality from clinical and genomic data (METABRIC)."""

import os

# Figures are saved to files, never opened in a window. Without this, matplotlib starts Tk on
# Windows, which sometimes fails. Notebooks set their own backend first, so they are not affected.
os.environ.setdefault("MPLBACKEND", "Agg")

__version__ = "1.0.0"
