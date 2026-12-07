# Reproduction check

The cleaned script was run end to end on the four uploaded NOAA revisions on December 7, 2026, using the pinned numerical packages in requirements.txt. All four 2024 confusion matrices reproduced the original Colab counts exactly, including 537 detected, 1,935 missed, and 972 false alarms for the selected model. No model settings or cutoffs were changed during this check.

Notebook changes are organizational: descriptive comments, removal of a duplicated time-comparison block, relative data/result paths with Colab defaults, and an updated implementation overview. Figures are exported separately to keep the notebook readable in git. The original Colab document remains available from the README.
