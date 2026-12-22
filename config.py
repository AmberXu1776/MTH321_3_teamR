# -*- coding: utf-8 -*-
"""Path configuration for the P3 code and data package."""
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data_package")
RESULTS = os.path.join(DATA_DIR, "results")
FIGS = os.path.join(DATA_DIR, "figures")
RAW_LOGS = os.path.join(DATA_DIR, "raw_logs")
