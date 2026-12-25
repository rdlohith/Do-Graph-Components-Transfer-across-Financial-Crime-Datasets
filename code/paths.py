"""Locations of the raw datasets and of derived files; set FCE_DATA and FCE_CACHE to override."""
import os

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('FCE_DATA', os.path.join(_REPO, 'data'))
CACHE = os.environ.get('FCE_CACHE', os.path.join(_REPO, 'cache'))
