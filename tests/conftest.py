import sys
from pathlib import Path

# v1/ isn't a package, so put it on the path for imports like `from corpus import Corpus`
sys.path.insert(0, str(Path(__file__).parent.parent / "v1"))
