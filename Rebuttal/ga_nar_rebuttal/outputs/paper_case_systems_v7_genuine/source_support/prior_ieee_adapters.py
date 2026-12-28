"""All six application systems plus the synthetic baseline, with raw outputs."""
from pathlib import Path
import json
from sections import np,la,sha,make
ROOT=Path(__file__).resolve().parents[1]
configs=json.loads((Path(__file__).resolve().parent/'selected_sections.json').read_text(encoding='utf-8'))
REGISTRY={c['system']:(lambda c=c:make(c)) for c in configs}
