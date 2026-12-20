"""Extend the pinned Henge guide's list of SAM object prompts."""
from pathlib import Path
import shutil

nodes = Path('/app/backend/comfy_nodes/henge')
shutil.copyfile('blend.py',nodes/'paw_blend.py')
path = nodes/'__init__.py'
source = path.read_text()
needle = "if noun not in ['phone','microphone',"
assert source.count(needle) == 1
source = source.replace(needle,needle+"'sheet of paper','flag',")
source += "\nfrom .paw_blend import PawComposite,PawGuide; NODE_CLASS_MAPPINGS['PawGuide']=PawGuide\nNODE_CLASS_MAPPINGS['PawComposite']=PawComposite\n"
compile(source,str(path),'exec')
path.write_text(source)
