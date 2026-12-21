"""Expose the pinned guide's existing foreground protection for compositing."""
from pathlib import Path

path = Path('/app/backend/comfy_nodes/henge/__init__.py')
source = path.read_text()
allowed = "'sheet of paper','flag',"
assert source.count(allowed)==1
source = source.replace(allowed,allowed+"'held object','foreground furniture','handheld device',")
needle = '            if bool(object_mask.any()):region=region*(~object_mask).float()'
assert source.count(needle)==1
source = source.replace(needle,needle+"\n            attention_regions['paw_protected']=object_mask")
source += "\nfrom .silhouette import PawSilhouette\nNODE_CLASS_MAPPINGS['PawSilhouette']=PawSilhouette\n"
source += "\nfrom .finish import PawMotionGuide\nNODE_CLASS_MAPPINGS['PawMotionGuide']=PawMotionGuide\n"
compile(source,str(path),'exec')
path.write_text(source)
