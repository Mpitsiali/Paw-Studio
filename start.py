import os
from pathlib import Path

if os.getuid() == 0:
    root = Path('/workspace/pet-studio')
    root.mkdir(exist_ok=True, parents=True)
    if root.is_symlink():
        raise RuntimeError('Invalid cache mount')
    os.chown(root, 10001, 10001)
    os.setgroups([])
    os.setgid(10001)
    os.setuid(10001)
os.execvp('python', ['python', 'server.py'])
