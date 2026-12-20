"""Start the web app without requiring volume ownership changes."""
import os
from pathlib import Path
import stat
import sys

CACHE = Path('/workspace/pet-studio')
STUDIO = 10001


def prepare_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    fd = os.open(CACHE, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid == STUDIO or info.st_mode & stat.S_IWOTH and info.st_mode & stat.S_IXOTH:
            return []
        try:
            os.fchown(fd, STUDIO, STUDIO)
            return []
        except PermissionError:
            # Some mounted volumes deny chown. Share only this directory
            # with its owning group. Never recursively modify cached files.
            print('Volume restricts chown. Using the cache directory group.')
            if info.st_mode & 0o070 != 0o070:
                os.fchmod(fd, stat.S_IMODE(info.st_mode) | 0o070)
            return [info.st_gid]
    finally:
        os.close(fd)


def main():
    os.chdir(Path(__file__).resolve().parent)
    os.umask(0o022)
    if os.getuid() == 0:
        groups = []
        try:
            groups = prepare_cache()
        except OSError as exc:
            # Already-writable volumes may also reject chmod. Test write
            # access under the final identity inside the setup screen.
            print(f'Cache permissions unchanged: {exc}')
        os.setgroups(groups)
        os.setgid(STUDIO)
        os.setuid(STUDIO)
    print(f'Starting Paw Studio on port 7860 as UID {os.getuid()}')
    os.execv(sys.executable, [sys.executable, 'server.py'])


if __name__ == '__main__':
    main()
