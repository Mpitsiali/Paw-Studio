"""Run inside Docker build as root. No GPU, credentials or model downloads."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import requests

cache = Path('/workspace/pet-studio')
assert not cache.exists()
for restricted in (False, True):
    cache.mkdir(parents=True, mode=0o755)
    cmd = [sys.executable, '/app/start.py']
    if restricted:
        cmd = [sys.executable, '-c', """
import os, runpy
os.chdir('/app')
def deny(*args):
    raise PermissionError(1, 'Operation not permitted', '/workspace/pet-studio')
os.chown = os.fchown = deny
runpy.run_path('/app/start.py', run_name='__main__')
"""]
    env = dict(os.environ, STUDIO_PASSWORD='test', RUNPOD_API_KEY='test',
               RUNPOD_POD_ID='test', CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1')
    with subprocess.Popen(cmd, cwd='/', env=env) as process:
        try:
            url = 'http://127.0.0.1:7860'
            for _ in range(120):
                assert process.poll() is None, 'Startup process exited'
                try:
                    if requests.get(url+'/health', timeout=2).text == 'ok':
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError('No web service on port 7860')
            assert requests.get(url+'/', timeout=3).status_code == 401
            uid = next(line for line in Path(f'/proc/{process.pid}/status').read_text().splitlines()
                       if line.startswith('Uid:'))
            assert uid.split()[1] == '10001'
            for _ in range(120):
                state = requests.get(url+'/status', auth=('studio','test'), timeout=3).json()
                if not state['busy']:
                    break
                time.sleep(.5)
            assert '48 GB' in state['error'], state
            print(f'Boot test passed, restricted chown={restricted}: reached GPU check')
        finally:
            process.terminate()
            process.wait(timeout=10)
    shutil.rmtree(cache)
