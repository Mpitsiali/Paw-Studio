import hmac
import secrets
import os
from pathlib import Path
import tempfile
import threading
import time
import traceback

from flask import Flask, abort, request, send_file
from waitress import serve

from idle import Idle
import models

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 95_000_000
idle = Idle()
folder = Path(tempfile.mkdtemp())
state = dict(ready=False, message='Starting studio', percent=0, error='', clip=False,
             preview=False, opening=None, sample=None, video=False, version=0)
password = os.getenv('STUDIO_PASSWORD', '')
if password.strip().startswith('{{'):
    password = ''
if not password:
    print('Set STUDIO_PASSWORD using Runpod Secrets. Stop this pod now.')


@app.before_request
def protect():
    if request.path == '/health':
        return 'ok'
    auth = request.authorization
    if not password or not auth or auth.username != 'studio' or not hmac.compare_digest(
            (auth.password or '').encode(), password.encode()):
        return 'Enter your studio password', 401, {'WWW-Authenticate': 'Basic realm="Pet Studio"'}
    if request.method == 'POST' and request.headers.get('X-Studio') != '1':
        abort(403)


@app.after_request
def private(response):
    response.headers.update({'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY',
                             'X-Content-Type-Options': 'nosniff'})
    return response


def progress(message, percent):
    with idle.lock:
        state.update(message=message, percent=percent)


def setup():
    if not password or not all(os.getenv(k) for k in ('RUNPOD_POD_ID','RUNPOD_API_KEY')):
        raise ValueError('Missing password or pod credentials. Stop the pod in Runpod.')
    progress('Checking storage', 0)
    try:
        if models.ROOT.is_symlink():
            raise OSError('Invalid cache mount')
        models.ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=models.ROOT) as probe:
            probe.write(b'check')
            probe.flush()
    except OSError as exc:
        raise ValueError('Cannot write to /workspace/pet-studio. Stop the pod and check the volume permissions.') from exc
    import engine
    engine.preflight()
    progress('Checking saved files', 0)
    models.prepare(progress)
    progress('Checking person selection', 100)
    engine.detectors()
    state.update(ready=True)


def run(job, *args):
    try:
        job(*args)
        progress('Your video is ready' if state['video'] else '', 100 if state['video'] else 0)
    except Exception as exc:
        traceback.print_exc()
        state.update(error=str(exc)[:180] if type(exc) is ValueError else
                     'Could not finish. Check pod logs. Stop the pod if you’re done.',
                     percent=0, message='')
    finally:
        try:
            if state['ready']:
                import engine
                engine.release()
        finally:
            state['version'] += 1
            idle.finish()


@app.get('/')
def home():
    return send_file('index.html')


@app.get('/status')
def status():
    with idle.lock:
        return dict(state, busy=idle.busy, left=idle.left(), notice=idle.notice)


@app.post('/activity')
def activity():
    idle.touch()
    return '', 204


@app.get('/file/<kind>')
def media(kind):
    names = {'sample':'sample.mp4','clip':'001.png', 'preview':'preview.mp4', 'opening':'opening.webp', 'video':'pet.mp4','raw':'unblended.mp4'}
    if kind not in names or not state['video' if kind=='raw' else kind]:
        abort(404)
    if kind not in ('video','raw'):
        return send_file(folder/names[kind])
    if not idle.begin():
        abort(409)
    try:
        result = send_file(folder/names[kind], as_attachment=True)
        result.direct_passthrough = False
        result.call_on_close(idle.finish)
        return result
    except Exception:
        idle.finish()
        raise


def decode():
    import engine
    engine.decode(folder)
    state.update(clip=True)


def select(point):
    import engine
    engine.preview(folder, point, progress)
    state.update(preview=True)


def opening(method):
    import engine
    engine.prepare_opening(folder, progress, method)
    state.update(opening=method+"-"+secrets.token_hex(16))


def sample(quality, method, action):
    import engine
    engine.generate(folder,quality,progress,method,action,use_opening=True,sample=True)
    state.update(sample=secrets.token_hex(16))


def create(quality, method, action, use_opening=False):
    import engine
    if not use_opening:
        opening(method)
    engine.generate(folder, quality, progress, method, action, use_opening=True)
    state.update(video=True)


@app.post('/job/<name>')
def submit(name):
    if not idle.begin():
        abort(409)
    started = False
    try:
        method = 'character'
        action = request.form.get('action','').strip()
        if len(action)>700:
            abort(400)
        if name == 'setup' and not state['ready']:
            task = (setup,)
        elif not state['ready']:
            abort(409)
        elif name == 'clip':
            source = request.files['clip']
            state.update(clip=False, preview=False, opening=None, sample=None, video=False)
            for path in folder.iterdir():
                path.unlink()
            source.save(folder/'source')
            task = (decode,)
        elif name == 'select' and state['clip']:
            point = [float(request.form[k]) for k in ('x','y')]
            if not all(0 <= v <= 1 for v in point):
                abort(400)
            state.update(preview=False, opening=None, sample=None, video=False)
            task = (select, point)
        elif name in ('render','sample') and state['preview']:
            quality = request.form['quality']
            if not (state['opening'] or '').startswith(method+'-') or request.form.get('opening') != state['opening']:
                abort(409)
            if quality not in ('Draft','Standard','High'):
                abort(400)
            if name == 'sample':
                state.update(sample=None)
                task = (sample, quality, method, action)
            else:
                state.update(video=False)
                task = (create, quality, method, action, True)
        elif name in ('opening','create') and state['preview']:
            photos = request.files.getlist('photos')
            quality = request.form['quality']
            if not 1 <= len(photos) <= 4 or quality not in ('Draft','Standard','High'):
                abort(400)
            for path in folder.glob('photo*'):
                path.unlink()
            for i, photo in enumerate(photos):
                photo.save(folder/f'photo{i}')
            state.update(video=False)
            state.update(opening=None,sample=None)
            task = (opening, method) if name == 'opening' else (create, quality, method, action)
        else:
            abort(400)
        state.update(error='', message='Preparing…', percent=1)
        threading.Thread(target=run, args=task, daemon=True).start()
        started = True
        return '', 202
    finally:
        if not started:
            idle.finish()


def monitor():
    while True:
        time.sleep(1)
        idle.tick()


if __name__ == '__main__':
    idle.begin()
    threading.Thread(target=monitor, daemon=True).start()
    threading.Thread(target=run, args=(setup,), daemon=True).start()
    serve(app, host='0.0.0.0', port=7860, threads=6, max_request_body_size=96_000_000)
