import os
import threading
import time

import requests


def stop():
    pod = os.environ['RUNPOD_POD_ID']
    key = os.environ['RUNPOD_API_KEY']
    result = requests.post(f'https://api.runpod.io/v2/pods/{pod}/action',
                           headers={'Authorization': 'Bearer ' + key},
                           json={'action': 'stop'}, timeout=15)
    result.raise_for_status()


class Idle:
    def __init__(self, clock=time.monotonic):
        self.lock = threading.RLock()
        self.clock = clock
        self.last = clock()
        self.busy = False
        self.stopping = False
        self.notice = ''
        self.retry = 0

    def begin(self):
        with self.lock:
            if self.busy or self.stopping:
                return False
            self.busy = True
            return True

    def finish(self):
        with self.lock:
            self.busy = False
            self.touch()

    def touch(self):
        with self.lock:
            if not self.stopping:
                self.last = self.clock()

    def left(self):
        with self.lock:
            return 600 if self.busy else max(0, 600 - (self.clock()-self.last))

    def tick(self, action=stop):
        with self.lock:
            if self.left() or self.clock() < self.retry:
                return
            self.stopping = True
            self.retry = self.clock()+45
            self.notice = 'Stopping pod. Confirm Stopped in Runpod.'
        try:
            action()
        except Exception:
            self.notice = 'Automatic stop failed. Stop the pod in Runpod now. Retrying…'
