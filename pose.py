"""ViTPose-H whole-body detection on the selected person's crop."""
import cv2
import numpy as np

from tracking import bounds


class WholeBody:
    def __init__(self, path, gpu=True):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ['CPUExecutionProvider']
        if gpu:
            providers.insert(0, 'CUDAExecutionProvider')
        self.net = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.input = self.net.get_inputs()[0].name
        print('Pose execution:', self.net.get_providers())

    def __call__(self, frame, mask):
        x, y, right, bottom = bounds(mask)
        height = 1.25 * max(bottom-y, (right-x)*4/3)
        scale = 256 / height
        transform = np.float32([[scale, 0, 96-(x+right)*scale/2],
                                [0, scale, 128-(y+bottom)*scale/2]])
        crop = cv2.warpAffine(frame, transform, (192,256))
        crop = (crop/255. - [.485,.456,.406]) / [.229,.224,.225]
        batch = np.ascontiguousarray(crop.transpose(2,0,1)[None], dtype=np.float32)
        heat = self.net.run(None, {self.input:batch})[0][0]
        if heat.ndim != 3 or heat.shape[0] != 133:
            raise RuntimeError(f'Unexpected whole-body pose output {heat.shape}')
        n, h, w = heat.shape
        rows, cols = np.divmod(heat.reshape(n,-1).argmax(1), w)
        joints = np.arange(n)
        confidence = heat[joints, rows, cols]
        # Refine the peak by a quarter pixel toward its stronger neighbour.
        smooth = np.stack([cv2.GaussianBlur(channel, (3,3), 0) for channel in heat])
        dx = smooth[joints,rows,(cols+1).clip(max=w-1)] - smooth[joints,rows,(cols-1).clip(min=0)]
        dy = smooth[joints,(rows+1).clip(max=h-1),cols] - smooth[joints,(rows-1).clip(min=0),cols]
        coords = np.stack([(cols+.25*np.sign(dx))*192/w, (rows+.25*np.sign(dy))*256/h], axis=-1)
        coords = (coords - transform[:,2])/scale
        return np.column_stack((coords, confidence)).astype(np.float32)
