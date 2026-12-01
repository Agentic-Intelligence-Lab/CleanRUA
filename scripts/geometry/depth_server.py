"""GPU HTTP adapter for Apple's Depth Pro (https://github.com/apple-aiml-research/ml-depth-pro).

Install Depth Pro and its checkpoint on the GPU server, then run this script there.
The agent sends RGB PNG and K only. No scene, simulator, object ID, or task-specific data is accepted.
"""
import argparse
import base64
import io
import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image


def handler(predict):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200 if self.path == '/health' else 404, {'model': 'Depth Pro'})

        def do_POST(self):
            if self.path != '/predict':
                self.reply(404, {'error': 'Use /predict'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 20_000_000:
                    raise ValueError('Invalid request length')
                body = json.loads(self.rfile.read(length))
                if set(body) != {'rgb_png_base64', 'intrinsic_K'}:
                    raise ValueError('Expected only rgb_png_base64 and intrinsic_K')
                image = Image.open(io.BytesIO(base64.b64decode(body['rgb_png_base64'], validate=True))).convert('RGB')
                intrinsic = np.asarray(body['intrinsic_K'], float)
                if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
                        or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
                        or not np.allclose(intrinsic[2], [0, 0, 1])):
                    raise ValueError('Invalid intrinsic_K')
            except (ValueError, KeyError, TypeError, OSError):
                self.reply(400, {'error': 'Expected RGB PNG base64 and a finite positive-focal 3x3 intrinsic_K'})
                return
            try:
                depth = np.asarray(predict(image, float(intrinsic[0, 0])), np.float32)
                if depth.shape != (image.height, image.width):
                    raise ValueError('Model did not preserve RGB dimensions')
                depth[~np.isfinite(depth) | (depth <= 0)] = 0
                self.reply(200, {'depth_m': depth.tolist()})
            except (RuntimeError, ValueError):
                self.reply(503, {'error': 'Metric depth inference failed'})

        def log_message(self, *_):
            pass  # Do not echo input images, headers, remote error bodies, or URLs.

    return Handler


def predict_depth(model, transform, image, focal):
    """Depth Pro requires its known pixel focal length as a tensor, on the input device."""
    import torch
    value = transform(image)
    focal_tensor = torch.tensor(focal, dtype=torch.float32, device=value.device)
    return model.infer(value, f_px=focal_tensor)['depth'].detach().float().cpu().numpy().copy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=6010)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=('float16', 'float32'), default='float16')
    args = parser.parse_args()
    import depth_pro
    import torch
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    if not args.device.startswith('cuda'):
        raise ValueError('Run depth inference on the GPU server with a CUDA device')
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(args.checkpoint.resolve()))
    model, transform = depth_pro.create_model_and_transforms(
        config=config, device=torch.device(args.device), precision=getattr(torch, args.precision))
    model.eval()

    @torch.inference_mode()
    def predict(image, focal):
        return predict_depth(model, transform, image, focal)

    print(f'Depth Pro ready on {args.host}:{args.port}', flush=True)
    HTTPServer((args.host, args.port), handler(predict)).serve_forever()
