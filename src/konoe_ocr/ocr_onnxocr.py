from pydantic import BaseModel
from onnxocr.onnx_paddleocr import ONNXPaddleOcr, sav2Img
import cv2
import numpy as np
from PIL import Image, ImageDraw
import re

from .data import Span

def create_span(block : list) -> Span:
    quad = block[0]
    return Span(
        bbox= (
            min([ p[0] for p in quad ]),
            min([ p[1] for p in quad ]),
            max([ p[0] for p in quad ]),
            max([ p[1] for p in quad ]),
        ),
        text= block[1][0],
        score= block[1][1]
    )
    
class OCR:
    model : ONNXPaddleOcr

    def __init__(self, use_gpu : bool):
        self.model = ONNXPaddleOcr(use_gpu = use_gpu)

    def fix_vertical_chars(self, s : str):
        s = re.sub(r'°', '。', s)
        s = re.sub(r'`', '、', s)
        return s
    
    def ocr(self, img : np.ndarray) -> list[Span]:
        spans = []
        for data in self.model.ocr(img, cls=False):
            for block in data:
                span = create_span(block)
                spans.append(span)
        for span in spans:
            if not span.is_horizontal():
                span.text = self.fix_vertical_chars(span.text)
        return spans

if __name__ == "__main__":
    import os
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('image', nargs ='*')
    ns = parser.parse_args()

    ocr = OCR(use_gpu=False)
    
    for fn in ns.image:
        img = cv2.imread(fn)
        print(ocr.ocr(img))
