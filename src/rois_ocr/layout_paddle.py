from PIL import Image, ImageDraw
import numpy as np
from paddleocr import LayoutDetection
import cv2

from .data import Box, Layout, KIND

# There is no clear list of labels
# https://www.paddleocr.ai/main/en/version3.x/module_usage/layout_analysis.html#2-supported-model-list
known_labels = [
    "text",
    "vertical_text",
    "aside_text",
    "image",
    "table",
    "chart",
    "doc_title", # <h1>
    "paragraph_title", # headers <h2>, <h3>, <h4>
    "figure_title", # figure caption
    "header",
    "header_image",
    "footer",
    "vision_footnote",
    "number",
    "footer_image",
    "inline_formula",
    "footnote",
    "formula_number",
]

new_labels = []

def show_new_labels():
    if new_labels:
        print('Following labels are unknown:')
        for l in new_labels:
            print(f'  "{l}",')

def check_label(s : str):
    if s not in known_labels:
        new_labels.append(s)
        known_labels.append(s)

class LayoutDetector:
    model : LayoutDetection

    def __init__(self):
        # V2 supports reading order prediction!
        self.model = LayoutDetection(model_name='PP-DocLayoutV2')

    def predict(self, img : np.ndarray, page : int) -> Layout:
        output = self.model.predict(img, batch_size=1)
        boxes = []
        for i, box in enumerate(output[0]['boxes']):
            xs = box['coordinate']
            bbox = (int(xs[0]), int(xs[1]), int(xs[2]), int(xs[3]))
            check_label(box['label'])
            boxes.append(Box(
                label= box['label'],
                score= box['score'],
                bbox= bbox,
                page = page,
                id= i,
            ))
        return Layout(boxes= boxes)

def test(file):
    i = cv2.imread(file)
    layout_detector = LayoutDetector()
    layout = layout_detector.predict(i, page=0)
    print(layout)

    image = Image.open(file)
    draw = ImageDraw.Draw(image)
    layout.draw(draw)
    image.save('_layout.png')

#     image = Image.open(file)
#     draw = ImageDraw.Draw(image)
#     table.draw(draw, 'red')
#     image.save('_cells.png')
# cv2.img
#     image = Image.open(file)
#     draw = ImageDraw.Draw(image)
#     for res in output:
#         for box in res['boxes']:
#             coords = box['coordinate']
#             draw.rectangle([int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])], outline='red', width=3)
#     image.save('out.png')
# 
if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('image')
    ns = parser.parse_args()
    test(ns.image)
