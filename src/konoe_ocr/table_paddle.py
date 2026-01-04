from PIL import Image, ImageDraw
import numpy as np
import cv2
from paddleocr import TableClassification, TableStructureRecognition, TableCellsDetection

from .data import Cell, Table, compile_cells, bbox_intersect, bbox_area, Box

class TableRecognizer:
    model_table_classification : TableClassification
    model_table_structure_recognition_wired : TableStructureRecognition
    model_table_structure_recognition_wireless : TableStructureRecognition
    model_table_cells_detection_wired = TableCellsDetection
    model_table_cells_detection_wireless = TableCellsDetection

    def __init__(self):
        self.model_table_classification = TableClassification(model_name="PP-LCNet_x1_0_table_cls")
        # Not very useful
        # self.model_table_structure_recognition_wired = TableStructureRecognition(model_name="SLANeXt_wired")
        # self.model_table_structure_recognition_wireless = TableStructureRecognition(model_name="SLANeXt_wireless")
        self.model_table_cells_detection_wired = TableCellsDetection(model_name="RT-DETR-L_wired_table_cell_det")
        self.model_table_cells_detection_wireless = TableCellsDetection(model_name="RT-DETR-L_wireless_table_cell_det")
        
    # Returns possibilty of wired
    def classify_table(self, img : np.ndarray) -> float:
        output = self.model_table_classification.predict(img, batch_size=1)
        return output[0]['scores'][0]

    # structure is often broken...
    def recognize_table_structure(self, img : np.ndarray, wired : bool) -> list[str]:
        model = self.model_table_structure_recognition_wired if wired else self.model_table_structure_recognition_wireless
        output = model.predict(input=img, batch_size=1)
        # Its bboxes are incorrect. 
        # (Documented: "Notably, table cell predictions for the SLANeXt series models are invalid")
        return output[0]['structure']

    # XXX sometimes one cell is detected more than once!
    def detect_table_cells(self, img : np.ndarray, wired : bool) -> list[Cell]:
        model = self.model_table_cells_detection_wired if wired else self.model_table_cells_detection_wireless
        output = model.predict(img, threshold=0.3, batch_size=1) # type: ignore
        cells = []
        for box in output[0]['boxes']:
            coord = box['coordinate']
            cells.append(
                Cell( 
                    bbox= (int(coord[0]), int(coord[1]), int(coord[2]), int(coord[3])), 
                    score= box['score'] 
                )
            )
        return cells

    def recognize_table(self, box : Box, img : np.ndarray) -> Table:
        # Crop the image
        wrap = 5
        x1 = max(0, box.bbox[0] - wrap)
        y1 = max(0, box.bbox[1] - wrap)
        x2 = min(box.bbox[2] + wrap, img.shape[1])
        y2 = min(box.bbox[3] + wrap, img.shape[0])
        subimg = img[ y1:y2, x1:x2 ]

        prob_wired = self.classify_table(subimg)
        wired = True if prob_wired >= 0.5 else False
        # structure is often broken...
        # structure = recognize_table_structure(subimg, wired= wired)
        cells = self.detect_table_cells(subimg, wired= wired)
        
        # Fix cell's coords
        for cell in cells:
            cell.shift_bbox(x1, y1)

        return compile_cells(box, cells)

def test(file):
    box = Box(bbox=(0,0,0,0), label='table', score=0, page=0, id=0)
    
    i = cv2.imread(file)
    table_recognizer = TableRecognizer()
    table = table_recognizer.recognize_table(box, i)
    
    print(table.render_html())

    image = Image.open(file)
    draw = ImageDraw.Draw(image)
    table.draw(draw, 'red')
    image.save('_cells.png')

if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('image')
    ns = parser.parse_args()
    test(ns.image)
