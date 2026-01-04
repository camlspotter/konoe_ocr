import fitz
from PIL import Image, ImageDraw
import numpy as np
import cv2
import math
from sklearn.cluster import KMeans
import os
from pydantic import TypeAdapter

from konoe_ocr.ocr_onnxocr import OCR
from konoe_ocr.layout_paddle import LayoutDetector, show_new_labels
from konoe_ocr.table_paddle import TableRecognizer
from konoe_ocr.data import bbox_intersect, bbox_area, Box, Layout, Header, guess_kind, Figure

def group_headers(layout : Layout):
    headers = []
    for i, box in enumerate(layout.boxes):
        if box.label == "doc_title":
            layout.boxes[i] = Header(**box.model_dump(), header_level = 1)
        elif guess_kind(box.label) == 'title':
            box = Header(**box.model_dump(), header_level= None)
            layout.boxes[i] = box
            if box.fontsize:
                if layout.base_fontsize:
                    size = math.log(box.fontsize, layout.base_fontsize)
                else:
                    # No "text" at all but some "titles" exist
                    size = 1
                headers.append((i, size))
    
    if len(headers) == 0:
        return

    # Adds dummy headers if len(headers) < 3
    if len(headers) < 3:
        headers.extend([(-1,1)] * (3 - len(headers)))

    ids = [t[0] for t in headers]
    sizes = [t[1] for t in headers]
    # h2, h3, h4
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(np.array(sizes).reshape(-1, 1))
    centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(centers)[::-1]
    label_map = {old: new for new, old in enumerate(sorted_idx)}
    for id, l in zip(ids, kmeans.labels_):
        if id < 0: # dummy header
            continue
        box = layout.boxes[id]
        assert isinstance(box, Header)
        # from h2 to h4
        box.header_level = label_map[l] + 2

class Scanner:
    ocr : OCR 
    layout_detector : LayoutDetector
    table_recognizer : TableRecognizer
    debug_dir : str|None

    def __init__(self, use_gpu : bool, debug_dir= None):
        self.ocr = OCR(use_gpu)
        self.layout_detector = LayoutDetector()
        self.table_recognizer = TableRecognizer()
        self.debug_dir = debug_dir
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

    def scan_image(self, img : np.ndarray, file : str, page : int) -> Layout:
        print('Detecting layout')
        layout = self.layout_detector.predict(img=img, page=page)

        if self.debug_dir:
            pimg = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pimg = pimg.convert('L').convert('RGB')
            draw = ImageDraw.Draw(pimg)
            layout.draw(draw)
            pimg.save(self.debug_dir + f"/{os.path.basename(file)}_{page:04d}_layout.png")

        print('Running OCR')
        spans = self.ocr.ocr(img)

        if self.debug_dir:
            pimg = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pimg = pimg.convert('L').convert('RGB')
            draw = ImageDraw.Draw(pimg)
            for span in spans:
                span.draw(draw, color='red')
            pimg.save(self.debug_dir + f"/{os.path.basename(file)}_{page:04d}_ocr.png")

        # assign spans
        print('Assigning spans')
        noboxes : list[tuple[int,Box]] = []
        box_span_id_dict : dict[int,int] = {} # the least span id in the box
        for span_id, span in enumerate(spans):
            b = None
            box_id = None
            current_inter = None
            for i, box in enumerate(layout.boxes):
                if inter := bbox_intersect(span.bbox, box.bbox):
                    # The box with a bigger intersection wins
                    if b is None or (current_inter is not None and bbox_area(inter) > bbox_area(current_inter)):
                        b = box
                        box_id = i
                        current_inter = inter
            # For a span without a Box, add a dummy Box
            if b is None:
                print(f'span {span.text} is not in any box...')
                b = Box(
                    bbox = span.bbox, 
                    label= 'no_box', 
                    score= 0.0,
                    spans= [span],
                    page= page,
                    id= len(layout.boxes),
                )
                noboxes.append((span_id,b))
            else:
                if b.spans is None:
                    b.spans = []
                b.spans.append(span)
                assert box_id is not None
                if x := box_span_id_dict.get(box_id):
                    box_span_id_dict[box_id] = min(x, span_id)
                else:
                    box_span_id_dict[box_id] = span_id
        # Insert noboxes using the span order by ocr
        boxes : list[Box] = []
        for box_id, box in enumerate(layout.boxes):
            noboxes2 = []
            for nobox_pos, (span_id, nobox) in enumerate(noboxes):
                if span_id < box_id:
                    boxes.append(nobox)
                else:
                    noboxes2 = noboxes[nobox_pos:]
                    break
            noboxes = noboxes2
            boxes.append(box)
        boxes.extend([nobox for _, nobox in noboxes])
        layout.boxes = boxes

        if self.debug_dir:
            pimg = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pimg = pimg.convert('L').convert('RGB')
            draw = ImageDraw.Draw(pimg)
            layout.draw(draw)
            pimg.save(self.debug_dir + f"/{os.path.basename(file)}_{page:04d}_layout_and_ocr.png")

        # Now we can calculate the fontsizes
        print('Computing fontsizes')
        for box in layout.boxes:
            box.set_fontsize()
        layout.set_base_fontsize()

        group_headers(layout)

        print('Recognize tables')
        for i, box in enumerate(layout.boxes):
            if guess_kind(box.label) == 'table':
                # XXX border
                print(f'Analyzing table {i}: {box.bbox}')
                table = self.table_recognizer.recognize_table(box, img)
                layout.boxes[i] = table

        print('Handling images')
        for i, box in enumerate(layout.boxes):
            if guess_kind(box.label) == 'image':
                layout.boxes[i] = Figure(**box.model_dump())

        if self.debug_dir:
            pimg = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pimg = pimg.convert('L').convert('RGB')
            draw = ImageDraw.Draw(pimg)
            layout.draw(draw)
            pimg.save(self.debug_dir + f"/{os.path.basename(file)}_{page:04d}_table.png")

        print("Page scanned")
        return layout

    def scan_pdf(self, file : str, dpi=150, from_:int|None=None, to:int|None=None):
        doc = fitz.open(file)
        layouts = []
        from_ = from_ if from_ else 1
        to_ = to if to else len(doc)
        for page_ in range(from_-1, to_-1+1):
            page = page_ + 1
            print(f'{file} page {page} -------------------')
            pix = doc[page_].get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            img = img[:,:,::-1].copy() # from RGB to BGR. required?
            layouts.append(self.scan_image(img, file= file, page= page))
        return layouts

def output_markdown(pages : list[Layout], outfile : str):
    with open(outfile, 'w') as oc:
        for page in pages:
            oc.write(page.markdown())
            oc.write('\n')

def output_json(pages : list[Layout], outfile : str):
    with open(outfile, 'w') as oc:
        oc.write(TypeAdapter(list[Layout]).dump_json(pages).decode())

def output(pages : list[Layout], outfile : str|None):
    if outfile:
        _, ext = os.path.splitext(outfile)
        match ext:
            case ".md":
                output_markdown(pages, outfile)
            case ".json":
                output_json(pages, outfile)
            case _:
                print(f'Warning: unknown output file type: {outfile}  Assuming Markdown')
                output_markdown(pages, outfile)
    else:
        for page in pages:
            print(page.markdown())
            print()

def scan_image(ns):
    file = ns.file
    outfile = ns.o
    i = cv2.imread(file)
    scanner = Scanner(use_gpu= False, debug_dir= ns.debug_dir)
    page : Layout = scanner.scan_image(i, file=file, page=0)
    output([page], outfile)
    
def scan_pdf(ns):
    file = ns.file
    outfile = ns.o
    from_ = ns.f
    to = ns.t
    scanner = Scanner(use_gpu= False, debug_dir= ns.debug_dir)
    pages = scanner.scan_pdf(file, from_=from_, to=to)
    output(pages, outfile)

def scan(ns):
    if ns.file is None:
        print('No file specified.')
    else:
        if ns.file.endswith('.pdf'):
            scan_pdf(ns)
        else:
            scan_image(ns)
    show_new_labels()

def main():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('file')
    parser.add_argument('-o', type=str)
    parser.add_argument('-f', type=int)
    parser.add_argument('-t', type=int)
    parser.add_argument('--debug-dir', type=str)
    ns = parser.parse_args()
    scan(ns)

if __name__ == "__main__":
    main()
