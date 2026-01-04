import numpy as np
from typing import Literal
from pydantic import BaseModel
from PIL import ImageDraw, ImageFont
from scipy.cluster.hierarchy import fclusterdata

BBox = tuple[int,int,int,int]

class BBoxed(BaseModel):
    bbox : BBox

    def bbox_str(self) -> str:
        bbox = self.bbox
        return f"{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}"
    
    def draw(self, draw : ImageDraw.ImageDraw, color : str, width=3) -> None:
        bbox = self.bbox
        draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=color, width=width)

    def shift_bbox(self, x, y):
        self.bbox = (self.bbox[0] + x, self.bbox[1] + y, self.bbox[2] + x, self.bbox[3] + y)

def bbox_intersect(a : BBox, b : BBox) -> BBox|None:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x1 < x2 and y1 < y2:
        return (x1,y1,x2,y2)
    else:
        return None

def bbox_area(a : BBox) -> int:
    return (a[2] - a[0]) * (a[3] - a[1])

class Span(BBoxed):
    text : str
    score : float

    def guess_font_size(self) -> float:
        l = len(self.text)
        if self.is_horizontal():
            w = (self.bbox[2] - self.bbox[0]) / l
            h = self.bbox[3] - self.bbox[1]
        else:
            w = self.bbox[2] - self.bbox[0]
            h = (self.bbox[3] - self.bbox[1]) / l
        return max(w,h)

    def is_horizontal(self) -> bool:
        h = self.bbox[2] - self.bbox[0]
        v = self.bbox[3] - self.bbox[1]
        return h >= v

    def draw(self, draw, color, width=1):
        super().draw(draw, color, width=width)

KIND = Literal [
    "text",
    "table",
    "image",
    "title",
    "no_box",
    "unknown",
]

def guess_kind(s : str) -> KIND:
    if s.endswith('text'):
        return 'text'
    elif s.endswith('title'):
        return 'title'
    elif s.endswith('image'):
        return 'image'

    match s:
        case 'table':
            return 'table'
        case 'no_box':
            return 'no_box'
        case _:
            return 'unknown'

class Box(BBoxed):
    page : int
    id : int
    label : str
    score : float
    spans : list[Span]|None = None
    fontsize : int|None = None

    def draw(self, draw : ImageDraw.ImageDraw, color : str, width= 3, label=None) -> None:
        super().draw(draw, color)

        if self.spans:
            for span in self.spans:
                span.draw(draw, color)
        
        def draw_label(text):
            size = 20
            font = ImageFont.load_default(size=size)
            xwrap = 2
            bbox = draw.textbbox((self.bbox[0] + xwrap, self.bbox[1]-size), text, font=font)
            box = (self.bbox[0], self.bbox[1]-size, bbox[2] + xwrap, bbox[3])
            draw.rectangle(box, fill=color)
            draw.text((self.bbox[0], self.bbox[1]-size), text, fill='white', font=font)

        label = self.label if label is None else label
        draw_label(label)

    def markdown(self) -> str|None:
        # Boxes can be empty
        if self.spans is None or len(self.spans) == 0:
            return None
        
        def spans(c):
            assert self.spans is not None
            return c.join([span.text for span in self.spans])

        kind = guess_kind(self.label)
        match kind:
            case "text":
                return spans(' ')
            case "unknown":            
                return f'<{self.label}>{spans(' ')}</{self.label}>'
            case "no_box":            
                return f'<{self.label}>{spans(' ')}</{self.label}>'
            case _:
                assert False, f'Error {kind} must be handled by another class'

    def set_fontsize(self) -> int|None:
        # Boxes can be completely empty
        if self.spans is None:
            return

        hist : dict[int,int] = {}
        for span in self.spans:
            fsz = int(span.guess_font_size())
            n = hist.get(fsz,0)
            hist[fsz] = n + len(span.text)
        popular_fsz = 0
        popular_n = 0
        for (fsz, n) in hist.items():
            if popular_n < n:
                popular_fsz = fsz
                popular_n = n
        if popular_fsz > 0:
            self.fontsize= popular_fsz
        else:
            self.fontsize= None

class Layout(BaseModel):
    boxes : list[Box]
    base_fontsize : int|None = None

    def draw(self, draw : ImageDraw.ImageDraw) -> None:
        for i in range(0, len(self.boxes) - 1):
            bbox1 = self.boxes[i].bbox
            x1 = (bbox1[0] + bbox1[2]) / 2
            y1 = (bbox1[1] + bbox1[3]) / 2
            bbox2 = self.boxes[i+1].bbox
            x2 = (bbox2[0] + bbox2[2]) / 2
            y2 = (bbox2[1] + bbox2[3]) / 2
            draw.line([x1, y1, x2, y2], fill='red', width=5)
        for box in self.boxes:
            color = 'brown'
            match guess_kind(box.label):
                case 'text':
                    color = 'brown'
                case 'table':
                    color = 'blue'
                case 'image':
                    color = 'green'
                case 'title':
                    color = 'purple'
                case 'no_box':
                    color = 'orange'
                case _:
                    color = 'magenta'
            box.draw(draw, color)

    def set_base_fontsize(self) -> int|None:
        hist : dict[int,int] = {}
        for box in self.boxes:
            if guess_kind(box.label) == 'text' and box.spans:
                for span in box.spans:
                    fsz = int(span.guess_font_size())
                    n = hist.get(fsz,0)
                    hist[fsz] = n + len(span.text)
        popular_fsz = 0
        popular_n = 0
        for (fsz, n) in hist.items():
            if popular_n < n:
                popular_fsz = fsz
                popular_n = n
        if popular_fsz > 0:
            self.base_fontsize= popular_fsz
        else:
            # Oops, no 'text' at all?
            self.base_fontsize= None

    def markdown(self) -> str:
        mds = []
        for box in self.boxes:
            md = box.markdown()
            if md is None:
                pass
            else:
                mds.append(md)
        return '\n\n'.join(mds)

class Cell(BBoxed):
    score : float
    spans : list[Span]|None = None

    def makrdown(self) -> str:
        assert False, "Cell must be placed to get its markdown"

    def draw(self, draw : ImageDraw.ImageDraw, color : str, width=1) -> None:
        bbox = self.bbox
        wrap = 5
        xwrap = min((bbox[2] - bbox[0]) / 4, wrap)
        ywrap = min((bbox[3] - bbox[1]) / 4, wrap)
        draw.rectangle(
            [bbox[0] + xwrap, bbox[1] + ywrap, bbox[2] - xwrap, bbox[3] - ywrap],
            outline=color, 
            width=width
        )

# Cell in a table, with its location and size
class PlacedCell(Cell):
    col : int
    row : int
    colspan : int
    rowspan : int

    def render_html(self) -> str:
        attr = ''
        if self.colspan > 1:
            attr += f' colspan="{self.colspan}"'
        if self.rowspan > 1:
            attr += f' rowspan="{self.rowspan}"'
        spans = ''
        if self.spans:
            spans = ' '.join([span.text for span in self.spans])
        return f"<td{attr}>" + spans + "</td>"

    def makrdown(self) -> str:
        return self.render_html()

    def draw(self, draw : ImageDraw.ImageDraw, color : str, width= 1) -> None:
        if self.score == 0.0:
            # void cell
            super().draw(draw, 'red', width= 3)
        else:
            super().draw(draw, color, width= width)

class Header(Box):
    header_level : int|None

    def markdown(self):
        if self.spans is None or len(self.spans) == 0:
            return None
        assert self.header_level is not None, f'Header without level: {self}'
        return '#' * self.header_level + ' ' + ' '.join([span.text for span in self.spans])

class Figure(Box):
    def render_html(self):
        buf = []
        row = -1
        buf.append(f'''<figure page="{self.page}" id="{self.id}" bbox="{self.bbox_str()}">''')
        buf.append(f'''  <extracted_text>''')
        if self.spans:
            for span in self.spans:
                buf.append(f'''    {span.text}''')
        buf.append(f'''  </extracted_text>''')
        buf.append(f'''</figure>)''')
        return '\n'.join(buf)

    def markdown(self):
        return self.render_html()
                       
class Table(Box):
    ncols : int
    nrows : int
    cells : list[PlacedCell]
    out_spans : list[Span]
    broken : str|None

    def draw(self, draw : ImageDraw.ImageDraw, color : str, width=3, label=None) -> None:
        if self.cells:
            for cell in self.cells:
                cell.draw(draw, 'green')

        if self.out_spans:
            for span in self.out_spans:
                span.draw(draw, color='red', width=5)

        label = None
        if self.broken:
            draw.line([self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3]], fill= color, width=5)
            draw.line([self.bbox[0], self.bbox[3], self.bbox[2], self.bbox[1]], fill= color, width=5)
            label = 'table broken: ' + self.broken
        else:
            label = f'table ncols:{self.ncols} nrows:{self.nrows}'
        super().draw(draw, color=color, label=label)

    def render_html(self):
        buf = []
        row = -1
        buf.append(f'''<table page="{self.page}" id="{self.id}" bbox="{self.bbox_str()}">''')
        if not self.broken:
            for cell in self.cells:
                if cell.row != row:
                    if row >= 0:
                        buf.append("  </tr>")
                    buf.append("  <tr>")
                    row = cell.row
                buf.append("    " + cell.render_html())
            buf.append("  </tr>")
        else:
            # cell/span placement failed
            buf.append(f'''  <extracted_text>''')
            if self.spans:
                for span in self.spans:
                    buf.append(f'''    {span.text}''')
            buf.append(f'''  </extracted_text>''')
        # out of cell spans are rendered as tfoot
        if self.out_spans:
            buf.append("  <tfoot>")
            for span in self.out_spans:
                buf.append("    " + span.text)
            buf.append("  </tfoot>")
        buf.append(f"</table>")
        return '\n'.join(buf)
    
    def markdown(self):
        return self.render_html()

def group_hierarchical(
    points: list[float],
    max_distance: float,
) -> list[list[int]]:
    assert len(points) > 0
    if len(points) == 1:
        return [[0]]

    coords = np.array(points).reshape(-1, 1)
    labels = fclusterdata(
        coords,
        t=max_distance,
        criterion='distance',
        method='complete'
    )
    groups : dict[int, list[int]] = {}
    for j, label in enumerate(labels):
        js = groups.get(label, [])
        js.append(j)
        groups[label] = js
    return list(groups.values())

def compile_cells(box : Box, cells : list[Cell]) -> Table:
    print(f'Got {len(cells)} cells')

    max_distance = 25

    groups = group_hierarchical([cell.bbox[0] for cell in cells], max_distance)
    xcluster = [ [ cells[j] for j in js ] for js in groups ]
    for cs in xcluster:
        cs.sort(key= lambda c:c.bbox[1])
    xcluster.sort(key= lambda cs:cs[0].bbox[0])

    groups = group_hierarchical([cell.bbox[1] for cell in cells], max_distance)
    ycluster = [ [ cells[j] for j in js ] for js in groups ]
    for cs in ycluster:
        cs.sort(key= lambda c:c.bbox[0])
    ycluster.sort(key= lambda cs:cs[0].bbox[1])

    def find_xcluster(x, default):
        for (i, cs) in enumerate(xcluster):
            if any([abs(x - c.bbox[0]) <= max_distance for c in cs]):
                return i
        if xcluster[-1][0].bbox[0] <  x:
            return len(xcluster)
        # XXX Sometimes bbox[2] and bbox[3] do not align well with the clusters!
        return default
    
    def find_ycluster(y, default):
        for (i, cs) in enumerate(ycluster):
            if any([abs(y - c.bbox[1]) < max_distance for c in cs]):
                return i
        if ycluster[-1][0].bbox[1] < y:
            return len(ycluster)
        # XXX Sometimes bbox[2] and bbox[3] do not align well with the clusters!
        return default
    
    placedcells = []
    for cells in ycluster:
        for cell in cells:
            col = find_xcluster(cell.bbox[0], None)
            if col is None:
                assert False, f'XXX {cell.bbox[0]}, {xcluster}'
            col2 = find_xcluster(cell.bbox[2], col + 1)
            row = find_ycluster(cell.bbox[1], None)
            if row is None:
                assert False
            row2 = find_ycluster(cell.bbox[3], row + 1)
            colspan = col2 - col
            rowspan = row2 - row
            placedcells.append(
                PlacedCell(**cell.model_dump(), col= col, row= row, colspan= colspan, rowspan= rowspan)
            )

    ncols = len(xcluster)
    nrows = len(ycluster)

    # Dedup
    # One cell can be detected more than once!
    uniquecells = []
    mat = np.full((nrows, ncols), -1) # -1 : empty
    # higher score to lower. Colliding cells are skipped.
    placedcells.sort(key=lambda c:-c.score)
    for i, cell in enumerate(placedcells):
        # can we safely put the cell?
        def check_cell(cell : PlacedCell) -> set[int]:
            intersects : set[int] = set()
            for r in range(cell.row, cell.row + cell.rowspan):
                for c in range(cell.col, cell.col + cell.colspan):
                    if mat[r,c] != -1:
                        intersects.add(mat[r,c])
            return intersects
        def mark_cell(cell : PlacedCell, i):
            for r in range(cell.row, cell.row + cell.rowspan):
                for c in range(cell.col, cell.col + cell.colspan):
                    mat[r,c] = i
        if check_cell(cell):
            print('Warning: cell intersects. Score: ', cell.score)
        else:
            mark_cell(cell, i)
            uniquecells.append(cell)

    print(f'Got {len(uniquecells)} unique cells')

    xmax = max([cell.bbox[2] for cell in placedcells])
    ymax = max([cell.bbox[3] for cell in placedcells])

    nvoids = 0
    # Add cells for the voids
    for r in range(0, nrows):
        for c in range(0, ncols):
            if mat[r,c] == -1:
                print(f'Adding void cell at {(c,r)}')
                nvoids += 1
                x1 = xcluster[c][0].bbox[0]
                y1 = ycluster[r][0].bbox[1]
                # Make sure x1 <= x2, and y1 <= y2
                x2 = xmax if c == ncols - 1 else xcluster[c+1][0].bbox[0]
                y2 = ymax if r == nrows - 1 else ycluster[r+1][0].bbox[1]

                if x1 >= x2:
                    print('WARNING x', x1, x2, xmax, [cs[0].bbox[0] for cs in xcluster])
                if y1 >= y2:
                    print('WARNING y', y1, y2, ymax, [cs[0].bbox[1] for cs in ycluster])

                uniquecells.append(
                    PlacedCell(
                        bbox = (x1,y1,x2,y2),
                        score= 0.0,
                        col= c,
                        row= r,
                        colspan= 1,
                        rowspan= 1
                    )
                )

    uniquecells.sort(key=lambda c:c.row * ncols + c.col)

    print(f'Got {len(uniquecells)} unique cells (including voids)')

    table = Table(
        **box.model_dump(),
        ncols= len(xcluster),
        nrows= len(ycluster),
        cells= uniquecells,
        out_spans= [],
        broken = 'unknown reason',
    )

    # if 20% of cells are voids, we consider the placement failed
    if nvoids / (nrows * ncols) > 0.8:
        print('Table cell placement failed: too many voids')
        table.broken = 'too many voids'
        return table

    # tweak cell's bboxes
    print('Tweaking cell bboxes')
    xbounds = []
    for cs in xcluster:
        xbounds.append(sum([c.bbox[0] for c in cs]) / len(cs))
    xbounds.append(xmax)
    ybounds = []
    for cs in ycluster:
        ybounds.append(sum([c.bbox[1] for c in cs]) / len(cs))
    ybounds.append(ymax)
    for c in table.cells:
        c.bbox = (xbounds[c.col], ybounds[c.row], xbounds[c.col + c.colspan], ybounds[c.row + c.rowspan])

    # for tables, assign its spans to cells
    print('Placing spans on table cells')
    if box.spans:
        for span in box.spans:
            c = None
            c_inter_area = 0
            for cell in table.cells:
                if inter := bbox_intersect(span.bbox, cell.bbox):
                    # Sometimes spans are slightly bigger than its region.
                    inter_area = bbox_area(inter)
                    # If multiple cells contain the span, the one with the bigger intersection wins
                    if c is None or c_inter_area < inter_area:
                        c = cell
                        c_inter_area = inter_area
            if c is None:
                print(f'span {span.text} is out of table cells...')
                table.out_spans.append(span)
            else:
                if c.spans is None:
                    c.spans = []
                c.spans.append(span)

    # Consider success!
    table.broken = None

    return table
