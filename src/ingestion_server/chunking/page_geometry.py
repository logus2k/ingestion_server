"""What the page itself says about where its text stands, used to put right what docling read out of place.

Docling's models say what a region IS (a paragraph, a table, a cell); the PDF's own text lines say where each run of
words STANDS. Two readings contradict the page often enough to repair (measured 2026-12-02, docling 2.155.0, on the
285 PDFs of four of Cortex's domains):

  - a table row whose cells are numbered in another order than they stand in: 129 rows of 28 tables out of 1,411 (the
    cell at the left of the page given the last column: "1.000 € | 100.000 € | Montante mínimo" for a row that reads
    "Montante mínimo | 1.000 € | 100.000 €"; the table model's boxes and texts are right, its column numbers are not);
  - a paragraph whose pieces are joined in the order the PDF DRAWS them, not the order they stand in: a name in bold
    or a link is often drawn after the line it is in ("Entregar a e solicitar rubricas do Cliente ... FIN do Depósito a
    Prazo" for "Entregar a FIN do Depósito a Prazo e solicitar rubricas do Cliente ...").

Both repairs only move text that docling read: a row or a paragraph is rewritten only when the page's lines hold the
same characters as docling's text, so nothing is added and nothing is lost. A third one adds: the words the table
model dropped from a table are put back in it (words_back_in_their_tables). They need the pages' text lines, which the
converter keeps when it is built with generate_parsed_pages (no measurable cost: 153 pages, 15.8 s and 3.9 GB with and
without)."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

Line = tuple[float, float, float, float, str]          # left, top, right, bottom (y down from the page's top), text


def _bare(text: str) -> str:
    return ''.join(ch for ch in (text or '') if not ch.isspace())


def page_lines(pages, cells: str = 'textline_cells') -> dict[int, list[Line]]:
    """Each page's text lines with their boxes, y measured down from the top; {} for a page docling kept nothing of.
    Only lines written left to right along the page (a line up the margin has no place in a row or a paragraph).
    A "line" is a run of words in one font: a name in bold inside a sentence is a line of its own, and may hold
    another line in a gap of its own ("FIN's , Ficha ... do Depositante [e] Condições")."""
    out: dict[int, list[Line]] = {}
    for page in pages or []:
        parsed = getattr(page, 'parsed_page', None)
        size = getattr(page, 'size', None)
        if parsed is None or size is None:
            continue
        lines: list[Line] = []
        for cell in getattr(parsed, cells, None) or []:
            text = (getattr(cell, 'text', '') or '').strip()
            rect = getattr(cell, 'rect', None)
            if not text or rect is None:
                continue
            try:
                box = rect.to_bounding_box().to_top_left_origin(size.height)
                level = abs(rect.r_y1 - rect.r_y0) <= abs(rect.r_x1 - rect.r_x0) and rect.r_x1 > rect.r_x0
            except Exception:  # noqa: BLE001 - a cell without a usable box is not a line of the page
                continue
            if level:
                lines.append((float(box.l), float(box.t), float(box.r), float(box.b), text))
        out[int(page.page_no)] = lines          # (a conversion's pages are numbered as the document's: from 1)
    return out


def page_type(pages) -> dict[int, list[tuple[float, float, float, float, str, float]]]:
    """Each page's text lines with the type they are set in: (left, top, right, bottom, font, height), y down from the
    page's top as page_lines - the font's name as the PDF gives it ("/AAAAAA+Roboto-Bold") and the line's own height,
    which is the size of its type (a heading's BOX is the layout model's and too coarse to tell 11 pt from 12 pt)."""
    out: dict[int, list[tuple[float, float, float, float, str, float]]] = {}
    for page in pages or []:
        parsed = getattr(page, 'parsed_page', None)
        size = getattr(page, 'size', None)
        if parsed is None or size is None:
            continue
        lines = []
        for cell in getattr(parsed, 'textline_cells', None) or []:
            rect = getattr(cell, 'rect', None)
            if not (getattr(cell, 'text', '') or '').strip() or rect is None:
                continue
            try:
                box = rect.to_bounding_box().to_top_left_origin(size.height)
            except Exception:  # noqa: BLE001 - a cell without a usable box is not a line of the page
                continue
            lines.append((float(box.l), float(box.t), float(box.r), float(box.b),
                          str(getattr(cell, 'font_name', '') or ''), abs(float(box.b) - float(box.t))))
        out[int(page.page_no)] = lines
    return out


def page_words(pages) -> dict[int, list[Line]]:
    """Each page's words with their boxes (as page_lines); a page the parser gives no words for is left out."""
    return {page: words for page, words in page_lines(pages, 'word_cells').items() if words}


def _centre(box) -> float:
    return (box[0] + box[2]) / 2


def _box(bbox, height: float) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    b = bbox.to_top_left_origin(height)
    return float(b.l), float(b.t), float(b.r), float(b.b)


def _rows(lines: list[Line]) -> list[list[Line]]:
    """Lines in the rows they stand in, from the top, each row from the left. Two lines are of one row when the
    middle of the later one lies within the earlier one's height."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: ((l[1] + l[3]) / 2, l[0])):
        mid = (line[1] + line[3]) / 2
        if rows and rows[-1][0][1] <= mid <= rows[-1][0][3]:
            rows[-1].append(line)
        else:
            rows.append([line])
    return [sorted(row, key=lambda l: l[0]) for row in rows]


def _in_rows(lines: list[Line]) -> list[Line]:
    return [line for row in _rows(lines) for line in row]


SAME_SIZE = 1.25           # the words of one paragraph are of one size: taller than this times the smallest is not its text


def _one_text(rows: list[list[Line]]) -> bool:
    """The words are one running text: of one size, and none standing over another in its row. A button or a stamp
    drawn over a paragraph is inside its box too ("... pessoa coletiva [Submeter] 513412417": a form's button, read
    into the middle of its footer), and its place among the words says nothing about where it is read."""
    heights = [l[3] - l[1] for row in rows for l in row if l[3] > l[1]]
    if not heights or max(heights) > SAME_SIZE * min(heights):
        return False
    return all(b[0] >= a[2] - 0.2 * min(a[2] - a[0], b[2] - b[0]) for row in rows for a, b in zip(row, row[1:]))


def cells_in_their_columns(doc, lines: dict[int, list[Line]]) -> int:
    """Rows whose cells are numbered in another order than they stand in get their cells' columns from where the
    cells stand: a row with every column, from left to right; a row with an empty cell, each cell in the column whose
    cells of the other rows it stands under (left as it is when that does not order it). Then the row's text is taken
    from the page's own lines when they stand in as many separate groups as the row has cells and hold the same
    characters - the table model, having the columns wrong, had also cut cells in the wrong place ("Homebanking / App"
    and "/ Loja Homebanking / App / Loja" for two cells that both say "Homebanking / App / Loja").
    Only rows of one-row, one-column cells; a row that agrees with the page is never touched. Returns the rows changed."""
    changed = 0
    for table in getattr(doc, 'tables', None) or []:
        prov = next(iter(table.prov or []), None)
        page = getattr(prov, 'page_no', None)
        size = getattr(doc.pages.get(page), 'size', None) if page is not None else None
        if size is None:
            continue
        n = table.data.num_cols
        rows: dict[int, list] = {}
        boxes: dict[int, tuple] = {}
        for cell in table.data.table_cells:
            if not (cell.text or '').strip():
                continue
            rows.setdefault(cell.start_row_offset_idx, []).append(cell)
            box = _box(cell.bbox, size.height)
            if box is not None:
                boxes[id(cell)] = box

        def single(cell) -> bool:
            return id(cell) in boxes and cell.end_row_offset_idx - cell.start_row_offset_idx == 1 \
                and cell.end_col_offset_idx - cell.start_col_offset_idx == 1

        def stands(cell) -> float:
            return _centre(boxes[id(cell)])

        wrong = []
        for r, cells in rows.items():
            if not all(single(c) for c in cells):
                continue
            xs = [stands(c) for c in sorted(cells, key=lambda c: c.start_col_offset_idx)]
            if any(b <= a for a, b in zip(xs, xs[1:])):
                wrong.append(r)
        if not wrong:
            continue
        reach: list[tuple[float, float] | None] = [None] * n      # each column's reach across the page
        place: dict[int, list[tuple[object, int]] | None] = {}
        for r, cells in rows.items():
            if len(cells) != n or not all(single(c) for c in cells):
                continue
            by_place = sorted(cells, key=stands)
            if r in wrong:
                place[r] = list(zip(by_place, range(n)))
            for k, c in enumerate(by_place):
                b = boxes[id(c)]
                reach[k] = (min(reach[k][0], b[0]), max(reach[k][1], b[2])) if reach[k] else (b[0], b[2])
        for r in wrong:
            if r in place:
                continue
            got: list[tuple[object, int]] = []
            for c in sorted(rows[r], key=stands):
                b = boxes[id(c)]
                over = [(min(b[2], e[1]) - max(b[0], e[0])) if e else -1.0 for e in reach]
                k = max(range(n), key=lambda k: over[k])
                if over[k] <= 0 or (got and k <= got[-1][1]):
                    got = []
                    break
                got.append((c, k))
            place[r] = got or None
        for r in wrong:
            if not place[r]:
                continue
            texts = [c.text for c, _ in place[r]]
            mine = [boxes[id(c)] for c, _ in place[r]]
            top, bottom = min(b[1] for b in mine), max(b[3] for b in mine)
            left, right = min(b[0] for b in mine), max(b[2] for b in mine)
            groups: list[tuple[float, list[Line]]] = []
            for line in sorted((l for l in lines.get(page, []) if top - 1 <= (l[1] + l[3]) / 2 <= bottom + 1
                                and left - 1 <= _centre(l) <= right + 1), key=lambda l: l[0]):
                if groups and line[0] <= groups[-1][0]:
                    groups[-1] = (max(groups[-1][0], line[2]), groups[-1][1] + [line])
                else:
                    groups.append((line[2], [line]))
            if len(groups) == len(texts):
                read = [' '.join(l[4] for l in _in_rows(g)) for _, g in groups]
                if sorted(_bare(''.join(read))) == sorted(_bare(''.join(texts))):
                    texts = read
            for (cell, k), text in zip(place[r], texts):
                cell.start_col_offset_idx, cell.end_col_offset_idx, cell.text = k, k + 1, text
            changed += 1
    if changed:
        logger.info('table rows put in the columns their cells stand in: %d', changed)
    return changed


def text_in_reading_order(doc, lines: dict[int, list[Line]]) -> int:
    """Paragraphs, list items and headings whose pieces docling joined in another order than they stand in are
    written again in the order of the page: the words inside the item's box (page_words; a page without them: its
    lines), rows from the top, each from the left.
    Only when they hold exactly the item's characters (so a list's bullet, a hyphen docling removed at a line's
    end or a neighbour's line inside the box leave the item as it is) and an item of one box. Returns the items changed."""
    changed = 0
    for item in getattr(doc, 'texts', None) or []:
        prov = list(getattr(item, 'prov', None) or [])
        text = getattr(item, 'text', '') or ''
        if len(prov) != 1 or not text.strip():
            continue
        page = prov[0].page_no
        size = getattr(doc.pages.get(page), 'size', None)
        box = _box(prov[0].bbox, size.height) if size is not None else None
        if box is None:
            continue
        inside = [l for l in lines.get(page, []) if box[0] - 1 <= _centre(l) <= box[2] + 1
                  and box[1] - 1 <= (l[1] + l[3]) / 2 <= box[3] + 1]
        if len(inside) < 2:
            continue
        rows = _rows(inside)
        read = ' '.join(l[4] for row in rows for l in row)
        if _bare(read) == _bare(text) or sorted(_bare(read)) != sorted(_bare(text)) or not _one_text(rows):
            continue
        item.text = read
        if hasattr(item, 'orig'):
            item.orig = read
        changed += 1
    if changed:
        logger.info('texts written again in the order they stand on the page: %d', changed)
    return changed


LOST_RUN = 6               # a run of the page's words this long (letters) that no cell holds is text the table lost


def words_back_in_their_tables(doc, words: dict[int, list[Line]]) -> int:
    """Words that stand inside a table on the page and that none of its cells holds are put back, each run in the
    cell it stands nearest to (after that cell's text when it stands below or to its right, before it otherwise).
    The table model drops the words it can place in no row or column ("N of M pdf cells matched neither a row nor a
    column band ... and were dropped from the table": docling-ibm-models 4), and with them the passage's text: 487 of
    the 86,063 words inside the 1,411 tables of four domains (2026-12-02), half of a web-service manual's parameter
    descriptions and the whole document-control table of several policies among them.
    A word counts as lost when the cells hold fewer of it than the page does; a run of lost words on one line is put
    back when it is LOST_RUN letters or more and the table's text does not hold it as it is (a word the cells write
    another way - joined at a hyphen - is not text to add). Returns the runs put back."""
    from docling_core.types.doc import TableCell
    back = 0
    for table in getattr(doc, 'tables', None) or []:
        prov = next(iter(table.prov or []), None)
        page = getattr(prov, 'page_no', None)
        size = getattr(doc.pages.get(page), 'size', None) if page is not None else None
        box = _box(getattr(prov, 'bbox', None), size.height) if size is not None else None
        if box is None or len(table.prov or []) != 1:
            continue
        cells = table.data.table_cells
        bag: dict[str, int] = {}
        for cell in cells:
            for w in (cell.text or '').split():
                bag[w] = bag.get(w, 0) + 1
        whole = _bare(' '.join(c.text or '' for c in cells))
        inside = [w for w in words.get(page, []) if box[0] - 1 <= _centre(w) <= box[2] + 1 and box[1] - 1 <= (w[1] + w[3]) / 2 <= box[3] + 1]
        runs: list[list[Line]] = []
        for row in _rows(inside):
            run: list[Line] = []
            for w in row:
                if bag.get(w[4], 0) > 0:
                    bag[w[4]] -= 1
                    if run:
                        runs.append(run)
                    run = []
                else:
                    run.append(w)
            if run:
                runs.append(run)
        placed = [(c, _box(c.bbox, size.height)) for c in cells if c.bbox is not None and (c.text or '').strip()]
        for run in runs:
            text = ' '.join(w[4] for w in run)
            if len(_bare(text)) < LOST_RUN or _bare(text) in whole:
                continue
            l, t, r, b = min(w[0] for w in run), min(w[1] for w in run), max(w[2] for w in run), max(w[3] for w in run)
            if placed:
                def away(item) -> float:
                    c = item[1]
                    dx = max(c[0] - r, l - c[2], 0.0)
                    dy = max(c[1] - b, t - c[3], 0.0)
                    return dx + 3 * dy                      # the same line first: a cell beside it before one above
                cell, c = min(placed, key=away)
                after = (t + b) / 2 > c[3] or ((t + b) / 2 >= c[1] and l >= c[0])
                cell.text = f'{cell.text} {text}' if after else f'{text} {cell.text}'
            elif cells:
                cells[0].text = f'{cells[0].text} {text}'.strip()
            else:
                cells.append(TableCell(text=text, start_row_offset_idx=0, end_row_offset_idx=1,
                                       start_col_offset_idx=0, end_col_offset_idx=1, row_span=1, col_span=1))
                table.data.num_rows, table.data.num_cols = max(table.data.num_rows, 1), max(table.data.num_cols, 1)
            whole += _bare(text)
            back += 1
    if back:
        logger.info('runs of words put back in the tables that lost them: %d', back)
    return back
