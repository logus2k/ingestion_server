"""PDF -> chunks via Docling, with full provenance (page_no + bbox).

Ported from noted's graph/app/scanners/pdf_scanner.py, which was tuned
against this very CV over many iterations — the heading-hierarchy rebuild,
the per-bullet split for the certifications list, the per-item (not
per-page union) regions, and the super-parent chunks all exist because of
concrete failures on this document. Rewriting that from scratch would have
regressed retrieval, so it is carried over deliberately.

Adapted to stand alone: noted's config/profile/model imports are inlined
below, and the picture/table captioning pass is stubbed out (it was gated
OFF for this corpus, so it never contributed a chunk). Nothing here talks
to noted at runtime.

Docling's converter and chunker are expensive to build (the bge-m3
tokenizer dominates), so both are constructed lazily and reused for the
process lifetime.
"""

from __future__ import annotations

import logging
import os
import threading
import re

from dataclasses import dataclass, replace
from typing import Any, Callable

logger = logging.getLogger(__name__)

# ── Inlined from noted's app/config.py ────────────────────────────────
# Docling's PdfPipelineOptions.do_ocr defaults True, which eagerly loads
# RapidOCR weights we don't ship. The CV is a text PDF we render
# ourselves, so OCR stays off; scan_pdf still self-heals to an
# OCR-enabled converter if an extraction comes back near-empty.
DOCLING_OCR = os.environ.get('DOCLING_OCR', 'false').lower() in ('1', 'true', 'yes')
DOCLING_TABLE_MODE = os.environ.get('DOCLING_TABLE_MODE', 'accurate')
DOCLING_MAX_PAGES = int(os.environ.get('DOCLING_MAX_PAGES', '2000'))
# The captioning pass is not ported (see the stubs at the bottom).
ENABLE_DOC_DESCRIPTIONS = False

# Model roots. Defaults match the bind mounts the ingest container gets:
# CV's own docling copy (cv/data/models/docling) and bge-m3 for the
# chunker's tokenizer. Both guarded by isdir() at the use site, which
# falls back to downloading from HuggingFace.
DOCLING_ARTIFACTS_ROOT = os.environ.get('DOCLING_ARTIFACTS_ROOT', '/models/docling/models')
BGE_M3_LOCAL = os.environ.get('BGE_M3_LOCAL', '/models/bge-m3')


# ── Inlined from noted's app/chunking_profiles.py ─────────────────────
# Only the profile this pipeline uses is carried over. noted's reingest
# asked for `code-docs` (target 300) — but noted's own catalog labels
# `list-dense` as "List-dense (CVs, bullet docs)", which is plainly the
# right profile for a bullet-packed CV. Docling-style chunkers honour
# only max_tokens, and noted fed them `target_tokens`, so this collapses
# to a single knob: HybridChunker(max_tokens=...).
CHUNK_TARGET_TOKENS = int(os.environ.get('CHUNK_TARGET_TOKENS', '200'))


def resolve_chunking_profile(profile_id: str | None = None) -> dict:
    # read now, not at import: the adapter sets CHUNK_TARGET_TOKENS per run from the pipeline's
    # chunking.target_tokens, and the import-time constant ignored every value but the startup one
    # (measured 2026-09-30: a run asking for 400 got 200)
    return {'id': 'list-dense', 'target_tokens': int(os.environ.get('CHUNK_TARGET_TOKENS', CHUNK_TARGET_TOKENS))}


# ── Inlined from noted's app/scanners/md_scanner.py ───────────────────
# Not frozen: the bullet-split and super-parent passes re-sequence
# chunk_index in place after they add chunks.
@dataclass
class MdChunk:
    doc_path: str            # path relative to the corpus root
    chunk_index: int         # 0-based within the doc
    section_path: str        # e.g. "CERTIFICATIONS > AI, Machine Learning, Data"
    text: str
    token_count: int
    page_no: int | None = None       # 1-indexed
    bbox: list[float] | None = None  # [x0,y0,x1,y1], PDF space (bottom-left origin)
    section_level: int | None = None
    # A chunk can span pages (HybridChunker merges adjacent doc_items across
    # page breaks), so `regions` carries one bbox per item per page and
    # page_no/bbox mirror regions[0].
    regions: list[dict] | None = None
    kind: str = 'text'
    caption_for: str | None = None

# Drop chunks whose underlying doc_items are mostly TOC / index entries.
# Docling's layout model already classifies these as DocItemLabel.DOCUMENT_INDEX,
# so we just filter on the label — no string heuristics, no language coupling.
# Default ratio = 1.0 means "only drop chunks that are 100 % DOCUMENT_INDEX
# items" (strict, near-zero false positives). Lower to 0.5 for majority vote
# if mixed-content TOC merges become a problem in practice. Set to 0.0
# (or any negative value) to disable the filter entirely.
TOC_FILTER_RATIO: float = float(os.environ.get('TOC_FILTER_RATIO', '1.0'))


_converter = None
# Chunker is now keyed by max_tokens so different chunking profiles each
# get their own HybridChunker instance, cached for the lifetime of the
# process. The chunker constructor itself is cheap; the expensive bit is
# tokenizer init (bge-m3), which happens once per max_tokens value. With
# 4 profiles in the catalog, the cache holds at most 4 entries.
_chunkers: dict[tuple, object] = {}


# docling-parse's word_space_width_factor_for_merge for the conversion running now (scan_pdf's word_space_factor,
# models.Chunking.word_space_factor); None: docling's own default. Docling builds the parser's settings in a module
# function without such a parameter, and in its own worker thread ("Stage-preprocess": a context variable set here is
# not seen there, measured 2026-10-09): _ensure_loaded wraps the function once to read this module's value, and
# _CONVERT_LOCK runs one conversion at a time, so a conversion never sees another's value.
# With docling 2.155.0 / docling-parse 7.28.0 (2026-12-02) the value still reaches the parser's settings (docling builds
# them in the calling thread now) but the parser no longer reads it: its word cells were the same at 0.01, 0.33, 3.0 and
# 50 (84 on a page where docling-parse 6.2.0 gave 84 at 0.33 and 25 at 3.0). It splits words by itself as well as 0.2
# did before: word pieces that match their line's words 1.0000 on the Acto CTT deck (6.2.0: 0.8808 at 0.33, 0.9982 at
# 0.2), 1.0000 on a form (0.8898, 0.9880). The setting is kept for the callers that send it and for a parser that reads
# it again; it changes nothing today.
_WORD_SPACE_FACTOR: list[float | None] = [None]
_CONVERT_LOCK = threading.Lock()


def _wrap_decode_config() -> None:
    from docling.backend import docling_parse_backend as dpb
    # a private function of docling's: a version without it must not stop every conversion (the factor is then
    # docling's own, said once in the log)
    original = getattr(dpb, '_make_docling_parse_decode_config', None)
    if original is None:
        logger.warning('docling has no _make_docling_parse_decode_config: word_space_factor is not applied')
        return
    if getattr(original, '_ingestion_wrapped', False):
        return

    def make(*args, **kwargs):
        config = original(*args, **kwargs)
        factor = _WORD_SPACE_FACTOR[0]
        if factor is not None and hasattr(config, 'word_space_width_factor_for_merge'):
            config.word_space_width_factor_for_merge = factor
        return config
    make._ingestion_wrapped = True
    dpb._make_docling_parse_decode_config = make


def _table_options():
    """Docling's table reading with DOCLING_TABLE_MODE ("accurate", docling's own default, or "fast"). The setting was
    read and logged and never passed on (Cortex's register #773). Measured 2026-12-02 on 21 tables: fast read 6 worse."""
    from docling.datamodel.pipeline_options import TableFormerMode, TableStructureOptions
    mode = TableFormerMode.FAST if DOCLING_TABLE_MODE.strip().lower() == 'fast' else TableFormerMode.ACCURATE
    return TableStructureOptions(mode=mode)


def _ensure_loaded() -> None:
    """Lazy-init Docling converter. Idempotent. Chunkers are built on
    demand by _get_chunker(max_tokens)."""
    global _converter
    if _converter is not None:
        return
    _wrap_decode_config()

    # Imported lazily so module import is free even when no PDFs are
    # ingested in a given process (e.g. during a markdown-only rebuild).
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # PdfPipelineOptions.do_ocr defaults to True, which causes Docling to
    # eagerly load RapidOCR (~40 MB of weights into the container's
    # site-packages, NOT our cache mount). Honor DOCLING_OCR explicitly.
    #
    # artifacts_path: point Docling at the bind-mounted on-disk model
    # cache. Without this, Docling falls back to ~/.cache/huggingface/hub
    # which is NOT bind-mounted, so every container rebuild re-downloads
    # ~3 GB of layout/tableformer/figure-classifier weights from HF. The
    # on-disk layout under /data/models/docling/models/ matches Docling's
    # `artifacts_path` format (`<repo_id_with_dashes>/`), populated once
    # on the host. Guarded with isdir() so missing-mount falls back to
    # the default behavior instead of breaking.
    artifacts_root = DOCLING_ARTIFACTS_ROOT
    pdf_opts = PdfPipelineOptions(
        do_ocr=DOCLING_OCR,
        # each page's own text lines kept with the result: page_geometry puts table cells and paragraphs' pieces
        # where they stand on the page
        generate_parsed_pages=True,
        table_structure_options=_table_options(),
        artifacts_path=artifacts_root if os.path.isdir(artifacts_root) else None,
        # Generate the actual cropped image bytes for every PictureItem so
        # the captioner can send them to the vision LLM. Off by default in
        # Docling because most consumers don't need the bytes; we do when
        # ENABLE_DOC_DESCRIPTIONS is on.
        generate_picture_images=ENABLE_DOC_DESCRIPTIONS,
        # Image scale: the default (1.0) yields ~72 DPI. The vision encoder
        # benefits from a slightly higher resolution for charts / diagrams
        # without ballooning the payload.
        images_scale=2.0 if ENABLE_DOC_DESCRIPTIONS else 1.0,
    )

    _converter = DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.PPTX,
            InputFormat.HTML,
        ],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
        },
    )
    logger.info(
        'Docling loaded: table_mode=%s ocr=%s max_pages=%s',
        DOCLING_TABLE_MODE, DOCLING_OCR, DOCLING_MAX_PAGES,
    )


_ocr_converter = None


def unload() -> None:
    """Drop docling's converters (their layout, table and OCR models on the GPU); the next conversion builds them again.
    Called by gpu_memory.release(unload=True) under the conversion lock, so never during a conversion."""
    global _converter, _ocr_converter
    _converter = None
    _ocr_converter = None
# A scanned/image PDF extracts to near-empty text when do_ocr is off. Below
# this many characters we treat the extraction as failed and retry with OCR.
_OCR_FALLBACK_MIN_CHARS = int(os.environ.get('DOCLING_OCR_FALLBACK_MIN_CHARS', '500'))
# ... and below this many characters per page on average (headers and footers excluded)
_OCR_FALLBACK_MIN_PER_PAGE = int(os.environ.get('DOCLING_OCR_FALLBACK_MIN_PER_PAGE', '40'))
# ... and below this share of letters among the visible characters (a font without a Unicode map: glyph numbers)
_OCR_FALLBACK_MIN_LETTERS = float(os.environ.get('DOCLING_OCR_FALLBACK_MIN_LETTERS', '0.55'))
# ... and above this SHARE of misdecoded characters (control characters, U+FFFD) in the extraction. Measured 2026-10-15:
# a full-page OCR finds a little less of a page's words than its text layer (forms 96% -> 92%, 58% -> 42%), so it pays
# only when the layer is badly damaged (2.4% misdecoded: 957 characters, every word with one unsearchable), not for a
# form's few bad letters (0.12-0.15%)
_OCR_FALLBACK_MISDECODED = float(os.environ.get('DOCLING_OCR_FALLBACK_MISDECODED', '0.005'))
# ... a document that is only SHORT (its text layer otherwise sound) keeps that layer unless the OCR finds at least this
# many times its characters: a one-page PDF of 219 characters, letters 91%, was replaced by its OCR, which wrote
# "clientes" for "Clientes" (Cortex, an attached regulation, 2026-10-28) - a scan with a stray line still gains far more
_OCR_SHORT_GAIN = float(os.environ.get('DOCLING_OCR_SHORT_GAIN', '1.5'))
# the OCR retry's page rendering scale (1.0 = 72 dpi)
_OCR_IMAGES_SCALE = float(os.environ.get('DOCLING_OCR_IMAGES_SCALE', '2.0'))


def _get_ocr_converter():
    """Lazy OCR-enabled converter, built only when a near-empty extraction
    triggers the scanned-PDF fallback (so normal text PDFs never load OCR).
    Same options as the main converter but do_ocr=True. RapidOCR weights load
    on first use."""
    global _ocr_converter
    if _ocr_converter is not None:
        return _ocr_converter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    # NB: artifacts_path is pinned ONLY when the mounted folder holds the RapidOCR weights (its RapidOcr/ folder, 4
    # files, 31 MB: "docling-tools models download rapidocr --rapidocr-backend-lang torch:ch -o <folder>"). Pinned
    # without them, OCR fails with a missing-model error. Unset, Docling resolves RapidOCR and the layout and table
    # models from their default locations: measured 2026-12-02, the first OCR retry after each start of the container
    # then DOWNLOADED them (RapidOCR's three files from modelscope.cn into site-packages, docling-layout-heron and
    # docling-models from Hugging Face into ~/.cache: 506 MB, about a minute), and failed on a machine without network.
    # With the folder there, the retry reads everything from the mount and needs no network.
    # A RapidOcr/ folder is not proof of the files: docling 2.102.1's download wrote others (PP-OCRv4, in subfolders)
    # than 2.155.0 reads (PP-OCRv6, four files side by side), and each docling names its own. So the pinned pipeline
    # is built here, at once (docling reads the models then, not at the first page): when docling says files are
    # missing, the retry is built unpinned, as it always was, and the log names them.
    from docling.datamodel.pipeline_options import RapidOcrOptions

    def build(root: str | None):
        pdf_opts = PdfPipelineOptions(
            do_ocr=True,
            artifacts_path=root,
            generate_parsed_pages=True,           # (as the main converter: page_geometry)
            table_structure_options=_table_options(),
            # the whole page, not only its bitmaps: the retry also serves PDFs whose text layer is unreadable (fonts with
            # no Unicode map extract as glyph numbers), and by default docling keeps that layer where it exists
            ocr_options=RapidOcrOptions(force_full_page_ocr=True, backend='torch'),   # torch: the engine installed (and on the GPU)
            generate_picture_images=ENABLE_DOC_DESCRIPTIONS,
            # the retry reads the page itself, small print included: at 1.0 (72 dpi) a form's footer address was not read
            # at all (2026-10-15); 2.0 reads it
            images_scale=_OCR_IMAGES_SCALE,
        )
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX,
                             InputFormat.PPTX, InputFormat.HTML],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)},
        )

    ocr_root = DOCLING_ARTIFACTS_ROOT if os.path.isdir(os.path.join(DOCLING_ARTIFACTS_ROOT, 'RapidOcr')) else None
    converter = build(ocr_root)
    if ocr_root:
        try:
            converter.initialize_pipeline(InputFormat.PDF)
        except FileNotFoundError as e:
            logger.warning('OCR retry: %s does not hold the models this docling reads (%s); they are taken from '
                           "docling's default locations instead (downloaded when missing)", ocr_root,
                           ' '.join(str(e).split())[:600])
            ocr_root = None
            converter = build(None)
    _ocr_converter = converter
    logger.info('Docling OCR-fallback converter loaded (do_ocr=True, models from %s)',
                ocr_root or "docling's default locations")
    return _ocr_converter


def _get_chunker(max_tokens: int, tables: str | None = None):
    """Return a HybridChunker for the given max_tokens, cached for the
    lifetime of the process. Tokenizer init (bge-m3) is the expensive
    part; for the small set of distinct profile max_tokens values in
    practice (4 today) we accept paying it once per value.
    `tables`: "markdown" writes each table as Markdown rows (models.Chunking.tables); None: docling's triples."""
    key = (max_tokens, tables or None)
    chunker = _chunkers.get(key)
    if chunker is not None:
        return chunker
    from docling.chunking import HybridChunker
    # Tokenizer: prefer the on-disk bge-m3 (under the bind-mounted models
    # tree); fall back to the HF id only if the local copy is missing.
    # Without this, HybridChunker calls HuggingFace on every container
    # restart for the tokenizer config files even though the full model
    # is on disk.
    bge_m3_local = BGE_M3_LOCAL
    # omit_header_on_overflow: a table too long for one passage is cut as text, as it was. Since docling-core 2.109 the
    # chunker otherwise takes any table text for Markdown and "splits it by columns": the triples, one line with no
    # column bars, came out of that wrapped in "| - |" and "| ... |" lines (measured 2026-12-02 on the first 12 pages of
    # Finastra's ISO 8583 guide: 22 of its 91 passages, none with this option; the Payments API guide: 6 of 19).
    options = {'serializer_provider': _named_row_triplets(), 'omit_header_on_overflow': True}
    if tables == 'markdown':
        from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
        from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

        class _MarkdownTables(ChunkingSerializerProvider):
            def get_serializer(self, doc):
                return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())
        options = {'serializer_provider': _MarkdownTables(), 'repeat_table_header': True}
    chunker = HybridChunker(
        tokenizer=bge_m3_local if os.path.isdir(bge_m3_local) else 'BAAI/bge-m3',
        max_tokens=max_tokens,
        merge_peers=True,
        **options,
    )
    _chunkers[key] = chunker
    logger.info('HybridChunker built: tokenizer=bge-m3 max_tokens=%d tables=%s', max_tokens, tables or 'triplets')
    return chunker


def _rows_named(item):
    """The table with its first column's name put before each row's label. Docling's triples name a row by its first
    cell alone and never write that column's name ("1100, Meaning = Authorization Request"): a question about "the MTI"
    lost the table. Measured 2026-10-29 with the reranker on Finastra's MTI rows: "MTI 1100, Meaning = ..." scored 4.14
    against 0.83 without the name (POS authorization MTIs) and 4.52 against 2.96 (MTIs 1200/1210/1400), above a header
    line before the rows (2.73, 3.95). Tables without a header that names columns, or of one column, are returned as
    they are."""
    grid = item.data.grid
    heads = 0
    for row in grid:
        if not any(c.column_header for c in row):
            break
        heads += 1
    if not heads or item.data.num_cols < 2 or heads >= item.data.num_rows:
        return item
    if not _header_like(list({id(c): c for c in grid[heads - 1]}.values())):
        return item                     # a data row Docling took for the header ("P15 | Settlement Date | 6 | ...")
    name = grid[heads - 1][0].text.strip()
    named = item.model_copy(deep=True)
    for cell in named.data.table_cells:
        if cell.start_col_offset_idx == 0 and cell.start_row_offset_idx >= heads and not cell.column_header \
                and (cell.text or '').strip():
            cell.text = f'{name} {cell.text.strip()}'
    return named


def _named_row_triplets():
    """The chunker's serializers with docling's table triples, each row named by its first column (_rows_named)."""
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer, ChunkingSerializerProvider, TripletTableSerializer)

    class _NamedRows(TripletTableSerializer):
        def serialize(self, *, item, doc_serializer, doc, **kwargs):
            return super().serialize(item=_rows_named(item), doc_serializer=doc_serializer, doc=doc, **kwargs)

    class _Provider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return ChunkingDocSerializer(doc=doc, table_serializer=_NamedRows())
    return _Provider()


def scan_pdf(
    abs_path: str,
    repo_root: str | None = None,
    progress_writer: Callable[[dict], None] | None = None,
    *,
    chunking_profile_id: str | None = None,
    slides: bool = False,
    word_space_factor: float | None = None,
    tables: str | None = None,
    slide_layout: str | None = None,
    furniture: dict[str, list[str]] | None = None,
) -> list[MdChunk]:
    """Convert one PDF (or DOCX / PPTX / HTML) into MdChunk instances.

    Returned chunks carry the same fields as md_scanner output plus the
    optional provenance trio (page_no, bbox, section_level). Caller
    appends the same Entity + chunked_into edges as for markdown chunks.

    `repo_root` is the Domain's sources/ directory so doc_path comes out
    Domain-relative (e.g. `foo.pdf`). Required in production paths;
    callers compute it via `corpus.sources_dir(domain_id)`. When omitted
    (tests), doc_path falls back to the file's basename.

    `progress_writer` is an optional callable that merges its dict argument
    into the caller's progress dict. Used during the picture/table
    captioning pass to surface live `sub_phase` data + persistent
    `pictures_total` / `tables_total` etc. counters in the KB Monitor.
    Wrapped in try/except so a misbehaving consumer never breaks scanning.

    `slides`: the document is a presentation's PDF, one page per slide
    (models.Chunking.slides). Section paths then come from each chunk's own
    slide (_page_headings / _slide_chain), never from the heading rebuild,
    and the text Docling nests inside pictures gets chunks of its own
    (_picture_text_chunks). Off by default: the tuned path is unchanged.

    `word_space_factor`: docling-parse's word_space_width_factor_for_merge for
    this document (models.Chunking.word_space_factor); None keeps docling's.

    Raises ValueError if the document exceeds DOCLING_MAX_PAGES (a safety
    cap against runaway uploads).
    """
    _ensure_loaded()
    if repo_root:
        rel_path = os.path.relpath(abs_path, repo_root)
    else:
        rel_path = os.path.basename(abs_path)

    # Resolve chunking profile → max_tokens for the HybridChunker. None
    # falls back to the catalog's default profile (whose target_tokens
    # historically matched EXTRACT_CHUNK_TARGET_TOKENS=600). We feed
    # Docling the profile's `target_tokens` (Docling's `max_tokens` is
    # really an upper bound it tries to stay near, so target ≈ Docling
    # max).
    profile = resolve_chunking_profile(chunking_profile_id)
    docling_max_tokens = profile['target_tokens']
    _chunker = _get_chunker(docling_max_tokens, tables)

    # the parser's word splitting for this document (word_space_factor), the OCR fallback's too
    _CONVERT_LOCK.acquire()
    _WORD_SPACE_FACTOR[0] = word_space_factor
    ocr_used = False                       # set when the OCR retry produced the document
    try:
        result = _converter.convert(abs_path)
        doc = result.document  # DoclingDocument
        read_pages = result.pages          # the pages of the conversion `doc` comes from (the OCR retry's, below)
        _repair_pair_decoding(doc, rel_path)

        # Self-healing OCR fallback: scanned/image PDFs extract to near-empty text
        # when do_ocr is off. Retry THIS doc with OCR (targeted — text PDFs never
        # pay the OCR cost). Skipped when OCR is already global.
        if not DOCLING_OCR:
            try:
                _txt = (doc.export_to_markdown() or '').strip()
            except Exception:
                _txt = ''
            # what counts is the text OF the pages: a line on most pages is a header or footer ("Informação
            # Interna" on each of 37 image pages of e-mails made 680 characters and passed the 500 test; Cortex,
            # 2026-10-15), and a long document needs more than 500 characters to be other than near-empty
            _pages = max(1, len(getattr(doc, 'pages', []) or []))
            _lines = [ln.strip() for ln in _txt.splitlines() if ln.strip()]
            _seen: dict[str, int] = {}
            for ln in _lines:
                _seen[ln] = _seen.get(ln, 0) + 1
            _kept = [ln for ln in _lines if not (_pages >= 3 and _seen[ln] >= max(3, _pages // 2))]
            _body = sum(len(ln) for ln in _kept)
            # ... and text that is not text: a PDF whose fonts carry no Unicode mapping extracts as glyph numbers
            # ("/6 /i255 /10 ..."; five deliberations of the governance platform, 2026-10-15) - letters under
            # _OCR_FALLBACK_MIN_LETTERS of the visible characters
            _vis = [ch for ln in _kept for ch in ln if not ch.isspace()]
            _letters = (sum(1 for ch in _vis if ch.isalpha()) / len(_vis)) if _vis else 1.0
            # ... and misdecoded characters: control characters (U+0080-U+009F) or U+FFFD never occur in real text; a
            # font whose glyphs the parser maps wrongly yields them ("Praça DuÂue de Saldan\x98a": a form's address;
            # 29 forms and leaflets of two domains, 2026-10-15)
            _misdecoded = sum(1 for ch in _txt if 0x80 <= ord(ch) <= 0x9F or ch == '\ufffd')
            _damaged = (_body / _pages < _OCR_FALLBACK_MIN_PER_PAGE or _letters < _OCR_FALLBACK_MIN_LETTERS
                        or _misdecoded > _OCR_FALLBACK_MISDECODED * max(1, len(_txt)))
            if _damaged or _body < _OCR_FALLBACK_MIN_CHARS:
                logger.info('scan_pdf: near-empty or unreadable extraction (%d chars, %d without lines repeated on most '
                            'pages, %d pages, letters %.0f%%, misdecoded %d) for %s -> retrying with OCR', len(_txt), _body,
                            _pages, 100 * _letters, _misdecoded, rel_path)
                ocr_result = _get_ocr_converter().convert(abs_path)
                ocr_doc = ocr_result.document
                if _damaged:
                    doc, ocr_used, read_pages = ocr_doc, True, ocr_result.pages
                else:                       # only short: the OCR must find text the layer lacks
                    try:
                        _ocr_chars = len(''.join((ocr_doc.export_to_markdown() or '').split()))
                    except Exception:
                        _ocr_chars = 0
                    _layer_chars = len(''.join(_txt.split()))
                    if _ocr_chars >= _OCR_SHORT_GAIN * _layer_chars:
                        doc, ocr_used, read_pages = ocr_doc, True, ocr_result.pages
                    else:
                        logger.info('scan_pdf: kept the text layer of %s: short but sound, and the OCR found no more '
                                    'text (%d characters vs %d)', rel_path, _ocr_chars, _layer_chars)
    finally:
        _WORD_SPACE_FACTOR[0] = None
        from .. import gpu_memory
        gpu_memory.used()                  # the GPU's idle clock starts again (gpu_memory: idle memory given back)
        _CONVERT_LOCK.release()

    page_count = len(getattr(doc, 'pages', []) or [])
    if DOCLING_MAX_PAGES and page_count > DOCLING_MAX_PAGES:
        raise ValueError(
            f'page count {page_count} exceeds DOCLING_MAX_PAGES={DOCLING_MAX_PAGES} for {rel_path}'
        )

    # Lazy-import the label enum so module import stays Docling-free.
    from docling_core.types.doc import DocItemLabel

    # ── Picture + table captioning pass (Path A) ──────────────────────
    # When ENABLE_DOC_DESCRIPTIONS is on, walk every PictureItem and
    # TableItem in the converted doc, generate an LLM caption for each,
    # and stash the result in a manifest keyed by the item's `self_ref`.
    # The chunk loop below consults this manifest to inject captions
    # into the appropriate chunks (or emit standalone caption chunks
    # for orphan pictures whose chunks would otherwise be empty).
    caption_manifest: dict[str, dict[str, Any]] = _build_caption_manifest(
        doc, rel_path, progress_writer,
    )

    # Track which manifest entries got consumed by the chunk loop, so we
    # know which orphan items still need standalone chunks at the end.
    consumed_self_refs: set[str] = set()

    # Docling's PDF parser frequently flattens the heading hierarchy:
    # every visual header lands at `level=1`, and HybridChunker's
    # `raw.meta.headings` returns only the chunk's immediate parent.
    # That loses real ancestry — a bullet under "## Certifications →
    # ### AI, Machine Learning, Data" ends up with section_path
    # "AI, Machine Learning, Data" alone, with no trace of the
    # "Certifications" parent. Diana then can't match a "certifications"
    # query against those chunks because the word never appears in any
    # of them. _build_heading_hierarchy walks the doc once to recover
    # parent/child links from positional cues (a heading immediately
    # followed by another heading is a container of the next one), and
    # the section_path computation below uses that map.
    # what the page's own lines say about where text stands: paragraphs' pieces and table cells docling read out of
    # place (page_geometry). Before anything reads the document's text.
    from . import page_geometry
    _lines = page_geometry.page_lines(read_pages)
    _words = page_geometry.page_words(read_pages)
    page_geometry.text_in_reading_order(doc, {**_lines, **_words})
    page_geometry.cells_in_their_columns(doc, _lines)
    page_geometry.words_back_in_their_tables(doc, _words)
    _drop_sideways_headings(doc)
    if not slides:
        _columns_under_their_heads(doc)
        _drop_running_headers(doc)
        _titles_read_as_page_headers(doc)
    _name_table_columns(doc)
    heading_ancestors = _build_heading_hierarchy(doc, None if slides else _heading_type(doc, page_geometry.page_type(read_pages)))
    # A presentation: each page is a slide and its headings are its own; the
    # rebuild above would make one slide's heading the parent of the slides
    # after it ("a heading followed by a heading is a container" crosses pages)
    page_headings = _page_headings(doc) if slides else None
    covered_refs: set[str] = set()          # doc items some chunk already holds

    chunks: list[MdChunk] = []
    n_toc_dropped = 0
    for i, raw in enumerate(_chunker.chunk(doc)):
        text = raw.text or ''
        if not text.strip():
            continue

        # TOC / document-index filter. Drops chunks whose constituent
        # doc_items are mostly DOCUMENT_INDEX (Docling's TOC label). At
        # the default TOC_FILTER_RATIO=1.0, only fully-TOC chunks are
        # skipped; raise/lower via env var. Indexes pollute retrieval
        # (no semantic content) and graph extraction (one entity per
        # heading) without adding signal.
        items = raw.meta.doc_items or []
        if items and TOC_FILTER_RATIO > 0:
            n_toc = sum(1 for it in items if getattr(it, 'label', None) == DocItemLabel.DOCUMENT_INDEX)
            if n_toc / len(items) >= TOC_FILTER_RATIO:
                n_toc_dropped += 1
                continue

        first_item = raw.meta.doc_items[0] if raw.meta.doc_items else None
        prov = first_item.prov[0] if first_item and first_item.prov else None
        for it in (raw.meta.doc_items or []):
            ref = getattr(it, 'self_ref', None)
            if ref:
                covered_refs.add(ref)
        raw_headings = list(raw.meta.headings or [])
        # Enrich the heading chain with reconstructed ancestors so the
        # section_path carries the full parent → child path Docling lost.
        direct_heading = raw_headings[-1] if raw_headings else None
        if page_headings is not None:
            full_chain = _slide_chain(page_headings, getattr(prov, 'page_no', None), direct_heading)
        elif direct_heading and direct_heading in heading_ancestors:
            full_chain = heading_ancestors.at(direct_heading, getattr(first_item, 'self_ref', None)) + raw_headings
        else:
            full_chain = raw_headings
        section_path = ' > '.join(full_chain) or '(root)'

        # HybridChunker(merge_peers=True) merges adjacent doc_items into one
        # chunk. Three consequences for bbox computation:
        #   1. Marginalia labels and cross-reference glyphs are extracted by
        #      Docling as their own (tiny) doc_items and get merged with the
        #      body paragraph. Taking only the first prov's bbox highlighted
        #      a 50x5pt margin label instead of the body.
        #   2. A merged chunk can span page breaks. The body of one
        #      paragraph may end on page N+1 while its earlier doc_items
        #      sit on page N.
        #   3. A chunk can mix prose with a PictureItem (figure embedded
        #      in a section). Unioning the picture's bbox into the prose
        #      union inflates the highlight to span "top of paragraph →
        #      bottom of figure", looking broken.
        # Strategy: per page, emit ONE region for the union of TEXT items,
        # PLUS one region per PICTURE item (un-unioned with text or with
        # other pictures). Tables stay in the text union — they contribute
        # markdown content to the chunk text and the table-region is the
        # right thing to highlight. The deep-jump highlight paints every
        # region as a separate rectangle, so a section + figure becomes
        # two rectangles on the same page rather than one giant box.
        # `page_no`/`bbox` mirror regions[0] for callers that still consume
        # the single-region fields.
        regions: list[dict] | None = None
        bbox = None
        page_no = None
        text_bboxes_per_page: dict[int, list[tuple[float, float, float, float]]] = {}
        picture_bboxes_per_page: dict[int, list[tuple[float, float, float, float]]] = {}
        said: dict[tuple, dict] = {}        # (page, box) -> what stands in that box (_region_words)
        first_page_seen: int | None = None
        for item in (raw.meta.doc_items or []):
            is_picture = getattr(item, 'label', None) == DocItemLabel.PICTURE
            words = None if is_picture else _region_words(item, doc)
            for p in (getattr(item, 'prov', None) or []):
                p_page = getattr(p, 'page_no', None)
                bb = getattr(p, 'bbox', None)
                if p_page is None or bb is None:
                    continue
                try:
                    tup = tuple(float(v) for v in bb.as_tuple())
                except Exception:
                    continue
                page_int = int(p_page)
                if is_picture:
                    picture_bboxes_per_page.setdefault(page_int, []).append(tup)
                else:
                    text_bboxes_per_page.setdefault(page_int, []).append(tup)
                    if words:
                        said[(page_int, tup)] = {k: ([c for c in v if c[0] == page_int] if k == 'cells' else v)
                                                 for k, v in words.items()}
                if first_page_seen is None:
                    first_page_seen = page_int
        if text_bboxes_per_page or picture_bboxes_per_page:
            # Region order: first page seen first (matches reading order),
            # then any other pages sorted ascending. Within each page emit
            # ONE region per text item (in encounter order) plus one region
            # per picture item.
            #
            # Earlier this unioned all text items per page into a single
            # bbox. That works when the items are contiguous, but docling
            # sometimes lumps geometrically-distant items into the same
            # chunk (e.g. a stray right-column header at the top of a page
            # ending up bagged with the actual content lower in the column).
            # The union then spans both items and the white space between,
            # producing a "highlight that doesn't enclose any concrete
            # text" effect. Per-item regions outline each actual line/
            # paragraph instead, so the user sees the precise text the
            # chunk references — even when an item is misgrouped, it shows
            # up as its own small box, not as part of a giant rectangle.
            all_pages = set(text_bboxes_per_page) | set(picture_bboxes_per_page)
            other_pages = sorted(p for p in all_pages if p != first_page_seen)
            ordered_pages = (
                [first_page_seen] + other_pages if first_page_seen is not None
                else sorted(all_pages)
            )
            regions = []
            for p_page in ordered_pages:
                for tb in (text_bboxes_per_page.get(p_page) or []):
                    regions.append({
                        'page_no': p_page,
                        'bbox': [tb[0], tb[1], tb[2], tb[3]],
                        **{k: ([c[1:] for c in v] if k == 'cells' else v)
                           for k, v in said.get((p_page, tb), {}).items() if v},
                    })
                for pb in (picture_bboxes_per_page.get(p_page) or []):
                    regions.append({
                        'page_no': p_page,
                        'bbox': [pb[0], pb[1], pb[2], pb[3]],
                    })
            if regions:
                # `page_no` / `bbox` denormalised fields on the chunk now
                # mirror the FIRST region for callers that still consume
                # the legacy single-rect fields. The full geometry lives
                # in regions[].
                page_no = regions[0]['page_no']
                bbox = regions[0]['bbox']

        section_level = getattr(raw.meta, 'headings_level', None)

        # Inject captions for any PictureItem/TableItem this chunk
        # contains. Caption text is prepended so it acts as framing for
        # the (sparse) cell content or surrounding prose. `kind` flips
        # to 'picture_caption' / 'table_caption' only when the chunk is
        # exclusively that one item — i.e. the caption IS the chunk's
        # primary content. Mixed chunks (table + paragraph, picture +
        # text) stay 'text' because the prose framing remains the
        # dominant content; the caption is supplementary.
        chunk_kind, caption_for, caption_text = _resolve_chunk_caption(
            raw.meta.doc_items or [], caption_manifest,
        )
        if caption_text:
            text = caption_text + '\n\n' + text
            for it in (raw.meta.doc_items or []):
                ref = getattr(it, 'self_ref', None)
                if ref and ref in caption_manifest:
                    consumed_self_refs.add(ref)

        chunks.append(MdChunk(
            doc_path=rel_path,
            chunk_index=i,
            section_path=section_path,
            text=text,
            token_count=_chunker.tokenizer.count_tokens(text),
            page_no=int(page_no) if page_no is not None else None,
            bbox=bbox,
            regions=regions,
            section_level=int(section_level) if section_level is not None else None,
            kind=chunk_kind,
            caption_for=caption_for,
        ))

    # ── Orphan caption chunks ──────────────────────────────────────────
    # Pictures with no surrounding text get dropped by the chunker (text
    # was empty). Emit standalone caption chunks for them so the picture
    # is still indexable, citable, and bbox-highlightable. Same applies
    # to any TableItem whose chunk got filtered out — rare but possible.
    next_idx = len(chunks)
    for self_ref, entry in caption_manifest.items():
        if self_ref in consumed_self_refs:
            continue
        prov = entry.get('prov')
        page_no = prov.get('page_no') if prov else None
        bbox = prov.get('bbox') if prov else None
        regions = [{'page_no': page_no, 'bbox': bbox}] if (page_no and bbox) else None
        caption = entry.get('caption') or ''
        if not caption.strip():
            continue
        chunks.append(MdChunk(
            doc_path=rel_path,
            chunk_index=next_idx,
            section_path=entry.get('section_path') or '(root)',
            text=caption,
            token_count=_chunker.tokenizer.count_tokens(caption),
            page_no=int(page_no) if page_no is not None else None,
            bbox=bbox,
            regions=regions,
            section_level=None,
            kind=entry.get('kind') or 'text',
            caption_for=self_ref,
        ))
        next_idx += 1

    # ── Text inside pictures (presentations) ──────────────────────────
    # Docling lays a diagram out as a PICTURE whose boxes and labels are its
    # children; the chunker never walks into pictures, so a slide that says
    # everything in a diagram had no chunk at all.
    # Then a slide with only headings (its content an image: "Examples -
    # Container Diagram") still has no chunk; its headings say what is on it.
    # Any PDF, not only a presentation: a page printed from a web application keeps its text inside picture items
    # (Cortex, 2026-10-15: a governance deliberation, 1,512 of its 1,561 characters, indexed as one link line)
    chunks.extend(_picture_text_chunks(doc, page_headings if page_headings is not None else _SlideHeadings(),
                                       covered_refs, _chunker.tokenizer, rel_path, len(chunks)))
    # A heading no chunk carries - a slide's subtitle, or a form's field label with nothing under it ("Titular 2",
    # "Banco de Destino/ Recetor da conta": Cortex, 2026-10-15, a form's labels were in no passage) - becomes a chunk of
    # its own, for every PDF: a PDF heading is otherwise only a passage's section path, never its searchable text.
    chunks.extend(_heading_only_chunks(doc, page_headings if page_headings is not None else _page_headings(doc), chunks,
                                       _chunker.tokenizer, rel_path, slides=page_headings is not None))

    # ── Per-bullet split for list-only chunks ─────────────────────────
    # Docling's HybridChunker bags a whole bulleted list into ONE chunk
    # (each bullet too short on its own to pass min_tokens). The bbox/
    # regions per chunk then point to ALL bullets in the list — clicking
    # "Azure AI Fundamentals AI-901" highlights the entire 7-bullet cert
    # list, and Diana cites a single tag (e.g. "1") for all 7 items.
    #
    # Split each bullet-only chunk into N per-bullet chunks: each carries
    # ONE bullet's text + ONE region. We only split when the line count
    # matches the region count (1-to-1 docling mapping); otherwise we
    # keep the chunk intact rather than guess which region goes with
    # which bullet.
    chunks = _split_bullet_chunks(chunks, _chunker.tokenizer, doc=doc,
                                  heading_ancestors=heading_ancestors,
                                  rel_path=rel_path, slide_headings=page_headings)

    # ── Super-parent chunks across sibling subsections ────────────────
    # The per-subsection parent + per-bullet sub-chunks are precise but
    # short. Verbose queries like "antónio certifications and
    # qualifications" rerank short list-shaped chunks poorly even when
    # the right hierarchy is in their text. The fix is to also emit one
    # WIDER chunk per top-level container heading (e.g. "CERTIFICATIONS"
    # spans AI/ML/Data + Architecture + PM/Agile, "Vision-Box · Portugal"
    # spans CDO + CTO + R&D Director). Its text concatenates every
    # sibling subsection's content; its regions[] is the union of every
    # sibling's regions — so clicking the citation still highlights real
    # rectangles, just many of them at once. The reranker then chooses
    # the right granularity per query: broad questions favour the
    # super-parent (~all bullets in one place), specific questions still
    # win with the per-bullet sub-chunk.
    # (a presentation: one per slide - its title repeats across a chapter's slides)
    chunks = _add_super_parent_chunks(chunks, _chunker.tokenizer, per_page=page_headings is not None)

    # ── A presentation: the whole slide as one passage too ───────────────
    # Docling breaks a slide into its text boxes, and the passes above keep
    # them apart (one per bullet group, each under its own heading chain). A
    # question about what the slide SAYS then meets fragments of 300-400
    # characters that rank poorly on their own (Cortex, 2026-10-14: an
    # 8-slide deck became 43 passages; the slide that answered "what is the
    # Silver Economy" was six fragments, the one with its bullets scored
    # -2.5 by the reranker). One passage per slide, its headings once and its
    # text boxes in reading order, gives the reranker the slide itself; the
    # fragments stay for precise citations. Junk boxes ("- ·") are dropped.
    # Any other PDF laid out as boxes (a marketing leaflet, a one-page product sheet) fragments the same way
    # (Cortex, 2026-10-14: leaflets of 9 passages with 8 under 200 characters): a page whose text chunks are short
    # gets the same roll-up; a page of long passages (a Word document's rendering) is left alone.
    # A slide of numbered cards (an agenda: "01" over "Introdução à formação", "02" over ..., in a grid): Docling reads
    # it down the columns and took one column of coloured boxes for a picture, so its passages ran "01, 05, 09, 03,
    # 07, ..." and "02 06 10 13" apart from their titles (Cortex register #460, 2026-11-16). Such a slide becomes one
    # passage, its cards in their numbers' order, each number with its title (_numbered_cards).
    # With `slide_layout` (models.Chunking): the vision model orders every slide's text and names its page furniture
    # first (_with_slide_layout); the numbered-card rule then covers the slides it left as they were or could not read.
    if page_headings is not None:
        chunks, done = _with_slide_layout(doc, chunks, page_headings, _chunker.tokenizer, rel_path, abs_path,
                                          slide_layout, chunker=_chunker, given=furniture)
        chunks = _with_numbered_cards(doc, chunks, page_headings, _chunker.tokenizer, rel_path, skip=done)
    chunks = _slide_rollups(chunks, _chunker.tokenizer, page_headings if page_headings is not None else _SlideHeadings(),
                            fragmented_only=page_headings is None)

    # Guarantee no chunk exceeds the embedder. Docling keeps an atomic element
    # (a large table/list) as one chunk, and _add_super_parent_chunks can
    # concatenate siblings — either can blow past bge-m3's context. Since
    # noted-rag embeds a doc's chunks in one ATOMIC call, a single oversized
    # chunk fails the WHOLE document's embed (it lands in the graph but never
    # the vector corpus). Hard-split the oversized tail so that can't happen.
    chunks = _split_oversized_chunks(chunks)
    if ocr_used:
        chunks = [replace(c, text=_drop_stray_glyphs(c.text)) if any(_is_cjk(ch) for ch in (c.text or '')) else c for c in chunks]
        chunks = [c for c in chunks if (c.text or '').strip()]
        for i, c in enumerate(chunks):
            c.chunk_index = i

    _cells_in_table_regions(doc, chunks)
    logger.info(
        'pdf scan: %s -> %d chunks across %d pages (toc_dropped=%d, ratio=%.2f, captions=%d)',
        rel_path, len(chunks), page_count, n_toc_dropped, TOC_FILTER_RATIO,
        sum(1 for c in chunks if c.kind in ('picture_caption', 'table_caption')),
    )
    return chunks


# Conservative CHARACTER cap (tokens are always fewer than chars here, so this
# stays well under bge-m3's 4096-token slot even for token-dense tables).
# Only the ~0.4% oversized tail is affected; normal chunks (p99 ~3.9k chars)
# pass through untouched.
_MAX_CHUNK_CHARS = int(os.environ.get('MAX_CHUNK_CHARS', '6000'))
_CHUNK_SPLIT_OVERLAP = int(os.environ.get('CHUNK_SPLIT_OVERLAP', '400'))


def _slide_text(c: MdChunk, heads: list[str]) -> str:
    """A slide fragment's own words: without the heading lines the passes above prefixed (the slide's chain, or any of
    its headings), whitespace collapsed."""
    chain = ' > '.join(heads)
    lines = []
    for line in (c.text or '').split('\n'):
        t = line.strip()
        if not t or t == chain or t in heads or t == c.section_path:
            continue
        lines.append(t)
    return ' '.join(' '.join(lines).split())


FRAGMENT_CHARS = 400          # a page whose text chunks average under this is "fragmented" (a leaflet, a slide)
MIN_CARDS = 3                 # numbered cards that make a slide an agenda / card grid (_numbered_cards)


def _label_number(text: str) -> int | None:
    """A card's number: "01", "7", "12." - one to three digits, nothing else. None for any other text."""
    t = text.strip().rstrip('.)').strip()
    return int(t) if t and len(t) <= 3 and t.isdigit() else None


def _numbered_cards(doc, page_headings) -> dict[int, tuple[list[tuple[str, list[float]]], list[str]]]:
    """Per slide with MIN_CARDS numbers or more each over its own title: ([("01 Introdução à formação", box), ...] in
    the numbers' order, [the slide's other words, in Docling's order]). A card is a number box with a text box right
    under it - overlapping it across, its top within one and a half of the number's height below - the nearest such.
    Every text of the page counts, the text Docling nests in pictures too (a column of coloured boxes it took for a
    picture held 02, 06, 10, 13 and their titles). Headings and page furniture (the "Informação Interna" footer, a
    slide number) are not cards nor other words. Plain string and box arithmetic, no patterns."""
    items = _slide_items(doc, page_headings)
    out: dict[int, tuple[list[tuple[str, list[float]]], list[str]]] = {}
    for page, texts in items.items():
        cards = _cards_of(texts)
        if cards is not None:
            out[page] = cards
    return out


def _slide_items(doc, page_headings, chunker=None, inner_headings: bool = False) -> dict[int, list[tuple[str, list[float]]]]:
    """Each slide's text boxes, in Docling's order: (text, box) - the text it nests in pictures too, and with `chunker`
    its tables, each written as the chunker writes it (its serializer: a table's rows as triples, a list item with its
    marker "- b) ..."); not its headings (the passage opens with them) nor what Docling marked as page furniture.
    Measured 2026-11-16 on the 23 presentations: built from the boxes' bare text, the slide passages lost every table
    (the C4 deck's summary, the rates of the Depósitos a Prazo guide) and the lists' "a)", "b)", "iv.".
    inner_headings: only the slide's title chain (_slide_chain) is left out; its other headings stay as boxes in their
    place, each over its own items - a wrapped heading as one box, at its first line's place. Cortex register #466,
    2026-11-18: a slide of sub-headings ("Reais:" / "Potenciais:" over their own lists) became a passage that opened
    with every heading joined ("A > Reais: > Potenciais:") and then every item, none under its own heading."""
    from docling_core.types.doc import DocItemLabel

    furniture = _furniture(doc)
    ser = None
    if chunker is not None:
        try:
            ser = chunker.serializer_provider.get_serializer(doc)
        except Exception:  # noqa: BLE001 - the boxes' bare text then
            ser = None
    items: dict[int, list[tuple[str, list[float]]]] = {}
    joined: set[tuple[int, str]] = set()             # (page, wrapped heading) already placed as a box
    for item, _level in doc.iterate_items(traverse_pictures=True):
        label = getattr(item, 'label', None)
        if label == DocItemLabel.PICTURE:
            continue
        # a heading is the passage's first line when it is one of the slide's headings; one that is not (the Guia de
        # Depósitos' "Capitalização", lost so, 2026-11-16) stays as the slide's text
        is_heading = label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE)
        if label == DocItemLabel.TABLE and ser is None:
            continue
        text = ' '.join((getattr(item, 'text', '') or '').split())
        if ser is not None and (label in (DocItemLabel.TABLE, DocItemLabel.LIST_ITEM) or not text):
            try:
                text = (ser.serialize(item=item).text or '').strip() or text
            except Exception:  # noqa: BLE001 - the bare text then
                pass
        page, bb = _first_prov(item)
        if not text or page is None or bb is None:
            continue
        # the footer: this item itself, or (words, not a number) a text seen as a footer anywhere. A card's "11" is not
        # slide 11's page number though the two read the same (the Agenda lost its cards 11 and 12 so, 2026-11-16)
        if str(getattr(getattr(item, 'content_layer', None), 'value', '')) == 'furniture':
            continue
        if text in furniture and _label_number(text) is None:
            continue
        if inner_headings:
            lead = _slide_chain(page_headings, page, None)
            plain = _plain_heading(text)
            whole = getattr(page_headings, 'aliases', {}).get((page, plain), plain)
            if text in lead or (is_heading and whole in lead):
                continue
            if is_heading and whole != plain:            # one line of a wrapped heading: the whole heading, once
                if (page, whole) in joined:
                    continue
                joined.add((page, whole))
                text = whole
            elif is_heading:
                text = plain
            items.setdefault(page, []).append((text, bb))
            continue
        if text in (page_headings.get(page) or []):
            continue
        if is_heading and (_plain_heading(text) in (page_headings.get(page) or [])
                           or (page, _plain_heading(text)) in getattr(page_headings, 'aliases', {})):
            continue
        items.setdefault(page, []).append((text, bb))
    return items


def _cards_of(texts: list[tuple[str, list[float]]]) -> tuple[list[tuple[str, list[float]]], list[str]] | None:
    """A slide's numbered cards (see _numbered_cards), or None when it has fewer than MIN_CARDS."""
    # boxes as (left, upper, right, lower) whichever way the page's y axis runs
    box = [(min(b[0], b[2]), max(b[1], b[3]), max(b[0], b[2]), min(b[1], b[3])) for _, b in texts]
    used: set[int] = set()
    cards: list[tuple[int, str, list[float]]] = []
    for i, (text, _b) in enumerate(texts):
        n = _label_number(text)
        if n is None:
            continue
        l, up, r, lo = box[i]
        height = up - lo
        best = None
        for j, (other, _o) in enumerate(texts):
            if j == i or j in used or _label_number(other) is not None:
                continue
            ol, oup, or_, olo = box[j]
            gap = lo - oup                              # how far under the number its top is
            if min(r, or_) - max(l, ol) <= 0 or gap < -0.25 * height or gap > 1.5 * height:
                continue
            if best is None or gap < best[0]:
                best = (gap, j)
        if best is None:
            continue
        j = best[1]
        used.update((i, j))
        ol, oup, or_, olo = box[j]
        cards.append((n, f"{text} {texts[j][0]}", [min(l, ol), max(up, oup), max(r, or_), min(lo, olo)]))
    if len(cards) < MIN_CARDS:
        return None
    cards.sort(key=lambda c: c[0])
    other = [t for k, (t, _b) in enumerate(texts) if k not in used]
    return [(t, b) for _, t, b in cards], other


def _slide_passage(page: int, page_headings, lines: list[tuple[str, list[float] | None]], tokenizer,
                   rel_path: str, heads: list[str] | None = None) -> MdChunk | None:
    """One passage for a slide: its headings (`heads`, else all the slide's), then `lines` (text, box) one a line; a
    region per box. None when it would be too long for a passage (the slide keeps its fragments)."""
    heads = list(heads) if heads is not None else list(page_headings.get(page) or [])
    text = (' > '.join(heads) + '\n\n' if heads else '') + '\n'.join(t for t, _ in lines)
    if len(text) > _MAX_CHUNK_CHARS or not lines:
        return None
    regions = [{'page_no': page, 'bbox': b, 'text': ' '.join(t.split())} for t, b in lines if b]
    return MdChunk(
        doc_path=rel_path, chunk_index=0, section_path=' > '.join(_slide_chain(page_headings, page, None)) or '(root)',
        text=text, token_count=tokenizer.count_tokens(text), page_no=page, bbox=regions[0]['bbox'] if regions else None,
        regions=regions or None, section_level=None, kind='text', caption_for=None)


def _replace_slides(chunks: list[MdChunk], made: dict[int, MdChunk]) -> list[MdChunk]:
    """The chunks with each page in `made` having its text passages (Docling's fragments, the text of its pictures, the
    roll-up material) give way to its one passage; its tables and other chunks stay."""
    def given_way(c: MdChunk) -> bool:
        pages = {r.get('page_no') for r in (c.regions or [])} or {c.page_no}
        return c.kind == 'text' and c.page_no in made and pages <= {c.page_no}
    out = [c for c in chunks if not given_way(c)] + [made[p] for p in sorted(made)]
    for i, c in enumerate(out):
        c.chunk_index = i
    return out


def _with_numbered_cards(doc, chunks: list[MdChunk], page_headings, tokenizer, rel_path: str,
                         skip: set[int] = frozenset()) -> list[MdChunk]:
    """The chunks with each numbered-card slide (not in `skip`: the vision model ordered it already) as one passage:
    its headings, its cards in order, its other words; one region per card."""
    made: dict[int, MdChunk] = {}
    counts = []
    for page, (ordered, other) in sorted(_numbered_cards(doc, page_headings).items()):
        if page in skip:
            continue
        passage = _slide_passage(page, page_headings, ordered + [(t, None) for t in other], tokenizer, rel_path)
        if passage:
            made[page] = passage
            counts.append(len(ordered))
    if not made:
        return chunks
    logger.info('numbered-card slides: %d (%s cards)', len(made), ', '.join(map(str, counts)))
    return _replace_slides(chunks, made)


SLIDE_WIDTH = 1280            # the slide's picture for the vision model, in pixels across
FOOTER_MAX = 40               # a text this short that repeats on most slides is the deck's footer, not content
FOOTER_SHARE = 0.5            # ... on at least this share of the slides (and three of them)


def _slide_jpeg(pdf, page: int) -> bytes:
    import io
    pg = pdf[page - 1]
    img = pg.render(scale=SLIDE_WIDTH / pg.get_width()).to_pil().convert('RGB')
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=88)
    return buf.getvalue()


MARGIN = 0.12                 # the share of a page's height at its top and bottom where a page number stands


def _deck_furniture(items: dict[int, list[tuple[str, list[float]]]], heights: dict[int, float] | None = None,
                    given: dict[str, list[str]] | None = None) -> dict[int, set[int]]:
    """Per slide, the boxes that are page furniture. `given` (the .pptx's own: its template's texts, its footer, date
    and slide-number placeholders - Cortex's slide_furniture): a box whose text is one of its page's, or is made only of
    their words (Docling merging a slide number and a footer into one box). Always: a number that is the page's own, in
    its top or bottom margin. Without `given` (a presentation's PDF): also a short text that stands in a margin of most
    pages - in the margins only: a repeated text in the middle of a slide is content ("Conta Poupança Livre" on 7
    screenshots of an application, taken for a footer when the margins were not asked, 2026-11-16)."""
    def margin(page: int, b: list[float]) -> bool:
        h = (heights or {}).get(page)
        if not h:
            return False
        lo, up = min(b[1], b[3]), max(b[1], b[3])           # PDF space: y grows upwards
        return lo < MARGIN * h or up > (1 - MARGIN) * h
    footers: set[str] = set()
    if not given:
        count: dict[str, int] = {}
        for page, boxes in items.items():
            for t in {t for t, b in boxes if len(t) <= FOOTER_MAX and margin(page, b)}:
                count[t] = count.get(t, 0) + 1
        slides = max(1, len(items))
        footers = {t for t, n in count.items() if n >= 3 and n >= FOOTER_SHARE * slides}
    out: dict[int, set[int]] = {}
    for page, boxes in items.items():
        theirs = {_norm(t) for t in (given or {}).get(str(page), [])}
        words = {w for t in theirs for w in t.split()}
        drop = set()
        for k, (t, b) in enumerate(boxes):
            n = _norm(t)
            if n in theirs or (theirs and len(t) <= FOOTER_MAX and n.split() and set(n.split()) <= words):
                drop.add(k)
            elif _label_number(t[2:] if t.startswith('- ') else t) == page and margin(page, b):
                # the page's own number in its margin ("02" in the Agenda's middle is not), a list item's too ("- 3":
                # the Conta Biz deck's page number, docling's list item, 2026-11-16)
                drop.add(k)
            elif t in footers and margin(page, b):
                drop.add(k)
        out[page] = drop
    return out


def _norm(text: str) -> str:
    return ' '.join(''.join({'–': '-', '—': '-', '’': "'", '‘': "'", '“': '"', '”': '"'}.get(c, c)
                            for c in (text or '').lower()).split())


def _find_word(hay: str, needle: str, start: int, taken: set[int]) -> int:
    """The first place at or after `start` where `needle` stands in `hay` as whole words, not at a place taken."""
    at = start
    while True:
        i = hay.find(needle, at)
        if i < 0:
            return -1
        before = hay[i - 1] if i > 0 else ' '
        after = hay[i + len(needle)] if i + len(needle) < len(hay) else ' '
        if not before.isalnum() and not after.isalnum() and i not in taken:
            return i
        at = i + 1


def _squash(text: str) -> str:
    """Letters and digits only, lower case: how a box and a transcription are compared - spaces, punctuation and bullet
    glyphs (the fonts' private "\uf0a7", "❑") are written differently by the two, and a PDF's text layer glues words
    ("OCliente preenche" for "O Cliente preenche")."""
    return ''.join(c for c in _norm(text) if c.isalnum())


SHORT = 4                     # a box this short (squashed) is matched as a whole word only: "01", "3", "i"


def _transcription_order(boxes: list[tuple[str, list[float]]], skip: set[int], transcript: str,
                         lead: list[str] | tuple = ()) -> list[int]:
    """The boxes (not those in `skip`) in the order the transcription has their words: each box placed where its text
    - whole, else its first characters - first stands in the transcription, unclaimed, compared on letters and digits
    only (_squash); a short box as a whole word. A box not found there (text the transcription leaves out: an
    application's controls on a screenshot, an icon's letter) keeps its place after the box before it in Docling's
    order. Only positions come from the transcription, never words. Measured 2026-11-16 on the 23 presentations: compared
    as written, 612 boxes were not found (bullet glyphs, glued words, a list marker - slide 20's "EXCEÇÃO" ended after
    its two items, register #464).
    `lead`: the slide's title chain, not among the boxes - its first place in the transcription is no box's (Cortex
    register #466, 2026-11-18: the sub-heading "Fornecedores e Parcerias" was placed inside the title "Pessoas
    Relacionadas, Fornecedores e Parcerias", before the items of the sub-heading above it)."""
    flat = _norm(transcript)
    hay = _squash(transcript)
    plain = flat                                     # unmasked, the same length: places are counted on it
    for h in lead:
        sq, nh = _squash(h), _norm(h)
        if len(sq) >= SHORT and sq in hay:
            i = hay.find(sq)
            hay = hay[:i] + '#' * len(sq) + hay[i + len(sq):]
        if nh and nh in flat:
            i = flat.find(nh)
            flat = flat[:i] + '#' * len(nh) + flat[i + len(nh):]
    taken: set[int] = set()
    taken_flat: set[int] = set()
    pos: dict[int, float] = {}

    def first_free(needle: str) -> int:
        at = 0
        while True:
            i = hay.find(needle, at)
            if i < 0 or i not in taken:
                return i
            at = i + 1
    for k, (text, _b) in enumerate(boxes):
        if k in skip:
            continue
        bare = text[2:] if text.startswith('- ') else text
        sq = _squash(bare)
        if not sq:
            continue
        if len(sq) < SHORT:
            i = _find_word(flat, _norm(bare), 0, taken_flat)
            if i >= 0:
                taken_flat.add(i)
                # its place in the squashed transcription: the letters before it there
                pos[k] = float(len(_squash(plain[:i])))
            continue
        i = first_free(sq)
        if i < 0 and len(sq) > 24:
            i = first_free(sq[:24])
        if i >= 0:
            pos[k] = float(i)
            taken.add(i)
    last = -1.0
    for k in range(len(boxes)):
        if k in skip:
            continue
        if k in pos:
            last = pos[k]
        else:
            last += 0.001
            pos[k] = last
    return sorted(pos, key=lambda k: (pos[k], k))


def _transcribe(preset: str, jpeg: bytes) -> str | None:
    """The vision model's transcription of a slide in reading order, or None when it gives none."""
    import base64

    import httpx

    from ..config import settings

    body = {'model': preset, 'stream': False, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Transcribe this slide.'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()}}]}]}
    try:
        r = httpx.post(f'{settings.agent_server_url}/v1/chat/completions', json=body, timeout=120)
        r.raise_for_status()
        content = (r.json()['choices'][0]['message']['content'] or '').strip()
    except Exception as e:  # noqa: BLE001 - this slide keeps Docling's order; said in the log
        logger.warning('slide layout: no transcription (%s: %s)', type(e).__name__, str(e)[:200])
        return None
    if '</think>' in content:
        content = content.rsplit('</think>', 1)[1]
    return content.strip() or None


def _heads_over_their_items(boxes: list[tuple[str, list[float]]], order: list[int], heads: set[int],
                            containers: bool = False) -> list[int]:
    """`order` with each run of headings read one after another (a row of column titles read across: "Reais | Potenciais
    | Presumidos", then their texts) given their own boxes: after each heading, the boxes that stand under it - across
    its width, below it, above the next heading under it - in their order. A box under two headings of the run (a line
    across the columns) is no one's and keeps its place; a run where some heading has no box under it is left as it is.
    Cortex register #466, 2026-11-18: three column titles over their three texts were read as a row, then the texts.
    containers (a page of a document, not a slide): the headings that open the run with nothing under them and stand
    ABOVE the next one are the columns' own section title ("CERTIFICATIONS", then "AI, Machine Learning, Data" and
    "Architecture, Cloud, Engineering" side by side) - they keep their place and the rest of the run is put in order.
    Before, the title's having no box of its own left the whole run as Docling read it (a CV, Cortex register #937,
    2026-12-29: the right column's certificates filed under the left column's second title)."""
    def edges(k):                                       # (left, top, right, bottom), y up (PDF space)
        b = boxes[k][1]
        return min(b[0], b[2]), max(b[1], b[3]), max(b[0], b[2]), min(b[1], b[3])

    def under(h, k) -> bool:
        hl, ht, hr, hb = edges(h)
        l, t, r, b = edges(k)
        if min(hr, r) - max(hl, l) <= 0 or t > hb + 0.5 * (ht - hb):
            return False                                # not in its column, or not below it
        # no other heading between them in that column
        return not any(o != h and (lambda ol, ot, or_, ob: min(hr, or_) - max(hl, ol) > 0 and ob >= t and ot <= hb)(*edges(o))
                       for o in heads)
    out = list(order)
    i = 0
    while i < len(out) - 1:
        if not (out[i] in heads and out[i + 1] in heads):
            i += 1
            continue
        j = i
        while j < len(out) and out[j] in heads:
            j += 1
        run = out[i:j]
        rest = [k for k in out if k not in heads]
        mine = {h: [k for k in rest if under(h, k)] for h in run}
        while containers and len(run) > 2 and not mine[run[0]] and edges(run[0])[3] >= edges(run[1])[1] - 1.0:
            run = run[1:]                               # the columns' section title: above them, nothing of its own
            i += 1
        shared = {k for h in run for k in mine[h] if sum(k in mine[g] for g in run) > 1}
        mine = {h: [k for k in mine[h] if k not in shared] for h in run}
        if not all(mine.values()):
            i = j
            continue
        claimed = {k for h in run for k in mine[h]}
        block = [x for h in run for x in [h] + mine[h]]
        before = [k for k in out[:i] if k not in claimed]
        after = [k for k in out[j:] if k not in claimed]
        out = before + block + after
        i = len(before) + len(block)
    return out


def _lists_by_column(doc) -> int:
    """A top-level list that Docling read as ONE list although its items stand in two columns of the page - the items
    of the left column, then those of the right one - cut into one list a column, in place and in the same order, so
    each can go under its own column's title (_columns_under_their_heads, which calls this first). The cut is where an
    item, on the page of the one before it, starts HIGHER than that one ends and shares nothing of the width of the
    items since the last cut. Measured 2026-12-29 on a CV (Cortex register #937): four certificates of the left column
    and six of the right one were one list of ten, so the six had no title of their own to go under. Returns how many
    lists were cut."""
    body = getattr(doc, 'body', None)
    kids = list(getattr(body, 'children', None) or [])
    out, cut = [], 0
    for ref in kids:
        out.append(ref)
        try:
            item = ref.resolve(doc)
        except Exception:  # noqa: BLE001 - an item that cannot be read keeps its place
            continue
        if str(getattr(getattr(item, 'label', None), 'value', getattr(item, 'label', ''))) != 'list':
            continue
        children = list(getattr(item, 'children', None) or [])
        parts: list[list] = [[]]
        span = prev = None                              # the current part's (left, right); the item before's (page, bottom)
        for child in children:
            try:
                page, box = _first_prov(child.resolve(doc))
            except Exception:  # noqa: BLE001
                page, box = None, None
            if page is None or box is None:
                parts[-1].append(child)
                continue
            left, right, top, bottom = min(box[0], box[2]), max(box[0], box[2]), max(box[1], box[3]), min(box[1], box[3])
            if span is not None and prev is not None and prev[0] == page and top > prev[1] \
                    and min(span[1], right) - max(span[0], left) <= 0:
                parts.append([])
                span = None
            parts[-1].append(child)
            span = (left, right) if span is None else (min(span[0], left), max(span[1], right))
            prev = (page, bottom)
        if len(parts) < 2:
            continue
        try:
            made = []
            for part in parts[1:]:
                group = doc.add_list_group(name=getattr(item, 'name', None), parent=None,
                                           content_layer=getattr(item, 'content_layer', None))
                body.children = [r for r in body.children if r.cref != group.self_ref]   # placed below, not at the end
                for child in part:
                    node = child.resolve(doc)
                    node.parent = group.get_ref()
                    group.children.append(child)
                made.append(group.get_ref())
            item.children = list(parts[0])
        except Exception as e:  # noqa: BLE001 - the list stays whole, as Docling read it
            logger.warning('a list in two columns could not be cut: %s', e)
            continue
        out.extend(made)
        cut += 1
    if cut:
        body.children = out
        logger.info('lists in two columns cut into one a column: %d', cut)
    return cut


def _columns_under_their_heads(doc) -> int:
    """A page's column titles that Docling read one after another, before the columns, put back over their own columns
    - in the document itself, before anything is chunked, so every passage is under its own title. Docling 2.155.0's
    reading order reads two titles standing side by side as a row ("Super DP", "DP XL"), then the first column, then
    the second: every passage of BOTH columns then sat under the second title (measured 2026-12-02 on a savings
    leaflet: Super DP's rates, "Taxa de remuneração 1,60%", under the section "DP XL"; Docling 2.102.1 read each title
    and then its column). The same rule as a slide's (_heads_over_their_items), over the page's top-level items - a
    list counts as one item, with the box around its bullets: only a run of headings each with items of its own under
    it is touched; headings one under another (a title and its sub-heading) are left as they are. A presentation's
    slides get the rule from their own passages (_with_slide_layout). Returns how many pages were put in order."""
    from docling_core.types.doc import DocItemLabel

    _lists_by_column(doc)
    kids = list(getattr(getattr(doc, 'body', None), 'children', None) or [])
    if not kids:
        return 0
    entries: list[tuple[int | None, list[float] | None, bool]] = []      # (page, box, is a heading) per top-level item
    for ref in kids:
        try:
            item = ref.resolve(doc)
        except Exception:  # noqa: BLE001 - an item that cannot be read keeps its place
            entries.append((None, None, False))
            continue
        page, box = _first_prov(item)
        if page is None:                              # a group (a list): the box around its items on their first page
            for child in (getattr(item, 'children', None) or []):
                try:
                    c_page, c_box = _first_prov(child.resolve(doc))
                except Exception:  # noqa: BLE001
                    continue
                if c_page is None or c_box is None:
                    continue
                if page is None:
                    page, box = c_page, list(c_box)
                elif c_page == page:
                    box = [min(box[0], c_box[0], box[2], c_box[2]), min(box[1], c_box[1], box[3], c_box[3]),
                           max(box[0], c_box[0], box[2], c_box[2]), max(box[1], c_box[1], box[3], c_box[3])]
        furniture = str(getattr(getattr(item, 'content_layer', None), 'value', '')) == 'furniture'
        is_head = (not furniture and getattr(item, 'label', None) in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE)
                   and bool((getattr(item, 'text', '') or '').strip()))
        entries.append((page, box, is_head))
    changed = 0
    start = 0
    while start < len(kids):
        page = entries[start][0]
        end = start + 1
        while end < len(kids) and entries[end][0] == page:
            end += 1
        run = range(start, end)
        if page is not None and all(entries[k][1] for k in run) and sum(entries[k][2] for k in run) >= 2:
            boxes = [('', entries[k][1]) for k in run]
            order = _heads_over_their_items(boxes, list(range(len(boxes))), {k - start for k in run if entries[k][2]},
                                            containers=True)
            if order != list(range(len(boxes))):
                kids[start:end] = [kids[start + k] for k in order]
                entries[start:end] = [entries[start + k] for k in order]
                changed += 1
        start = end
    if changed:
        doc.body.children = kids
        logger.info('column titles put over their columns: %d page(s)', changed)
    return changed


def _slide_lines(boxes: list[tuple[str, list[float]]], order: list[int]) -> list[tuple[str, list[float] | None]]:
    """The boxes in `order`, one a line, a number box joined to the box after it ("03 Tipos de conflitos de
    interesses"); each box keeps its region."""
    def bare(t: str) -> str:                     # a list item's text without its marker ("- 3" -> "3")
        return t[2:] if t.startswith('- ') else t
    lines: list[tuple[str, list[float] | None]] = []
    k = 0
    while k < len(order):
        text, box = boxes[order[k]]
        if (_label_number(bare(text)) is not None and k + 1 < len(order)
                and _label_number(bare(boxes[order[k + 1]][0])) is None):
            nxt_text, nxt_box = boxes[order[k + 1]]
            lines.append((f'{text} {bare(nxt_text)}', box))
            lines.append(('', nxt_box))
            k += 2
            continue
        lines.append((text, box))
        k += 1
    return lines


def _with_slide_layout(doc, chunks: list[MdChunk], page_headings, tokenizer, rel_path: str, abs_path: str,
                       preset: str | None, chunker=None, given: dict[str, list[str]] | None = None
                       ) -> tuple[list[MdChunk], set[int]]:
    """Every slide's text as passages of its own, from its own boxes (Docling's chunks could run across slides: slide
    2's ended with slide 3's footer and section number, "3 Informação Interna 01"), the deck's furniture left out
    (_deck_furniture), in the order the vision model (`preset`) reads the slide (_transcribe, _transcription_order);
    without a preset or an answer, Docling's order. A numbered-card slide the model could not read is left to the
    card rule. Returns the chunks and the pages the model read."""
    import pypdfium2 as pdfium

    items = _slide_items(doc, page_headings, chunker, inner_headings=True)
    heights = {}
    for no, pg in (getattr(doc, 'pages', None) or {}).items():
        try:
            heights[int(no)] = float(pg.size.height)
        except Exception:  # noqa: BLE001 - a page without a size: its numbers are never taken for the page number
            pass
    furniture = _deck_furniture(items, heights, given)
    pdf = pdfium.PdfDocument(abs_path) if preset else None
    made: dict[int, MdChunk] = {}
    read: set[int] = set()
    dropped = 0
    for page in sorted(set(items) | set(page_headings)):
        boxes = items.get(page) or []
        skip = furniture.get(page, set())
        dropped += len(skip)
        order = [k for k in range(len(boxes)) if k not in skip]
        if preset and len(order) >= 2 and pdf is not None and page <= len(pdf):
            transcript = _transcribe(preset, _slide_jpeg(pdf, page))
            if transcript:
                order = _transcription_order(boxes, skip, transcript, lead=_slide_chain(page_headings, page, None))
                read.add(page)
            elif _cards_of([boxes[k] for k in order]) is not None:
                continue                                 # the card rule orders it
        inner = set((page_headings.get(page) or [])) - set(_slide_chain(page_headings, page, None))
        inner |= {w for (pg, _f), w in getattr(page_headings, 'aliases', {}).items() if pg == page} - set(_slide_chain(page_headings, page, None))
        order = _heads_over_their_items(boxes, order, {k for k in order if boxes[k][0] in inner})
        lines = [(t, b) for t, b in _slide_lines(boxes, order)]
        text_lines = [(t, b) for t, b in lines if t]
        # long slides in passages that fit, each with its own boxes' regions
        parts: list[list[tuple[str, list[float] | None]]] = [[]]
        size = 0
        for t, b in lines:
            if t and size + len(t) > _MAX_CHUNK_CHARS // 2 and parts[-1]:
                parts.append([])
                size = 0
            parts[-1].append((t, b))
            size += len(t)
        made_here = []
        for part in parts:
            passage = _slide_passage(page, page_headings, [(t, b) for t, b in part if t], tokenizer, rel_path,
                                     heads=_slide_chain(page_headings, page, None))
            if passage:
                passage.regions = [{'page_no': page, 'bbox': b, 'text': ' '.join(t.split())} for t, b in part if b] or passage.regions
                made_here.append(passage)
        if not text_lines and page_headings.get(page):
            heads = ' > '.join(page_headings[page])  # a slide with its title only: a passage with its title
            made_here.append(MdChunk(doc_path=rel_path, chunk_index=0, section_path=' > '.join(
                _slide_chain(page_headings, page, None)) or '(root)', text=heads, token_count=tokenizer.count_tokens(heads),
                page_no=page, bbox=None, regions=None, section_level=None, kind='text', caption_for=None))
        if made_here:
            made[page] = made_here
    if pdf is not None:
        pdf.close()
    logger.info('slide passages: %d slides, %d read by %s, %d furniture boxes left out', len(made), len(read),
                preset or 'no model', dropped)
    return _replace_slide_text(chunks, made), set(made)


def _replace_slide_text(chunks: list[MdChunk], made: dict[int, list[MdChunk]]) -> list[MdChunk]:
    """The chunks with every text chunk that touches a slide in `made` given way to that slide's own passages (a chunk
    across two slides goes: both have their own); tables and other chunks stay."""
    def touches(c: MdChunk) -> bool:
        pages = {r.get('page_no') for r in (c.regions or [])} | ({c.page_no} if c.page_no is not None else set())
        return c.kind == 'text' and bool(pages & set(made))
    out = [c for c in chunks if not touches(c)] + [p for page in sorted(made) for p in made[page]]
    for i, c in enumerate(out):
        c.chunk_index = i
    return out


def _slide_rollups(chunks: list[MdChunk], tokenizer, page_headings, fragmented_only: bool = False) -> list[MdChunk]:
    """One passage per slide (page): its headings once, then the slide's text boxes in reading order, each once (a
    fragment whose words are already in an earlier one - a roll-up of its siblings - adds nothing); regions = the
    union. A slide with fewer than two fragments already is one passage. Fragments whose own words are shorter than
    12 characters (a stray "- ·" box) are dropped from the result as well.
    fragmented_only (a PDF that is not a presentation): only pages whose text chunks average under FRAGMENT_CHARS get
    a roll-up - a leaflet's page does, a Word rendering's page of 1,600-character passages does not."""
    from collections import defaultdict

    by_page: dict = defaultdict(list)
    kept: list[MdChunk] = []
    for c in chunks:
        heads = list(page_headings.get(c.page_no) or []) if c.page_no is not None else []
        if c.kind == 'text' and c.page_no is not None and len(_slide_text(c, heads)) < 12 and len((c.text or '').strip()) < 40:
            continue                                     # junk: a box with no words of its own
        kept.append(c)
        if c.kind == 'text' and c.page_no is not None:
            by_page[c.page_no].append(c)
    extras: list[MdChunk] = []
    for page in sorted(by_page):
        heads = list(page_headings.get(page) or [])
        if fragmented_only and sum(len(c.text or '') for c in by_page[page]) / max(1, len(by_page[page])) >= FRAGMENT_CHARS:
            continue
        seen: list[str] = []
        parts: list[tuple[str, MdChunk]] = []
        last = None
        for c in sorted(by_page[page], key=lambda x: x.chunk_index):
            body = _slide_text(c, heads)
            key = body.lower()
            if len(key) < 12 or key in seen or any(k in key for k in seen):
                continue
            seen.append(key)
            if fragmented_only:
                # a document page has no slide headings: each fragment's own heading where it changes, or the page's
                # sections run together (the SWIFT guide's MT 202 table and "MT110 - Advice of Cheques", 2026-10-29)
                head = (c.section_path or '').split(' > ')[-1]
                if head and head != '(root)' and head != last:
                    body = f'{head}\n{body}'
                last = head
            parts.append((body, c))
        if len(parts) < 2:
            continue
        text = (' > '.join(heads) + '\n\n' if heads else '') + '\n\n'.join(b for b, _ in parts)
        if len(text) > _MAX_CHUNK_CHARS:
            continue
        regions = [r for _, c in parts for r in (c.regions or [])]
        extras.append(MdChunk(
            doc_path=parts[0][1].doc_path, chunk_index=0, section_path=' > '.join(_slide_chain(page_headings, page, None)) or '(root)',
            text=text, token_count=tokenizer.count_tokens(text), page_no=page,
            bbox=regions[0]['bbox'] if regions else None, regions=regions or None,
            section_level=None, kind='text', caption_for=None))
    logger.info('page roll-ups (%s): %d, junk fragments dropped: %d', 'fragmented pages' if fragmented_only else 'slides', len(extras), len(chunks) - len(kept))
    out = kept + extras
    for i, c in enumerate(out):
        c.chunk_index = i
    return out


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
            or 0xAC00 <= o <= 0xD7AF or 0x20000 <= o <= 0x2FA1F)


def _drop_stray_glyphs(text: str) -> str:
    """OCR reads an interface icon as a lone CJK character ("Propostas 2026-277 目 Localizar"): one with no CJK
    neighbour (spaces aside) is dropped. Real CJK text comes in runs and is kept."""
    if not any(_is_cjk(ch) for ch in text):
        return text
    chars = list(text)
    keep = []
    for i, ch in enumerate(chars):
        if _is_cjk(ch):
            j = i - 1
            while j >= 0 and chars[j].isspace():
                j -= 1
            k = i + 1
            while k < len(chars) and chars[k].isspace():
                k += 1
            if not ((j >= 0 and _is_cjk(chars[j])) or (k < len(chars) and _is_cjk(chars[k]))):
                continue
        keep.append(ch)
    return ' '.join(''.join(keep).split(' ')).replace('  ', ' ')


def _pair_bytes(ch: str) -> str | None:
    """The two Latin-1 characters a character stands for when the parser read two one-byte codes as one two-byte code
    ("䉡" = "Ba"), or None when either byte is not a printable character."""
    o = ord(ch)
    if not 0x2000 <= o <= 0xFFFF or 0xD800 <= o <= 0xDFFF:
        return None
    hi, lo = o >> 8, o & 0xFF
    if not all(0x20 <= b <= 0x7E or 0xA0 <= b <= 0xFF for b in (hi, lo)):
        return None
    return chr(hi) + chr(lo)


def _undo_pair_decoding(text: str) -> str:
    """Text whose letters the parser read two at a time ("䉡湣漠䍔听匮䄮Ⱐ" for "Banco CTT, S.A., ": a legal footer of
    three account documents, 2026-10-15) back to its letters. Only for a document _pair_decoded_document accepts. A
    run of such characters (spaces and line breaks inside it kept) is replaced when it has at least 2 of them outside
    U+2000-U+2BFF (a bullet, a euro sign or an arrow on its own is never a pair) and its letters read as Latin text:
    70% or more letters, digits and spaces. A lone glyph is left to _drop_stray_glyphs."""
    if not any(_pair_bytes(ch) for ch in text):
        return text
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if _pair_bytes(text[i]) is None or ord(text[i]) <= 0x2BFF:
            out.append(text[i])
            i += 1
            continue
        # the run: pair characters, with spaces between them, from and to one above U+2BFF (a euro sign next to the
        # run is the document's own: "€\n䉡湣..." read " ¬\nBanco...")
        j, last = i, i
        while j < n and (_pair_bytes(text[j]) is not None or text[j] in ' \t\n'):
            if _pair_bytes(text[j]) is not None and ord(text[j]) > 0x2BFF:
                last = j
            j += 1
        run = text[i:last + 1]
        pairs = [ch for ch in run if _pair_bytes(ch) is not None]
        decoded = ''.join(_pair_bytes(ch) or ch for ch in run)
        latin = sum(1 for ch in decoded if ch.isascii() and (ch.isalnum() or ch == ' ') or ch.isalpha()) / max(1, len(decoded))
        if sum(1 for ch in pairs if ord(ch) > 0x2BFF) >= 2 and latin >= 0.7:
            out.append(decoded)
        else:
            out.append(run)
        i = last + 1
    return ''.join(out)


_PAIR_DOCUMENT_SHARE = 0.95


def _pair_decoded_document(texts) -> bool:
    """Whether a document's CJK-range characters are letters read two at a time: then every one of them splits into
    two printable Latin-1 characters. Measured 2026-10-15: 100% in all 38 documents of six domains that have any
    (4,484 in one), 43-69% in real Chinese, Japanese and Korean text - a document under _PAIR_DOCUMENT_SHARE is
    left alone. Private-use characters do not count: a symbol font's bullets (U+F0A7) are always pairs."""
    wide = pairs = 0
    for t in texts:
        for ch in t or '':
            o = ord(ch)
            if o > 0x2BFF and not 0xE000 <= o <= 0xF8FF:
                wide += 1
                pairs += _pair_bytes(ch) is not None
    return wide >= 2 and pairs >= _PAIR_DOCUMENT_SHARE * wide


def _repair_pair_decoding(doc, rel_path: str) -> None:
    """_undo_pair_decoding over every text item (headings, paragraphs, list items, the text inside pictures) and every
    table cell of a converted document, in place, before anything reads them."""
    cells = [c for table in getattr(doc, 'tables', None) or []
             for c in getattr(getattr(table, 'data', None), 'table_cells', None) or []]
    if not _pair_decoded_document([getattr(i, 'text', '') for i in getattr(doc, 'texts', None) or []] + [c.text for c in cells]):
        return
    fixed = 0
    for item in getattr(doc, 'texts', None) or []:
        for attr in ('text', 'orig'):
            value = getattr(item, attr, None)
            if value:
                new = _undo_pair_decoding(value)
                if new != value:
                    setattr(item, attr, new)
                    fixed += attr == 'text'
    for cell in cells:
        if cell.text:
            new = _undo_pair_decoding(cell.text)
            if new != cell.text:
                cell.text = new
                fixed += 1
    if fixed:
        logger.info('scan_pdf: %d text items read two letters per character, restored, in %s', fixed, rel_path)


def _split_oversized_chunks(chunks: list[MdChunk]) -> list[MdChunk]:
    """Window any chunk whose text exceeds `_MAX_CHUNK_CHARS` into overlapping
    sub-chunks so no single chunk can exceed the embedder. Sub-chunks inherit
    the parent's provenance (page/bbox/regions approximate to the parent's span
    — a split table still highlights its region). `chunk_index` is re-sequenced
    so per-doc chunk ids stay unique."""
    cap, overlap = _MAX_CHUNK_CHARS, _CHUNK_SPLIT_OVERLAP
    step = max(1, cap - overlap)
    out: list[MdChunk] = []
    for c in chunks:
        t = c.text or ''
        if len(t) <= cap:
            out.append(c)
            continue
        for start in range(0, len(t), step):
            part = t[start:start + cap]
            if part.strip():
                out.append(replace(c, text=part, token_count=len(part) // 4))
            if start + cap >= len(t):
                break
    return [replace(c, chunk_index=i) for i, c in enumerate(out)]


# Lines starting with a bullet glyph (hyphen, asterisk, bullet, en-dash)
# plus a space, optionally indented. Matches the bullet shapes Docling
# emits when normalising lists to markdown.
_BULLET_LINE_RE = re.compile(r'^\s*(?:[-*•–]|[•‣◦])\s+\S')


def _add_super_parent_chunks(chunks: list[MdChunk], tokenizer, per_page: bool = False) -> list[MdChunk]:
    """Emit one extra wide chunk per top-level container heading.

    For each unique outermost ancestor (the part of section_path before
    the first ' > '), gather every direct subsection-parent chunk that
    sits under it and produce one combined chunk whose text is all
    sibling content stitched together and whose regions[] is the union
    of every sibling's bbox list. This is the level of detail the old
    HTML/markdown pipeline produced naturally and that PDF ingestion
    fragmented — it gives the reranker a high-signal, multi-sentence
    target for category-wide questions ("what are his certifications").

    Sub-chunks emitted by `_split_bullet_chunks` are excluded from the
    fanout — their text already starts with `<section_path>\\n` so they
    are easy to identify, and including them would double-count bullets.

    Groups of size < 2 are skipped: a container with only one child
    already has a subsection-parent chunk that covers the same span.

    chunk_index is renumbered globally so downstream chunk_id stays
    unique. Token count uses the chunker's tokenizer for honest sizing
    even when text concatenation pushes a chunk past the usual target.

    per_page (a presentation): grouped by slide as well - a chapter's title
    heads several slides, and one chunk across them would cite the first.
    """
    from collections import defaultdict

    groups: dict = defaultdict(list)
    for c in chunks:
        if c.kind != 'text' or not c.section_path or ' > ' not in c.section_path:
            continue
        # Sub-chunks created by _split_bullet_chunks start with the
        # section_path heading line; skip them so we only union the
        # subsection-PARENT chunks (which contain the whole bullet list
        # in one block).
        if c.text.startswith(c.section_path + '\n'):
            continue
        top = c.section_path.split(' > ', 1)[0]
        groups[(c.page_no, top) if per_page else top].append(c)

    extras: list[MdChunk] = []
    for key, siblings in groups.items():
        top = key[1] if per_page else key
        if len(siblings) < 2:
            continue
        # each subsection's own heading where it starts: a chunk's text never holds its heading, and stitched without
        # them the subsections ran together - Finastra's SWIFT guide had "MT110 - Advice of Cheques"'s text read as the
        # MT 202 table's before it, and an answer said "MT202 is used to notify ... cheques" (2026-10-29)
        parts, last = [top], None
        for s in siblings:
            head = s.section_path.split(' > ')[-1]
            parts.append(s.text if head == last else f'{head}\n{s.text}')
            last = head
        combined_text = '\n\n'.join(parts)
        combined_regions: list[dict] = []
        for s in siblings:
            for r in (s.regions or []):
                combined_regions.append(r)
        if not combined_regions:
            continue
        first_region = combined_regions[0]
        extras.append(MdChunk(
            doc_path=siblings[0].doc_path,
            chunk_index=0,
            section_path=top,
            text=combined_text,
            token_count=tokenizer.count_tokens(combined_text),
            page_no=first_region.get('page_no'),
            bbox=first_region.get('bbox'),
            regions=combined_regions,
            section_level=siblings[0].section_level,
            kind='text',
            caption_for=None,
        ))

    out = chunks + extras
    for i, c in enumerate(out):
        c.chunk_index = i
    return out


_SECTION_NUM_RE = re.compile(r'^\s*(\d+(?:\.\d+)*)\.?\s+\S')


def _section_depth(text: str) -> int | None:
    """Depth implied by a leading section number: '3.' -> 1, '2.1' -> 2.

    None when the heading isn't numbered. Generic: numbered sections are a
    convention of reports, standards and manuals, not of any one corpus.
    """
    m = _SECTION_NUM_RE.match(text or '')
    return len(m.group(1).split('.')) if m else None


def _region_words(item, doc) -> dict | None:
    """What stands in an item's box, kept with the passage's region so that a citation can be narrowed to the box a
    sentence rests on where the page has no text to find it in (a scanned PDF, read by OCR: the whole passage's boxes
    were painted for each of 19 citations - Cortex's register #764): {'text': the item's own text}, and for a table
    {'cells': [(page, x0, y0, x1, y1, text), ...]}, each cell's box in the page's PDF space (origin bottom-left), as
    the regions' boxes are. None for an item with nothing to say.
    A chunk's items (`meta.doc_items`) are bare since docling-core 2.109 - label, place and reference, no text and no
    table: the item itself is read from the document by its reference. Before, every box of every PDF was stored
    without its words (measured 2026-12-29 on a CV: 1 of 135 items answered, 0 of 105 passages had words; Cortex
    register #937)."""
    if not hasattr(item, 'text') and getattr(item, 'data', None) is None:
        try:
            item = item.get_ref().resolve(doc)
        except Exception:  # noqa: BLE001 - an item the document does not hold has nothing to say
            return None
    data = getattr(item, 'data', None)
    cells = getattr(data, 'table_cells', None)
    if cells is not None:
        prov = next(iter(getattr(item, 'prov', None) or []), None)
        size = getattr(doc.pages.get(getattr(prov, 'page_no', None)), 'size', None)
        out = []
        seen = set()
        for c in cells:
            text = ' '.join((c.text or '').split())
            if not text or c.bbox is None or size is None or id(c) in seen:
                continue
            seen.add(id(c))
            b = c.bbox.to_bottom_left_origin(size.height)
            out.append((int(prov.page_no), round(float(b.l), 1), round(float(b.b), 1), round(float(b.r), 1), round(float(b.t), 1), text))
        return {'cells': out} if out else None
    text = ' '.join((getattr(item, 'text', '') or '').split())
    return {'text': text} if text else None


def _cells_in_table_regions(doc, chunks: list[MdChunk]) -> None:
    """A region that is a table's box gets the table's cells ('cells': [x0, y0, x1, y1, text]) when it has none. The
    passages made from a slide's boxes (_slide_passage: every landscape PDF is read as slides) carry a table as one
    line of text with one box, so a scanned card's citations still painted its whole table (Cortex's register #764,
    2026-12-02: 18 citations of "Cartão Argumentário_Descoberto Bancário Autorizado", one box each, all the same)."""
    tables: dict[int, list[tuple[tuple[float, ...], list]]] = {}
    for table in getattr(doc, 'tables', None) or []:
        words = _region_words(table, doc)
        for p in getattr(table, 'prov', None) or []:
            if words and p.bbox is not None:
                tables.setdefault(int(p.page_no), []).append(
                    (tuple(float(v) for v in p.bbox.as_tuple()), [list(c[1:]) for c in words['cells'] if c[0] == int(p.page_no)]))
    for chunk in chunks:
        for region in chunk.regions or []:
            box = region.get('bbox')
            if region.get('cells') or not box or len(box) != 4:
                continue
            for tbox, cells in tables.get(int(region.get('page_no') or 0), []):
                if cells and all(abs(float(a) - b) <= 1.0 for a, b in zip(box, tbox)):
                    region['cells'] = cells
                    break


def _first_prov(item) -> tuple[int | None, list[float] | None]:
    """An item's first page and box (PDF space), or (None, None)."""
    for p in (getattr(item, 'prov', None) or []):
        page, bb = getattr(p, 'page_no', None), getattr(p, 'bbox', None)
        if page is None:
            continue
        try:
            return int(page), ([float(v) for v in bb.as_tuple()] if bb is not None else None)
        except Exception:  # noqa: BLE001 — a malformed box must not drop the item
            return int(page), None
    return None, None


def _plain_heading(text: str | None) -> str:
    """A slide heading without the symbol-font glyphs (U+F000-U+F0FF, a bullet or a tick drawn by Wingdings) that
    decks put before it: blank downstream, they read as noise in a section path."""
    return ''.join(c for c in (text or '') if not 0xF000 <= ord(c) <= 0xF0FF).strip()


RUNNING_TOP = 0.08        # a running header sits in the page's top 8% (SP0222's: 0.042; its real headings 0.11 and lower)


def _drop_running_headers(doc) -> int:
    """A document's title repeated at the top of its pages, which Docling reads as a section heading: made furniture
    there (as a page header), so the chunker and the heading rebuild skip it. Measured 2026-10-17 on SP0222: "Constituição e
    Mobilização de Depósito a Prazo" headed 44 of 53 pages at 0.042 of the height, and each one replaced the real heading
    of the text after it ("INDÍCE > ..." labels); the template's real headings, repeated 20 times, sit at 0.11 or lower.
    A text counts when it is in the top band on at least 5 pages and a quarter of them; its other occurrences (the
    cover's title) stay. Returns how many headings were dropped."""
    from docling_core.types.doc import ContentLayer
    heights = {k: getattr(getattr(v, 'size', None), 'height', None) for k, v in (getattr(doc, 'pages', None) or {}).items()}
    tops: dict[str, list] = {}
    for item, _ in doc.iterate_items():
        label = str(getattr(item, 'label', '')).lower()
        text = (getattr(item, 'text', '') or '').strip()
        if not text or not ('header' in label or 'title' in label):
            continue
        p = next(iter(getattr(item, 'prov', None) or []), None)
        h = heights.get(getattr(p, 'page_no', None)) if p is not None else None
        if not h or getattr(p, 'bbox', None) is None:
            continue
        b = p.bbox
        top = b.t if str(getattr(b.coord_origin, 'value', b.coord_origin)).upper().startswith('BOTTOM') else h - b.t
        if (h - top) / h <= RUNNING_TOP:
            tops.setdefault(text, []).append((p.page_no, item))
    n = 0
    for text, seen in tops.items():
        pages = {pg for pg, _ in seen}
        if len(pages) >= 5 and len(pages) >= len(heights) / 4:
            for _, item in seen:
                item.content_layer = ContentLayer.FURNITURE
                n += 1
    if n:
        logger.info('running headers dropped as headings: %d', n)
    return n


def _titles_read_as_page_headers(doc) -> int:
    """A section's title that stands at the top of a page, which Docling reads as that page's header (furniture, so
    the chunker and the heading rebuild never see it): made a section heading again. Measured 2026-12-29 on a CV
    (Cortex register #937): "SELECTED PROJECTS" and "PROFESSIONAL EXPERIENCE" open pages 2 and 5 and were page
    headers, so the passages of pages 2 to 5 sat under the section before them ("SUMMARY > Head of ...").
    Only a page header that (1) is written once in the document - a running header repeats -, (2) is in capitals and
    (3) starts at the left edge of a section heading in capitals of the same document: the document sets its section
    titles that way, and this is one of them. Returns how many were made headings."""
    from docling_core.types.doc import ContentLayer, DocItemLabel, SectionHeaderItem

    texts = getattr(doc, 'texts', None) or []

    def left(item) -> float | None:
        _page, box = _first_prov(item)
        return min(box[0], box[2]) if box else None

    def said(item) -> str:
        return (getattr(item, 'text', '') or '').strip()

    edges = [x for x in (left(i) for i in texts
                         if getattr(i, 'label', None) == DocItemLabel.SECTION_HEADER
                         and getattr(i, 'content_layer', None) != ContentLayer.FURNITURE and said(i).isupper())
             if x is not None]
    if not edges:
        return 0
    headers = [k for k, i in enumerate(texts) if getattr(i, 'label', None) == DocItemLabel.PAGE_HEADER
               and getattr(i, 'content_layer', None) == ContentLayer.FURNITURE]
    times: dict[str, int] = {}
    for k in headers:
        times[said(texts[k])] = times.get(said(texts[k]), 0) + 1
    made = 0
    for k in headers:
        item = texts[k]
        x = left(item)
        if not said(item).isupper() or times[said(item)] != 1 or x is None or not any(abs(x - e) <= 2.0 for e in edges):
            continue
        try:
            texts[k] = SectionHeaderItem(
                self_ref=item.self_ref, parent=item.parent, children=item.children, content_layer=ContentLayer.BODY,
                prov=item.prov, orig=item.orig, text=item.text, level=1,
                formatting=getattr(item, 'formatting', None), hyperlink=getattr(item, 'hyperlink', None))
        except Exception as e:  # noqa: BLE001 - it stays the page's header, as Docling read it
            logger.warning('a page header could not be made a heading: %s', e)
            continue
        made += 1
    if made:
        logger.info('section titles read as page headers, made headings: %d', made)
    return made


SIDEWAYS = 3.0             # a heading's box this many times taller than wide is text written up the page's margin
SIDEWAYS_CHARS = 4         # ... when it has at least this many characters (a one-letter heading is tall too)


def _drop_sideways_headings(doc) -> int:
    """A text written sideways in a page's margin (a form's code up its left edge: "BCTTGCC00330") that Docling reads
    as a section heading: made furniture, so the chunker and the heading rebuild skip it. Docling 2.102.1 did not read
    such text at all; 2.155.0 reads it, as the page's FIRST heading - all capitals and followed by the form's title, so
    the rebuild made it the parent of every section (measured 2026-12-02 on a 6-page form: 27 of its 36 passages under
    "BCTTGCC00330 > ...", and one roll-up of the whole form, 15,588 characters in three passages of 180 regions).
    Sideways: its box at least SIDEWAYS times taller than wide, with SIDEWAYS_CHARS characters or more. Returns how
    many headings were dropped."""
    from docling_core.types.doc import ContentLayer
    n = 0
    for item, _ in doc.iterate_items():
        label = str(getattr(item, 'label', '')).lower()
        text = (getattr(item, 'text', '') or '').strip()
        if len(text) < SIDEWAYS_CHARS or not ('header' in label or 'title' in label):
            continue
        p = next(iter(getattr(item, 'prov', None) or []), None)
        b = getattr(p, 'bbox', None) if p is not None else None
        if b is None:
            continue
        width, height = abs(b.r - b.l), abs(b.t - b.b)
        if width > 0 and height >= SIDEWAYS * width:
            item.content_layer = ContentLayer.FURNITURE
            n += 1
    if n:
        logger.info('sideways headings dropped as headings: %d', n)
    return n


HEADER_WORDS = 4           # a column name is short: "Field Description", "Product Version"


def _header_like(cells: list) -> bool:
    """A first row that names columns: every cell filled, none a number ("1.", "1.1", "24"), none longer than a few
    words ("Identify from clearing file ..." is a value)."""
    for c in cells:
        text = (c.text or '').strip()
        if not text or len(text.split()) > HEADER_WORDS:
            return False
        if text.replace('.', '').replace(',', '').replace(' ', '').isdigit():
            return False
    return True


def _name_table_columns(doc) -> int:
    """Tables Docling left without a header row are written by the triplet serializer with their column NUMBERS as
    names ("1100, 1 = Authorization Request"), so a passage loses what each value is. Measured 2026-10-29 on Finastra's
    ISO 8583 guide: 18 of 84 tables had no header; the reranker scored the MTI rows written that way well below the
    same rows with their names. Two repairs, in document order:
      - the first row names the columns ("MTI | Meaning | Usage", "Field Name | Field Description"): marked as header;
      - the first row is data and the table before it, on this page or the one before, has the same columns and a
        header that itself names columns: a continuation cut by the page break ("1120 | Authorization Advice | ..."),
        which gets that header (not a data row Docling took for a header: "P15 | Settlement Date | 6 | ...").
    Contents lists ("1. | Introduction | 5") stay as they are. Returns how many tables were repaired."""
    from docling_core.types.doc import TableCell
    n = 0
    prev = None
    for table in getattr(doc, 'tables', None) or []:
        data = table.data
        cells = data.table_cells
        page = next(iter(table.prov or []), None)
        page = getattr(page, 'page_no', None)
        if data.num_cols > 1 and data.num_rows > 0 and not any(c.column_header for c in cells):
            first = [c for c in cells if c.start_row_offset_idx == 0]
            if len(first) == data.num_cols and _header_like(first):
                for c in first:
                    c.column_header = True
                n += 1
            elif prev is not None and prev[0] == data.num_cols and prev[1] and _header_like(prev[1]) \
                    and page is not None and prev[2] is not None and 0 <= page - prev[2] <= 1:
                rows = len({c.start_row_offset_idx for c in prev[1]})
                for c in cells:
                    c.start_row_offset_idx += rows
                    c.end_row_offset_idx += rows
                cells[:0] = [TableCell(text=c.text, column_header=True, start_row_offset_idx=c.start_row_offset_idx,
                                       end_row_offset_idx=c.end_row_offset_idx, start_col_offset_idx=c.start_col_offset_idx,
                                       end_col_offset_idx=c.end_col_offset_idx, row_span=c.row_span, col_span=c.col_span)
                             for c in prev[1]]
                data.num_rows += rows
                n += 1
        header = {}                         # a cell spanning rows or columns sits in several places of the grid
        for row in data.grid:
            if not any(c.column_header for c in row):
                break
            header.update((id(c), c) for c in row)
        prev = (data.num_cols, list(header.values()), page)
    if n:
        logger.info('tables given column names: %d', n)
    return n


def _furniture(doc) -> set[str]:
    """The texts Docling saw as a page's header or footer ("Informação Interna", a slide number). Seen elsewhere as a
    heading or inside a picture, the same text is still the footer, not content."""
    return {(getattr(x, 'text', '') or '').strip() for x in (getattr(doc, 'texts', None) or [])
            if str(getattr(getattr(x, 'content_layer', None), 'value', '')) == 'furniture'}


class _SlideHeadings(dict):
    """page -> its headings in reading order (the first is the slide's title); `aliases`: (page, a heading as Docling
    split it) -> the heading it is part of (_page_headings)."""
    def __init__(self):
        super().__init__()
        self.aliases: dict[tuple[int, str], str] = {}
        self.chapters: set[str] = set()     # first headings opening three slides or more: a chapter's label


def _page_headings(doc) -> _SlideHeadings:
    """A presentation's headings by page (slide), in reading order: the first is the slide's title.
    Docling makes a heading wrapped onto two lines two headings ("Componentes base de suporte às" / "CJs:", the Canais
    2.0 deck's slide 13: the passages under the second never named what they list). Two headings next to each other
    on a slide, nothing between them, the first not ending a sentence, are one heading when they are laid out as one:
    lines of the same height, the second right under the first, from the same left edge (_wrapped). Never the slide's
    title and what follows it (a title and its subtitle are two)."""
    from docling_core.types.doc import DocItemLabel

    furniture = _furniture(doc)
    out = _SlideHeadings()
    prev: tuple[int, int, list[float] | None] | None = None   # the item just before, a heading: (page, index, box)
    for item, _level in doc.iterate_items():
        is_heading = getattr(item, 'label', None) in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE)
        text = _plain_heading(getattr(item, 'text', '')) if is_heading else ''
        page, _bb = _first_prov(item)
        if not (is_heading and text and page is not None and text not in furniture):
            prev = None
            continue
        heads = out.setdefault(page, [])
        if (prev and prev[0] == page and prev[1] >= 1 and not heads[prev[1]].endswith(('.', '!', '?', ':', ';'))
                and _wrapped(prev[2], _bb)):
            merged = f"{heads[prev[1]]} {text}"
            for (pg, frag), whole in list(out.aliases.items()):
                if pg == page and whole == heads[prev[1]]:
                    out.aliases[(pg, frag)] = merged
            out.aliases.setdefault((page, heads[prev[1]]), merged)
            out.aliases[(page, text)] = merged
            heads[prev[1]] = merged
            prev = (page, prev[1], _bb)
            continue
        heads.append(text)
        prev = (page, len(heads) - 1, _bb)
    # chapter labels: a first heading that opens three slides or more is the chapter's, not a slide's title
    firsts = [h[0] for h in out.values() if h]
    out.chapters = {t for t in set(firsts) if firsts.count(t) >= 3}
    return out


def _wrapped(first: list[float] | None, second: list[float] | None) -> bool:
    """Two lines of one heading: the same height (within a fifth), the second starting no more than 0.8 of a line
    below the first (the Canais 2.0 deck's slide 13: 0.61), both from the same left edge (within a line's height). Boxes are [x0, y0, x1, y1], PDF space
    (y up)."""
    if not first or not second:
        return False
    h1, h2 = first[3] - first[1], second[3] - second[1]
    if h1 <= 0 or h2 <= 0 or abs(h1 - h2) > 0.2 * max(h1, h2):
        return False
    gap = first[1] - second[3]                       # the first's bottom to the second's top
    return -0.2 * h1 <= gap <= 0.8 * h1 and abs(first[0] - second[0]) <= h1


def _slide_chain(page_headings: dict[int, list[str]], page: int | None, heading: str | None) -> list[str]:
    """A presentation's section path on slide `page`: the slide's title, then `heading` - the one the chunk sits
    under - when it is another heading of the same slide. A heading from an earlier slide is never carried over."""
    heads = (page_headings.get(page) or []) if page is not None else []
    # a chapter's label opening every slide of the chapter ("07. Campos Customizados" over "7.3 Recovery e
    # Documentation", the Squad Model deck, 2026-10-17): the title is the heading after it, and both are the path
    lead = 2 if len(heads) > 1 and heads[0] in getattr(page_headings, 'chapters', set()) else 1
    chain = heads[:lead]
    heading = _plain_heading(heading)
    heading = getattr(page_headings, 'aliases', {}).get((page, heading), heading)     # a part of a wrapped heading
    if heading and heading in heads[lead:]:
        chain.append(heading)
    return chain


def _heading_only_chunks(doc, page_headings: dict[int, list[str]], chunks: list[MdChunk], tokenizer,
                         rel_path: str, slides: bool = True) -> list[MdChunk]:
    """One chunk per slide whose headings no chunk carries: a slide with headings but no chunk (its content an
    image), or a heading no text sits under (a cover's subtitle after its only line). The headings under the slide's
    title (or the title alone, when it is all there is), with their boxes as regions."""
    from docling_core.types.doc import DocItemLabel

    carried: dict[int, set[str]] = {}               # the headings each slide's chunks already name
    for c in chunks:
        carried.setdefault(c.page_no, set()).update((c.section_path or '').split(' > '))
    boxes: dict[tuple[int, str], dict] = {}
    for item, _level in doc.iterate_items():
        if getattr(item, 'label', None) in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
            page, bbox = _first_prov(item)
            if page is not None and bbox is not None:
                # with its words, as every other region (_region_words): a box without them cannot be told from its
                # neighbours when a citation is narrowed to the box its sentence rests on
                said_here = ' '.join((getattr(item, 'text', '') or '').split())
                boxes.setdefault((page, _plain_heading(getattr(item, 'text', ''))),
                                 {'page_no': page, 'bbox': bbox, **({'text': said_here} if said_here else {})})
    out: list[MdChunk] = []
    # what the chunks' TEXT already says (a heading inside a passage's text is searchable already)
    said: dict[int, str] = {}
    for c in chunks:
        said[c.page_no] = said.get(c.page_no, '') + ' ' + (c.text or '')
    for page in sorted(page_headings):
        heads = page_headings[page]
        if not slides:
            # any other PDF: only the headings with NOTHING under them - in no chunk's section path (a heading with
            # content labels that content's passages already) and in no chunk's text: a form's empty field labels.
            # (Every heading not in the text would add an outline passage per page - SP0222: 52, many alike - that
            # competes for answer slots without holding an answer.)
            in_paths = set().union(*carried.values()) if carried else set()
            missing = [h for h in heads if h and h not in in_paths and h not in said.get(page, '')]
        elif page in carried:
            missing = [h for h in heads[1:] if h not in carried[page]]
        else:
            missing = heads[1:] or heads[:1]
        if not missing:
            continue
        text = ' > '.join(missing)
        regions = [boxes[(page, h)] for h in missing if (page, h) in boxes] or None
        out.append(MdChunk(
            doc_path=rel_path,
            chunk_index=len(chunks) + len(out),
            section_path=' > '.join(_slide_chain(page_headings, page, None)) or heads[0],
            text=text,
            token_count=tokenizer.count_tokens(text),
            page_no=page,
            bbox=regions[0]['bbox'] if regions else None,
            regions=regions,
            section_level=None,
            kind='text',
            caption_for=None,
        ))
    logger.info('heading-only chunks (%s): %d', 'slides' if slides else 'headings in no passage', len(out))
    return out


def _picture_text_chunks(doc, page_headings: dict[int, list[str]], covered: set[str], tokenizer,
                         rel_path: str, start: int) -> list[MdChunk]:
    """One chunk per picture holding text no chunk has: a diagram's boxes and labels, in reading order, under its
    slide's path, with the picture's box as its region. Docling nests such text as the picture's children, and
    iterate_items (so HybridChunker) never walks into pictures (traverse_pictures=False)."""
    from docling_core.types.doc import DocItemLabel

    furniture = _furniture(doc)
    out: list[MdChunk] = []
    for pic in (getattr(doc, 'pictures', None) or []):
        texts: list[str] = []
        for item, _level in doc.iterate_items(root=pic, traverse_pictures=True):
            if item is pic or getattr(item, 'label', None) == DocItemLabel.PICTURE:
                continue
            ref = getattr(item, 'self_ref', None)
            text = (getattr(item, 'text', '') or '').strip()
            if text and ref not in covered and text not in furniture:
                texts.append(text)
                if ref:
                    covered.add(ref)
        if not texts:
            continue
        page, bbox = _first_prov(pic)
        text = ' '.join(texts)
        out.append(MdChunk(
            doc_path=rel_path,
            chunk_index=start + len(out),
            section_path=' > '.join(_slide_chain(page_headings, page, None)) or '(root)',
            text=text,
            token_count=tokenizer.count_tokens(text),
            page_no=page,
            bbox=bbox,
            regions=[{'page_no': page, 'bbox': bbox, 'text': ' '.join(text.split())}] if (page and bbox) else None,   # the words read inside it
            section_level=None,
            kind='text',
            caption_for=None,
        ))
    logger.info('picture text chunks: %d', len(out))
    return out


class _Ancestry(dict):
    """_build_heading_hierarchy's result. As a dict: heading text -> the ancestors of its LAST occurrence (the old
    view). `by_ref`: each heading OCCURRENCE (its item's self_ref) -> its own ancestors, and `order`: every item's
    self_ref -> its position in reading order. A text repeats across sections in procedure manuals ("#1 - Contacto do
    Cliente" under B and under D, "Inputs e fonte" twenty times in SP0222): keyed by text, every occurrence took the
    last one's ancestry (measured 2026-10-17: B.1's passage labelled "D - Mobilização ... > #1 - Contacto do Cliente")."""

    def __init__(self) -> None:
        super().__init__()
        self.by_ref: dict[str, list[str]] = {}
        self.order: dict[str, int] = {}
        self.heads: dict[str, list[tuple[int, str]]] = {}   # text -> [(position, self_ref)] of its occurrences

    def at(self, heading: str | None, ref: str | None) -> list[str] | None:
        """The ancestors of `heading` where the item `ref` is: its nearest occurrence at or before it (the heading
        that item is under); without a position, the text's (the last occurrence's). None: not a known heading."""
        if not heading or heading not in self:
            return None
        pos = self.order.get(ref) if ref else None
        if pos is not None:
            before = [r for p, r in self.heads.get(heading, []) if p <= pos]
            if before:
                return self.by_ref.get(before[-1], self[heading])
        return self[heading]


def _heading_type(doc, lines: dict) -> dict[str, tuple[str, float]]:
    """The type each heading is set in - {the heading item's self_ref: (font, size)} - read from the page's own text
    lines (page_geometry.page_type): the line that covers most of the heading's box. A heading with no such line (a
    scanned page) is left out."""
    out: dict[str, tuple[str, float]] = {}
    for item, _depth in doc.iterate_items():
        label = str(getattr(item, 'label', '')).lower()
        ref = getattr(item, 'self_ref', None)
        if not ref or not ('header' in label or 'title' in label):
            continue
        page, box = _first_prov(item)
        height = getattr(getattr((getattr(doc, 'pages', None) or {}).get(page), 'size', None), 'height', None)
        if page is None or box is None or not height:
            continue
        left, right = min(box[0], box[2]), max(box[0], box[2])
        top, bottom = height - max(box[1], box[3]), height - min(box[1], box[3])      # y down, as the lines'
        best = None
        for l, t, r, b, font, size in lines.get(int(page), []):
            if not (top - 1.0 <= (t + b) / 2 <= bottom + 1.0) or size <= 0:
                continue
            shared = min(right, r) - max(left, l)
            if shared > 0 and (best is None or shared > best[0]):
                best = (shared, font.split('+')[-1].lstrip('/'), round(size, 1))
        if best:
            out[ref] = (best[1], best[2])
    return out


def _stronger_type(a: tuple[str, float], b: tuple[str, float]) -> bool:
    """Type `a` is set above type `b`: larger by more than half a point, or of that size and heavier."""
    def weight(font: str) -> float:
        name = font.lower()
        for word, w in (('black', 4.0), ('heavy', 4.0), ('semibold', 2.5), ('demibold', 2.5), ('demi', 2.5),
                        ('bold', 3.0), ('medium', 2.0), ('light', 0.5), ('thin', 0.5)):
            if word in name:
                return w
        return 1.0
    if abs(a[1] - b[1]) > 0.5:
        return a[1] > b[1]
    return weight(a[0]) > weight(b[0])


def _build_heading_hierarchy(doc, types: dict[str, tuple[str, float]] | None = None) -> _Ancestry:
    """Reconstruct heading ancestry from positional cues.

    Docling's PDF backend assigns the same `level` to every section_header
    in CV-style documents, so the chunker can't tell that
    "AI, Machine Learning, Data" is a child of "Certifications". This
    walks the doc body once and treats two patterns as ancestry signals:

    1. **Containers.** A heading whose IMMEDIATELY-following body item
       is also a heading has no content of its own and is therefore a
       parent of that next heading (and likely of further siblings
       until the section ends).
    2. **All-uppercase section markers.** ALL-CAPS headings (e.g.
       "EDUCATION", "CERTIFICATIONS") are treated as top-level section
       boundaries — they reset the container stack so that the next
       set of containers belongs to the new section, not the previous
       one.

    A container's "range" extends from its own position to the next
    container OR the next all-uppercase heading (whichever comes
    first). Every heading inside that range is treated as a descendant
    of the container.

    Returns: { heading_text → [ancestor1_text, ancestor2_text, ...] }
    ordered outermost-first. Self is NEVER included.

    Note: deep nesting where a container's child is itself a container
    of further siblings (e.g. EDUCATION > ISCTE > {Postgraduate,
    Coimbra}) is approximate — without true level info we'll sometimes
    attach a sibling as a deeper child. That's still a strict
    improvement over docling's flat single-heading output for the
    queries that actually matter (cert + role lookups).
    """
    items = []
    rows: list[tuple] = []                      # (page, top, bottom) of each item, y up
    refs: list[str | None] = []
    labels: list[str] = []
    for item, _depth in doc.iterate_items():
        label = str(getattr(item, 'label', ''))
        labels.append(label.lower())
        is_h = 'header' in label.lower() or 'title' in label.lower()
        text = (getattr(item, 'text', '') or '').strip()
        refs.append(getattr(item, 'self_ref', None))
        # Geometry (page, y_top), for the two-column fallback below. y is
        # bottom-left origin, so a LARGER y_top is HIGHER on the page.
        page = y_top = y_bottom = None
        for p in (getattr(item, 'prov', None) or []):
            bb = getattr(p, 'bbox', None)
            pg = getattr(p, 'page_no', None)
            if bb is not None and pg is not None:
                try:
                    page, y_top, y_bottom = int(pg), float(bb.as_tuple()[3]), float(bb.as_tuple()[1])
                except Exception:
                    pass
                break
        items.append((is_h, text, page, y_top))
        rows.append((page, y_top, y_bottom))

    # Containers: heading positions whose next item is also a heading.
    container_positions = set()
    for i, (is_h, _t, _pg, _yt) in enumerate(items):
        if is_h and i + 1 < len(items) and items[i + 1][0]:
            container_positions.add(i)

    # ... and, with the type each heading is set in (`types`, _heading_type), a heading set ABOVE the next one - larger
    # or heavier - with nothing between them but what stands on its own line: a company's title, its dates at the
    # right end of the line, then the role's title (a CV, Cortex register #937, 2026-12-29: "Banco CTT · Portugal" in
    # bold 12.3 pt, "2026 - Present", "Head of AI Development" in medium 11.1 pt - no company was its roles' parent,
    # and every role sat under whatever came before). The type is the PDF's own; a heading's box is too coarse (two
    # rules by box height broke bank forms and an architecture guideline the same day). A form's label with its value
    # beside it and the next label under it is no parent: the two labels are set alike.
    by_type: set[int] = set()

    def _on_its_line(i: int, j: int) -> bool:
        (pg, top, bottom), (opg, otop, obottom) = rows[i], rows[j]
        if None in (pg, top, bottom, opg, otop, obottom) or pg != opg:
            return False
        top, bottom, otop, obottom = max(top, bottom), min(top, bottom), max(otop, obottom), min(otop, obottom)
        return min(top, otop) - max(bottom, obottom) >= 0.5 * min(top - bottom, otop - obottom) > 0

    def _type(i: int):
        return (types or {}).get(refs[i]) if refs[i] else None

    for i, (is_h, _t, _pg, _yt) in enumerate(items):
        if not types or not is_h or i in container_positions or not _type(i):
            continue
        j = i + 1
        while j < len(items) and not items[j][0] and _on_its_line(i, j):
            j += 1
        if j > i + 1 and j < len(items) and items[j][0] and _type(j) and _stronger_type(_type(i), _type(j)):
            container_positions.add(i)
            by_type.add(i)

    # Pre-compute each container's range end: the next heading that is either
    # another container, an all-uppercase section marker, or a SIBLING by
    # section numbering.
    def _range_end(i: int) -> int:
        own = _section_depth(items[i][1])
        for j in range(i + 1, len(items)):
            is_h, text = items[j][0], items[j][1]
            if not is_h:
                continue
            if j in container_positions or text.isupper():
                return j
            # (a parent found by its type ends where a heading set like it, or above it, begins: its sibling)
            if i in by_type and _type(j) and not _stronger_type(_type(i), _type(j)):
                return j
            # A heading numbered at the same depth (or shallower) is a sibling,
            # not a child, so the container's range stops here. Without this, a
            # document with no ALL-CAPS markers has nothing to close a range:
            # measured on a 10-page report, "2. Environment Analysis" swallowed
            # "3. Experimental Setup" and all of its subsections. Verified to
            # change nothing on the CV or on three bulas (they use ALL-CAPS, so
            # the caps rule closes ranges first).
            other = _section_depth(text)
            if own is not None and other is not None and other <= own:
                return j
        return len(items)

    container_range = {i: _range_end(i) for i in container_positions}

    # For every heading, gather ancestor containers whose range covers
    # it, ordered by position (outermost-first).
    out = _Ancestry()
    for i, ref in enumerate(refs):
        if ref:
            out.order[ref] = i
    for i, (is_h, text, _pg, _yt) in enumerate(items):
        if not is_h or not text:
            continue
        ancestors: list[str] = []
        for c_pos in sorted(container_positions):
            if c_pos >= i:
                break
            if c_pos < i < container_range[c_pos]:
                ancestors.append(items[c_pos][1])
        # Drop accidental self-reference (a container heading would
        # otherwise see itself as its own ancestor through any outer
        # container that wraps it — that's fine, but exclude its own
        # text just in case of a repeated label).
        ancestors = [a for a in ancestors if a != text]
        out[text] = ancestors
        if refs[i]:
            out.by_ref[refs[i]] = ancestors
            out.heads.setdefault(text, []).append((i, refs[i]))

    # ── Two-column geometric fallback ─────────────────────────────────
    # Reading order breaks on multi-column pages: Docling emits the LEFT column
    # top-to-bottom, hits the next full-width ALL-CAPS section, and only THEN
    # emits the RIGHT column's subsection — which therefore appears AFTER that
    # section in reading order and loses its parent via the range logic above.
    # Measured on the CV: "Architecture, Cloud, Engineering" (right column, under
    # CERTIFICATIONS) came out with NO ancestor because "SELECTED ACHIEVEMENTS"
    # (a later, lower section) was emitted between the columns.
    #
    # Fix by GEOMETRY, which reading order can't see: a subsection with no parent
    # is assigned to the nearest ALL-CAPS section that sits physically ABOVE it
    # (earlier page, or same page with a higher y_top). Only fills EMPTY ancestry,
    # so it can never disturb a heading the range logic already resolved.
    # (a heading followed by the document's index is the index's own title - "INDÍCE" - not a section: measured
    # 2026-10-17 on SP0222, with its running headers gone it became the parent of 114 passages through this fallback)
    caps = [(t, pg, yt) for k, (h, t, pg, yt) in enumerate(items)
            if h and t and t.isupper() and any(c.isalpha() for c in t)
            and pg is not None and yt is not None
            and not (k + 1 < len(labels) and 'document_index' in labels[k + 1])]
    for k, (is_h, text, pg, yt) in enumerate(items):
        if not is_h or not text or (out.by_ref.get(refs[k]) if refs[k] else out.get(text)) or pg is None or yt is None:
            continue
        if text.isupper():          # a top-level section has no parent
            continue
        best = None                 # (distance, section_text)
        for (st, spg, syt) in caps:
            if st == text:
                continue
            above = spg < pg or (spg == pg and syt >= yt)
            if not above:
                continue
            dist = (pg - spg) * 100000 + (syt - yt if spg == pg else 0)
            if best is None or dist < best[0]:
                best = (dist, st)
        if best:
            out[text] = [best[1]]
            if refs[k]:
                out.by_ref[refs[k]] = [best[1]]
    # A heading under a parent found by its type is also under what that parent is under ("PROFESSIONAL EXPERIENCE >
    # Banco CTT · Portugal > Head of AI Development"): the parent's own ancestry came only now, from the fallback.
    for i, (is_h, text, _pg, _yt) in enumerate(items):
        if not is_h or not text or not refs[i]:
            continue
        inside = [c for c in sorted(by_type) if c < i < container_range[c] and items[c][1] != text]
        if not inside:
            continue
        above = (out.by_ref.get(refs[inside[0]]) if refs[inside[0]] else None) or []
        mine = out.by_ref.get(refs[i]) or []
        more = [a for a in above if a not in mine and a != text]
        if more:
            out[text] = more + mine
            out.by_ref[refs[i]] = more + mine
    return out


def _split_bullet_chunks(chunks: list[MdChunk], tokenizer, doc=None,
                         heading_ancestors: dict[str, list[str]] | None = None,
                         rel_path: str = '',
                         slide_headings: dict[int, list[str]] | None = None) -> list[MdChunk]:
    """Keep every parent chunk (whole list — rich retrieval signal) and ADD one
    sub-chunk per bullet (single-region, precise highlight target).

    Both granularities coexist and the model picks at runtime: cite the parent to
    highlight a whole category, cite the sub-chunk to highlight one line.

    **Bullets come from Docling's document model, not from re-splitting the
    chunker's text.** Measured on the CV: the tree yields 45 LIST_ITEMs, all 45
    with their own bbox, and they are a strict SUPERSET of what line-matching
    found (34 shared, 11 extra, 0 missed). The old approach only split when line
    count equalled region count and bailed otherwise — "rather than guess which
    bullet goes with which region" — so 11 bullets stayed lumped and
    uncitable. The model already knows; there is nothing to guess.

    What Docling does NOT give (verified four ways) is ancestry: every list item
    sits at level 2, its parents are an unnamed `list` group and `unspecified`,
    and all 37 section_headers have zero children. So the section path still
    comes from the heading-hierarchy rebuild, tracked here in document order.

    The section_path is prepended to each sub-chunk's text: without it a bare
    "- Machine Learning (Stanford University)" reranks poorly for a query like
    "certifications and qualifications".

    `slide_headings` (a presentation, scan_pdf's `slides`): a bullet's path is
    its own slide's (_slide_chain), and the heading region joins it only when
    that heading is on the bullet's slide.
    """
    out: list[MdChunk] = list(chunks)          # every parent survives, untouched
    if doc is None:
        for i, c in enumerate(out):
            c.chunk_index = i
        return out

    from docling_core.types.doc import DocItemLabel

    ancestors = heading_ancestors or {}
    current: str | None = None
    current_ref: str | None = None
    current_heading_region: dict | None = None   # geometry of `current`'s heading
    n_bullets = 0

    for item, _level in doc.iterate_items():
        label = getattr(item, 'label', None)
        text = (getattr(item, 'text', '') or '').strip()

        # Track the most recent heading in document order. The tree is flat, so
        # position is the only signal for which section a bullet belongs to.
        # Also capture the heading's OWN bbox so a citation whose sentence is
        # about the SECTION (not a bullet) can highlight the title — see the
        # `role:heading` region prepended to each sub-chunk below.
        if label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
            if text:
                current = text
                current_ref = getattr(item, 'self_ref', None)   # this occurrence (a text repeats across sections)
                current_heading_region = None
                for p in (getattr(item, 'prov', None) or []):
                    page = getattr(p, 'page_no', None)
                    bb = getattr(p, 'bbox', None)
                    if page is None or bb is None:
                        continue
                    try:
                        current_heading_region = {
                            'page_no': int(page),
                            'bbox': [float(v) for v in bb.as_tuple()],
                            'role': 'heading',
                            'text': ' '.join(text.split()),
                        }
                        break
                    except Exception:
                        current_heading_region = None
            continue

        if label != DocItemLabel.LIST_ITEM or not text:
            continue

        regions = []
        for p in (getattr(item, 'prov', None) or []):
            page = getattr(p, 'page_no', None)
            bb = getattr(p, 'bbox', None)
            if page is None or bb is None:
                continue
            try:
                regions.append({'page_no': int(page),
                                'bbox': [float(v) for v in bb.as_tuple()],
                                'text': ' '.join(text.split())})   # what stands in the box (_region_words)
            except Exception:
                continue
        if not regions:
            # No geometry means no highlight target, which is the entire point
            # of a sub-chunk. The parent still carries the text.
            continue

        heading_region = current_heading_region
        if slide_headings is not None:
            chain = _slide_chain(slide_headings, regions[0]['page_no'], current)
            if not (heading_region and heading_region['page_no'] == regions[0]['page_no'] and chain
                    and chain[-1] == getattr(slide_headings, 'aliases', {}).get(
                        (regions[0]['page_no'], _plain_heading(current)), _plain_heading(current))):
                heading_region = None
        else:
            found = ancestors.at(current, current_ref) if isinstance(ancestors, _Ancestry) else ancestors.get(current)
            chain = ((found or []) + [current]) if current else []
        section_path = ' > '.join(chain) or '(root)'

        ctx_text = f'{section_path}\n- {text}' if section_path != '(root)' else f'- {text}'
        # When the text carries the `section_path\n` breadcrumb as its first
        # line, prepend the section heading's region so line[0]=breadcrumb pairs
        # with region[0]=heading and line[1]=bullet pairs with region[1]=bullet.
        # match_regions() surfaces the heading region ONLY for a citing sentence
        # about the section (never on a plain click), so normal cert clicks are
        # unchanged. page_no/bbox stay on the BULLET (the chunk's primary target).
        bullet_page, bullet_bbox = regions[0]['page_no'], regions[0]['bbox']
        if heading_region and section_path != '(root)':
            regions = [dict(heading_region)] + regions
        out.append(MdChunk(
            doc_path=rel_path or (chunks[0].doc_path if chunks else ''),
            chunk_index=0,                      # renumbered below
            section_path=section_path,
            text=ctx_text,
            token_count=tokenizer.count_tokens(ctx_text),
            page_no=bullet_page,
            bbox=bullet_bbox,
            regions=regions,
            section_level=len(chain) or None,
            kind='text',
            caption_for=None,
        ))
        n_bullets += 1

    logger.info('bullet sub-chunks from the document model: %d', n_bullets)
    for i, c in enumerate(out):
        c.chunk_index = i
    return out


# ── Caption manifest helpers ─────────────────────────────────────────


def _safe_progress(writer: Callable[[dict], None] | None, payload: dict) -> None:
    if writer is None:
        return
    try:
        writer(payload)
    except Exception:
        logger.exception('progress_writer raised; ignoring')


# ── Caption/vision pass: intentionally not ported ─────────────────────
# noted gated its picture/table captioning behind ENABLE_DOC_DESCRIPTIONS,
# which was OFF for the CV corpus, so the 69 live chunks never carried
# LLM captions. The CV is prose + bullets with no figures or tables worth
# describing, so the vision path would only add a model dependency for a
# code path that produces nothing. These two stubs keep the chunk loop's
# call sites intact.
def _build_caption_manifest(doc, rel_path, progress_writer=None) -> dict[str, dict[str, Any]]:
    return {}


def _resolve_chunk_caption(doc_items: list,
                           manifest: dict[str, dict[str, Any]]) -> tuple[str, None, None]:
    return 'text', None, None
