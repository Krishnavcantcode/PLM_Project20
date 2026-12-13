// Renders report blocks (JSON) into a Word file following the course's Part E formatting rules.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  WidthType, ShadingType, PageBreak, Footer, PageNumber, NumberFormat, LevelFormat, HeadingLevel,
  BorderStyle, TabStopType, TabStopPosition, SectionType,
} = require("docx");

const [, , inJson, outDocx] = process.argv;
const spec = JSON.parse(fs.readFileSync(inJson, "utf8"));
const FONT = "Times New Roman";
const BODY = 24; // 12 pt
const LINE = 360; // 1.5 spacing
const TEXT_W = 9026; // A4 width 11906 - 2 x 1440

function runs(text, base = {}) {
  // **bold** and *italic* inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: BODY, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: BODY, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size: BODY, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: BODY, ...base }));
  return out;
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(b) {
  const n = b.headers.length;
  const widths = b.widths ? b.widths.map((w) => Math.round((w / b.widths.reduce((a, c) => a + c, 0)) * TEXT_W)) :
    Array(n).fill(Math.floor(TEXT_W / n));
  const diff = TEXT_W - widths.reduce((a, c) => a + c, 0);
  widths[widths.length - 1] += diff;
  const cell = (text, i, head, hl) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { fill: "D9E2F3", type: ShadingType.CLEAR } : (hl ? { fill: "FFF2CC", type: ShadingType.CLEAR } : undefined),
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ spacing: { line: 260, before: 0, after: 0 }, children: runs(String(text), { size: 20, bold: head || undefined }) })],
  });
  const rows = [new TableRow({ tableHeader: true, children: b.headers.map((h, i) => cell(h, i, true)) })];
  b.rows.forEach((r, ri) => rows.push(new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, (b.highlight || []).includes(ri))) })));
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths, rows });
}

function caption(text) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 200, line: 276 }, keepNext: false,
    children: runs(text, { size: 22, bold: false }) });
}

function render(blocks) {
  const out = [];
  for (const b of blocks) {
    switch (b.t) {
      case "h1":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: b.nobreak ? false : true,
          alignment: b.center ? AlignmentType.CENTER : AlignmentType.LEFT, children: [new TextRun({ text: b.text, font: FONT })] }));
        break;
      case "h2":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text, font: FONT })] }));
        break;
      case "h3":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: b.text, font: FONT })] }));
        break;
      case "p":
        out.push(new Paragraph({ alignment: b.center ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
          spacing: { line: LINE, after: 120 }, children: runs(b.text, b.size ? { size: b.size } : {}) }));
        break;
      case "blank":
        out.push(new Paragraph({ spacing: { line: LINE, after: b.after || 0 }, children: [] }));
        break;
      case "bl":
        for (const it of b.items) out.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED,
          spacing: { line: LINE, after: 40 }, children: runs(it) }));
        break;
      case "nl":
        for (const it of b.items) out.push(new Paragraph({ numbering: { reference: b.ref || "num", level: 0 }, alignment: AlignmentType.JUSTIFIED,
          spacing: { line: LINE, after: 40 }, children: runs(it) }));
        break;
      case "eq":
        out.push(new Paragraph({ spacing: { line: LINE, before: 60, after: 60 },
          tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
          children: [new TextRun({ text: "\t" + b.text, font: "Cambria Math", size: BODY, italics: false }),
                     new TextRun({ text: `\t(${b.n})`, font: FONT, size: BODY })] }));
        break;
      case "code":
        for (const line of b.lines) out.push(new Paragraph({ spacing: { line: 240, after: 0 }, shading: { fill: "F2F2F2", type: ShadingType.CLEAR },
          children: [new TextRun({ text: line || " ", font: "Courier New", size: 18 })] }));
        out.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
        break;
      case "tbl":
        out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80, line: 276 },
          children: runs(b.caption, { size: 22, bold: true }) }));
        out.push(table(b));
        out.push(new Paragraph({ spacing: { after: 160 }, children: [] }));
        break;
      case "fig": {
        const img = fs.readFileSync(b.path);
        const w = Math.round((b.w || 6.0) * 96);
        const dims = b.dims; // [px w, px h]
        const h = Math.round(w * dims[1] / dims[0]);
        out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
          children: [new ImageRun({ type: "png", data: img, transformation: { width: w, height: h },
            altText: { title: b.caption, description: b.caption, name: path.basename(b.path) } })] }));
        out.push(caption(b.caption));
        break;
      }
      case "pb":
        out.push(new Paragraph({ children: [new PageBreak()] }));
        break;
      case "toc":
        for (const e of b.entries) out.push(new Paragraph({
          spacing: { line: 300, after: 20 }, indent: { left: e.lvl === 2 ? 400 : 0 },
          tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX, leader: "dot" }],
          children: [new TextRun({ text: e.text, font: FONT, size: 22, bold: e.lvl === 1 }), new TextRun({ text: "\t" + (e.page || ""), font: FONT, size: 22 })] }));
        break;
      default:
        throw new Error("unknown block " + b.t);
    }
  }
  return out;
}

function footer(fmt) {
  return new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
    children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] });
}

const pageProps = (fmt) => ({
  page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, footer: 600 },
          pageNumbers: { start: 1, formatType: fmt } },
});

const doc = new Document({
  creator: "Krishnav Shende", title: spec.title,
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: FONT, color: "000000" }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: FONT, color: "000000" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: FONT, color: "000000" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [
    { properties: { ...pageProps(NumberFormat.LOWER_ROMAN) }, footers: { default: footer() }, children: render(spec.prelim) },
    { properties: { ...pageProps(NumberFormat.DECIMAL), type: SectionType.NEXT_PAGE }, footers: { default: footer() }, children: render(spec.body) },
  ],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outDocx, buf); console.log("wrote", outDocx); });
