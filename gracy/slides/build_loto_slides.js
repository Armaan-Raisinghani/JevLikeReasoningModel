// Builds gracy/slides/JEV_LOTO_OnePage.pptx: one-page LOTO experiment slide.
// Usage: npm install pptxgenjs && node gracy/slides/build_loto_slides.js
// All numbers are taken from gracy/results/*.csv, gracy/logs/*.log.
const pptxgen = require("pptxgenjs");
// Optional: set APPLY_THEME to the path of an apply_theme.js helper to write theme colours into the file.
const path = require("path");
const applyTheme = process.env.APPLY_THEME ? require(process.env.APPLY_THEME).applyTheme : async () => {};
const OUT = path.join(__dirname, "JEV_LOTO_OnePage.pptx");

// Palette taken from generate_plots.py so slides and figures match
const THEME = {
  name: "JEV LOTO",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1D3557",   // navy (text, titles)
    lt1: "FFFFFF",
    dk2: "3D5A80",   // Learned Config A
    lt2: "F1F4F7",
    accent1: "2A9D8F", // Learned LOTO (teal)
    accent2: "E07A5F", // Confidence gate (coral)
    accent3: "8C8C8C", // Fast-only (grey)
    accent4: "3D5A80",
    accent5: "E9C46A",
    accent6: "F4A261",
    hlink: "2A9D8F", folHlink: "3D5A80",
  },
};
const HEX = THEME.colors;
const MUTED = "5B6B7F";
const CORAL_TXT = "B5462B";   // darker coral for text on white
const TEAL_TXT = "1F7A6F";
const AMBER_TXT = "A35A12";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "JEV: Does a learned escalation gate generalise to unseen tasks?";
pres.author = "JEV project team";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.7, fontSize: 34, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.25, w: 8.8, h: 1.3, fontSize: 15, color: "A8DADC", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.5, y: 0.18, w: 7, h: 0.28, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.44, w: 9, h: 0.6, fontSize: 24, bold: true, color: C.text1, fontFace: THEME.headFontFace, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "JEV · Leave-one-task-out (LOTO) gate generalisation", options: { x: 0.5, y: 5.28, w: 6, h: 0.25, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.26, w: 0.5, h: 0.25, fontSize: 9, color: C.accent3, align: "right" },
});

// ---------- helpers ----------
function box(s, x, y, w, h, text, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.07, fill: { color: o.fill || C.background2 }, line: { color: o.line || o.fill || C.background2, width: 1 } });
  if (text !== null && text !== undefined)
    s.addText(text, { x: x + 0.05, y, w: w - 0.1, h, isTextBox: true, margin: 2, fontSize: o.fs || 11, bold: !!o.bold, color: o.color || C.text1, align: o.align || "center", valign: "middle" });
}
function arrow(s, x1, y1, x2, y2, color) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: color || HEX.accent3, width: 1.4, endArrowType: "triangle" } });
}
function seg(s, x1, y1, x2, y2, color) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: color || HEX.accent3, width: 1.4 } });
}
function txt(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, isTextBox: true, margin: 0, fontSize: o.fs || 13, color: o.color || C.text1, bold: !!o.bold, italic: !!o.italic, align: o.align || "left", valign: o.valign || "top", fontFace: o.font, paraSpaceAfter: o.psa || 0 });
}
function bullets(items, fs = 12, color) {
  return items.map((t, i) => {
    const runs = Array.isArray(t) ? t : [{ text: t }];
    return runs.map((r, j) => ({ text: r.text, options: Object.assign({ fontSize: fs, color: color || HEX.dk1 }, r.options || {}, j === 0 ? { bullet: { indent: 12 }, paraSpaceAfter: 5 } : {}, j === runs.length - 1 && i < items.length - 1 ? { breakLine: true } : {}) }));
  }).flat();
}
function content(section, kicker, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}
const hdr = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 10.5, valign: "middle" }, o) });
const cell = (t, o = {}) => ({ text: String(t), options: Object.assign({ fontSize: 10.5, color: HEX.dk1, valign: "middle" }, o) });
const tblOpts = (x, y, w, colW, rowH) => ({ x, y, w, colW, rowH, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fill: { color: HEX.lt1 } });
const pill = (t, kind) => cell(t, { bold: true, align: "center", color: { yes: TEAL_TXT, part: AMBER_TXT, no: CORAL_TXT }[kind] });
const chartText = {
  titleFontSize: 11, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
  legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: MUTED,
};


// ================= ONE-PAGE EXPERIMENT (13.33 x 7.5) =================
pres.addSection({ title: "LOTO experiment" });
const s = pres.addSlide({ sectionTitle: "LOTO experiment" });
s.background = { color: HEX.lt1 };

txt(s, "LOTO EXPERIMENT · JEV", 0.5, 0.2, 6, 0.25, { fs: 11, bold: true, color: HEX.accent1 });
s.addText("Does the learned gate still work on tasks it never trained on?", { x: 0.5, y: 0.42, w: 12.3, h: 0.5, isTextBox: true, margin: 0, fontSize: 24, bold: true, color: HEX.dk1, fontFace: THEME.headFontFace });

// ---------------- Flowchart: the LOTO protocol ----------------
txt(s, "How the experiment works", 0.5, 1.0, 9, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
const fy = 1.4, fh = 0.95, fw = 1.6, fg = 0.18;
const steps = [
  ["Frozen predictions\nQwen3-1.7B + LoRA\nval 750 · test 1,250", HEX.dk1, HEX.lt1, true],
  ["Leave one task out\nA: none · B–E: drop one\nword math always out", HEX.accent1, HEX.lt1, true],
  ["val_temp · 30 / task\nfit temperature T", "FBF1D3", HEX.dk1, false],
  ["val_gate_train · 75 / task\nfit gate on rescue labels", "D9F0EC", HEX.dk1, false],
  ["val_thresh · 45 / task\nchoose τ* (within 3 pts of always-reason)", "F9DED6", HEX.dk1, false],
  ["Test · 250 / task\nleft-out task + word math", HEX.lt2, HEX.dk1, false],
  ["Compare\nvs Config A · vs confidence gate · vs chance", HEX.dk2, HEX.lt1, true],
];
steps.forEach(([t, f, c, b], i) => {
  const x = 0.5 + i * (fw + fg);
  box(s, x, fy, fw, fh, t, { fs: 9, fill: f, color: c, bold: b });
  if (i < steps.length - 1) arrow(s, x + fw, fy + fh / 2, x + fw + fg, fy + fh / 2);
});
// disjoint bracket over the three validation slices
const vx0 = 0.5 + 2 * (fw + fg), vx1 = 0.5 + 4 * (fw + fg) + fw;
txt(s, "disjoint validation slices: no row is used twice", vx0, fy - 0.24, vx1 - vx0, 0.2, { fs: 8.5, bold: true, color: MUTED, align: "center" });
// repeat loop
const lastX = 0.5 + 6 * (fw + fg) + fw / 2, secX = 0.5 + 1 * (fw + fg) + fw / 2, ly = fy + fh + 0.3;
seg(s, lastX, fy + fh, lastX, ly, HEX.accent1);
seg(s, lastX, ly, secX, ly, HEX.accent1);
arrow(s, secX, ly, secX, fy + fh, HEX.accent1);
box(s, 3.7, ly - 0.17, 6.0, 0.34, "Repeat for 5 configurations (A–E) × 5 split seeds (2026–2030) → Welch t-test + test-set CIs", { fs: 9.5, bold: true, fill: HEX.lt1, line: HEX.accent1, color: TEAL_TXT });
txt(s, "Gate: scaled, class-balanced logistic regression on 2,052 fast-pass features (max p, margin, entropy, #options, 2,048-d hidden state), predicting rescue = fast wrong, reasoning right. Control: same protocol on the untuned backbone.", 0.5, ly + 0.28, 12.3, 0.25, { fs: 9, italic: true, color: MUTED });

// ---------------- Row 2 ----------------
const r2 = 3.68;
// hypotheses
txt(s, "Hypotheses → verdict", 0.5, r2, 4, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
const hyp = [
  ["H1", "Left-out seen task", "Science and general knowledge transfer (no difference, p ≥ 0.12); sentiment and inference drop", "Partial", "FCE9D2", AMBER_TXT],
  ["H2", "Held-out word math", "AUC 0.42–0.51 across seeds; no config above chance", "Not supported", "F9DED6", CORAL_TXT],
  ["H3", "Learned > confidence", "Seen tasks: 74.3% at 7.3% escalated vs 74.0% at 17.4%. With word math, confidence wins: 71.2% vs 66.1%", "In-domain only", "FCE9D2", AMBER_TXT],
];
hyp.forEach(([id, name, desc, v, vf, vc], i) => {
  const y = r2 + 0.32 + i * 0.86;
  box(s, 0.5, y, 4.05, 0.78, null, { fill: C.background2 });
  txt(s, id, 0.6, y, 0.42, 0.78, { fs: 13, bold: true, color: TEAL_TXT, valign: "middle", font: THEME.headFontFace });
  txt(s, [{ text: name, options: { bold: true, breakLine: true } }, { text: desc, options: { fontSize: 8.5, color: MUTED } }], 1.02, y + 0.03, 2.4, 0.72, { fs: 10, valign: "middle" });
  box(s, 3.47, y + 0.23, 1.0, 0.32, v, { fs: 8.5, bold: true, fill: vf, color: vc });
});

// H1 chart with seed means
const cBase = Object.assign({}, chartText, { showTitle: false, catAxisLabelFontSize: 8.5, valAxisLabelFontSize: 8, legendFontSize: 8.5 });
txt(s, "Leave-one-out · 5-seed mean ROC-AUC on the left-out task", 4.8, r2, 4.1, 0.26, { fs: 10.5, bold: true, color: HEX.dk1 });
s.addChart(pres.charts.BAR, [
  { name: "Config A (saw task)", labels: ["Sentiment\np < .001", "Inference\np = .04", "Science\np = .75", "Gen. know.\np = .12"], values: [0.907, 0.697, 0.775, 0.670] },
  { name: "LOTO (task left out)", labels: ["Sentiment\np < .001", "Inference\np = .04", "Science\np = .75", "Gen. know.\np = .12"], values: [0.690, 0.620, 0.786, 0.705] },
], Object.assign({}, cBase, { x: 4.75, y: r2 + 0.26, w: 4.15, h: 2.55, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));

// multi-seed tau stability
txt(s, "Multi-seed · how much τ* moves between seeds", 9.1, r2, 3.8, 0.26, { fs: 10.5, bold: true, color: HEX.dk1 });
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, cBase, { x: 9.05, y: r2 + 0.26, w: 3.8, h: 2.0, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 7.5, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));
txt(s, "Escalation-rate std at τ*. Seeds redraw the val split; test is fixed. τ* is fragile, so gates are compared at matched escalation (20% std only 0.4–0.6 pts).", 9.1, r2 + 2.3, 3.75, 0.55, { fs: 8.5, color: MUTED });

// ---------------- Row 3 ----------------
const r3 = 6.62;
box(s, 0.5, r3, 8.4, 0.68, null, { fill: C.background2 });
txt(s, [
  { text: "Significance & limitations  ", options: { bold: true, color: CORAL_TXT } },
  { text: "p = Welch t-test over 5 split seeds; test-set 95% AUC CIs overlap for sentiment (only 5 rescues) and inference, so those drops are split-robust but not test-confirmed. Accuracy gaps on one task (≤ 2 pts) sit inside ±6-pt test noise. One backbone · 17–33 rescue labels for 2,052 features · linear gate only." },
], 0.62, r3, 8.2, 0.68, { fs: 8.8, valign: "middle" });
box(s, 9.05, r3, 3.8, 0.68, null, { fill: HEX.dk1 });
txt(s, [
  { text: "Takeaway  ", options: { bold: true, color: "A8DADC" } },
  { text: "The gate is a cheaper router on familiar task types, but does not transfer to new formats. Next: learned + confidence hybrid.", options: { color: HEX.lt1 } },
], 9.17, r3, 3.6, 0.68, { fs: 9, valign: "middle" });

s.addNotes(`[~2 min]
This experiment asks whether our learned gate still works on a task it never trained on. We don't retrain the model; we reuse its frozen fast and reasoning predictions.
For each configuration we leave one seen task out (Config A leaves none) and keep word math out of every gate. The remaining validation data is split three ways with no overlap: 30 questions per task to fit the temperature, 75 to train the gate on rescue labels, and 45 to choose the threshold. We then test on the left-out task and on word math, and compare against Config A, the confidence gate, and chance. We repeat this for five configurations and five split seeds, and test significance.
Results: H1 is partial. Across five seeds, science and general knowledge show no significant difference from the gate that saw them, so they transfer, while sentiment and inference drop. H2 is not supported: no gate is above chance on word math. H3 holds in-domain only: on seen tasks the learned gate matches confidence with far fewer reasoning calls, but once word math is added, confidence wins.
The multi-seed chart shows the chosen threshold moves a lot between seeds, especially on word math, which is why we compare gates at matched escalation rates. The sentiment and inference drops are robust to the split but not confirmed by the test set, and single-task accuracy gaps are within noise.
Takeaway: the learned gate is a cheaper router for familiar task types, but needs a confidence fallback for new ones.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
