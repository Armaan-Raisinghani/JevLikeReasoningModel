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

// ---------------- Row 2: results table for the five experiments ----------------
const r2 = 3.62;
txt(s, "The five experiments and their results (5-seed means)", 0.5, r2, 8.4, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
const H = (t) => hdr(t, { align: "center", fontSize: 9 });
const c = (t, o = {}) => cell(t, Object.assign({ align: "center", fontSize: 9.5 }, o));
const rt = [
  [H("Config"), H("Left out of gate"), H("Left-out task ROC-AUC\nLOTO vs A"), H("p"), H("Left-out acc @ 20%\nLOTO vs A"), H("Word-math\nROC-AUC"), H("Word math at τ*\nacc (escalated)"), H("Result")],
  [c("A", { bold: true, color: HEX.dk2 }), c("— (sees all 4)"), c("reference", { color: MUTED, italic: true }), c("—"), c("—"), c("0.45"), c("39.0% (41%)"), pill("Reference", "part")],
  [c("B", { bold: true, color: TEAL_TXT }), c("Sentiment"), c("0.69 vs 0.91"), c("<.001", { bold: true }), c("94.1 vs 94.9"), c("0.46"), c("38.8% (41%)"), pill("Ranking drops", "part")],
  [c("C", { bold: true, color: TEAL_TXT }), c("Inference"), c("0.62 vs 0.70"), c(".04", { bold: true }), c("57.5 vs 59.8"), c("0.42"), c("26.6% (5%)"), pill("Does not transfer", "no")],
  [c("D", { bold: true, color: TEAL_TXT }), c("Science"), c("0.79 vs 0.77"), c(".75"), c("85.5 vs 85.1"), c("0.47"), c("34.9% (29%)"), pill("Transfers", "yes")],
  [c("E", { bold: true, color: TEAL_TXT }), c("Gen. know."), c("0.71 vs 0.67"), c(".12"), c("58.5 vs 58.6"), c("0.51"), c("55.9% (85%)"), pill("Transfers", "yes")],
];
rt[1][7] = cell("Reference", { align: "center", bold: true, color: HEX.dk2, fontSize: 9.5 });
s.addTable(rt, tblOpts(0.5, r2 + 0.32, 8.4, [0.6, 1.15, 1.35, 0.55, 1.2, 0.85, 1.25, 1.45], [0.46, 0.32, 0.32, 0.32, 0.32, 0.32]));
txt(s, [
  { text: "Word math is never above chance (AUC 0.42–0.51; fast 25.6%, always-reason 60.8%), and E's 55.9% comes from escalating 85% of it. ", options: {} },
  { text: "Learned vs confidence (A): ", options: { bold: true } },
  { text: "seen tasks 74.3% at 7.3% escalated vs 74.0% at 17.4%; with word math, confidence wins 71.2% vs 66.1% (seed 2026).", options: {} },
], 0.5, r2 + 2.45, 8.4, 0.5, { fs: 9, color: HEX.dk1 });

const cBase = Object.assign({}, chartText, { showTitle: false, catAxisLabelFontSize: 8.5, valAxisLabelFontSize: 8, legendFontSize: 8.5 });
// multi-seed tau stability
txt(s, "Multi-seed · how much τ* moves between seeds", 9.1, r2, 3.8, 0.26, { fs: 10.5, bold: true, color: HEX.dk1 });
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, cBase, { x: 9.05, y: r2 + 0.26, w: 3.8, h: 2.15, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 7.5, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));
txt(s, "Escalation-rate std at τ*. Seeds redraw the val split; test is fixed. τ* is fragile, so gates are compared at matched escalation (20% std only 0.4–0.6 pts).", 9.1, r2 + 2.42, 3.75, 0.55, { fs: 8.5, color: MUTED });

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
The table shows the five experiments. Config A is the reference. Leaving out science or general knowledge makes no significant difference, so those transfer. Leaving out sentiment hurts ranking, and leaving out inference means the gate does not transfer, because inference holds most of the rescue examples. On word math, no configuration is above chance; Config E only scores well by escalating most questions. Compared with the confidence gate, the learned gate matches accuracy with far fewer reasoning calls on seen tasks, but loses once word math is included.
The multi-seed chart shows the chosen threshold moves a lot between seeds, especially on word math, which is why we compare gates at matched escalation rates. The sentiment and inference drops are robust to the split but not confirmed by the test set, and single-task accuracy gaps are within noise.
Takeaway: the learned gate is a cheaper router for familiar task types, but needs a confidence fallback for new ones.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
