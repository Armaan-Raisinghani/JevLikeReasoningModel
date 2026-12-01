// Builds gracy/slides/JEV_LOTO_Experiment.pptx: 3-slide LOTO experiment (method, results, reliability).
// Usage: npm install pptxgenjs && node gracy/slides/build_loto_slides.js
// All numbers are taken from gracy/results/*.csv, gracy/logs/*.log.
const pptxgen = require("pptxgenjs");
// Optional: set APPLY_THEME to the path of an apply_theme.js helper to write theme colours into the file.
const path = require("path");
const applyTheme = process.env.APPLY_THEME ? require(process.env.APPLY_THEME).applyTheme : async () => {};
const OUT = path.join(__dirname, "JEV_LOTO_Experiment.pptx");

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


// ================= LOTO EXPERIMENT · 3 SLIDES (13.33 x 7.5) =================
pres.addSection({ title: "LOTO experiment" });
function header(sl, kicker, title) {
  sl.background = { color: HEX.lt1 };
  txt(sl, kicker, 0.5, 0.25, 8, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
  sl.addText(title, { x: 0.5, y: 0.52, w: 12.3, h: 0.6, isTextBox: true, margin: 0, fontSize: 28, bold: true, color: HEX.dk1, fontFace: THEME.headFontFace });
  txt(sl, "JEV · Leave-one-task-out gate experiment", 0.5, 7.1, 6, 0.22, { fs: 9, color: MUTED });
}

// ---------------- SLIDE 1 · experimental design ----------------
let s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "E6 · EXPERIMENTAL DESIGN", "E6: Does the learned gate generalise to unseen tasks?");
box(s, 0.5, 1.4, 6.05, 1.5, null, { fill: "FBEAE5" });
txt(s, "Gap in the earlier evaluation", 0.7, 1.5, 5.7, 0.3, { fs: 14, bold: true, color: CORAL_TXT });
s.addText(bullets([
  "Gate trained and tested on the same four tasks",
  "Confidence calibration and gate training used the same validation rows",
  "Threshold selection was not separated from final evaluation",
], 12.5), { x: 0.7, y: 1.88, w: 5.7, h: 0.95, isTextBox: true, margin: 0, valign: "top" });
box(s, 6.78, 1.4, 6.05, 1.5, null, { fill: "E3F4F1" });
txt(s, "Our hypothesis", 6.98, 1.5, 5.7, 0.3, { fs: 14, bold: true, color: TEAL_TXT });
txt(s, [
  { text: "If the gate has learned ", options: {} }, { text: "when reasoning is useful", options: { bold: true } },
  { text: ", it should make reliable decisions even on tasks excluded from its training. We test this by holding out one task and evaluating the gate on it.", options: {} },
], 6.98, 1.88, 5.7, 0.95, { fs: 12.5 });

txt(s, "Experimental workflow", 0.5, 3.15, 9, 0.3, { fs: 14, bold: true, color: HEX.accent1 });
const fy = 3.6, fh = 1.35, fg = 0.24, fw = (12.33 - 5 * fg) / 6;
const steps = [
  ["Freeze model predictions", "Qwen3-1.7B + LoRA, no retraining", HEX.dk1, HEX.lt1],
  ["Hold out one task", "Exclude it from gate training; word math always out", HEX.accent1, HEX.lt1],
  ["Calibrate confidence", "Temperature scaling on its own validation slice", "FBF1D3", HEX.dk1],
  ["Train learned gate", "Learn when reasoning can rescue an answer", "D9F0EC", HEX.dk1],
  ["Select threshold", "Choose escalation threshold on validation data", "F9DED6", HEX.dk1],
  ["Test & compare", "Held-out task and unseen word math", HEX.dk2, HEX.lt1],
];
steps.forEach(([h, d, f, c], i) => {
  const x = 0.5 + i * (fw + fg);
  box(s, x, fy, fw, fh, null, { fill: f });
  txt(s, String(i + 1).padStart(2, "0"), x + 0.15, fy + 0.1, 0.6, 0.3, { fs: 13, bold: true, color: c === HEX.lt1 ? "A8DADC" : MUTED, font: THEME.headFontFace });
  txt(s, [{ text: h, options: { bold: true, fontSize: 12, breakLine: true } }, { text: d, options: { fontSize: 10 } }], x + 0.15, fy + 0.42, fw - 0.3, fh - 0.5, { fs: 11, color: c, valign: "top" });
  if (i < steps.length - 1) arrow(s, x + fw, fy + fh / 2, x + fw + fg, fy + fh / 2);
});
const vx0 = 0.5 + 2 * (fw + fg), vx1 = 0.5 + 4 * (fw + fg) + fw;
s.addShape(pres.shapes.LINE, { x: vx0, y: fy - 0.1, w: vx1 - vx0, h: 0, line: { color: MUTED, width: 1 } });
txt(s, "separate validation slices: no question reused", vx0, fy - 0.36, vx1 - vx0, 0.24, { fs: 9.5, bold: true, color: MUTED, align: "center" });
const lastX = 0.5 + 5 * (fw + fg) + fw / 2, secX = 0.5 + 1 * (fw + fg) + fw / 2, ly = fy + fh + 0.35;
seg(s, lastX, fy + fh, lastX, ly, HEX.accent1);
seg(s, lastX, ly, secX, ly, HEX.accent1);
arrow(s, secX, ly, secX, fy + fh, HEX.accent1);
box(s, 4.15, ly - 0.2, 5.0, 0.4, "Repeated across 5 configurations × 5 random seeds", { fs: 11.5, bold: true, fill: HEX.lt1, line: HEX.accent1, color: TEAL_TXT });
txt(s, [
  { text: "Learned gate: ", options: { bold: true } }, { text: "class-balanced logistic regression on 2,052 features, predicting rescue events (fast answer wrong, reasoning answer correct).", options: { breakLine: true } },
  { text: "Data separation per task: ", options: { bold: true } }, { text: "30 validation questions for calibration · 75 for gate training · 45 for threshold selection · 250 for testing.", options: {} },
], 0.5, ly + 0.38, 12.33, 0.55, { fs: 10.5, color: HEX.dk1, align: "center" });
s.addNotes(`[Gap · ~30 s]
In our earlier evaluation, the learned gate was trained and tested on the same four tasks, calibration and gate training reused the same validation rows, and the threshold was never chosen separately from the final test. So we could not tell whether the gate had learned a general rule or just memorised those tasks.

[Hypothesis · ~20 s]
Our hypothesis: if the gate has really learned when reasoning is useful, it should still make good decisions on a task it never trained on. So we hold out one task and test the gate on it.

[Workflow · ~50 s]
Step one, we freeze the model's predictions, so nothing is retrained. Step two, we hold out one task from gate training; word math is always held out. Steps three to five each use their own slice of validation data, so no question is reused: we calibrate the model's confidence, train the gate to spot rescue events, where the fast answer is wrong but reasoning gets it right, and choose the escalation threshold. Step six, we test on the held-out task and on unseen word math, and compare against the gate that saw the task and against the simple confidence gate. We repeat this for five configurations and five random seeds.`);

// ---------------- SLIDE 2 · results (native, editable table) ----------------
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "E6 · RESULTS", "The learned gate does not consistently transfer across tasks");
const th = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 11, align: "center", valign: "middle" }, o) });
const tg = (t, col, span) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: col }, fontSize: 10.5, align: "center", valign: "middle", colspan: span } });
const td = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 12, color: HEX.dk1, align: "center", valign: "middle" }, o) });
const blank = { text: "", options: { fill: { color: HEX.lt1 }, border: [{ type: "none" }, { type: "none" }, { type: "none" }, { type: "none" }] } };
const yes = (t) => td(t, { bold: true, color: CORAL_TXT });
const no = (t) => td(t, { color: TEAL_TXT });
const zebra = (row, i) => row.map((c) => (c.options.fill ? c : { text: c.text, options: Object.assign({}, c.options, { fill: { color: i === 0 ? "E8EEF5" : (i % 2 ? HEX.lt1 : "F7F9FB") } }) }));
const resRows = [
  [td("A", { bold: true, color: HEX.dk2 }), td("nothing (reference)", { align: "left", italic: true, color: MUTED }), td("—", { color: MUTED }), td("—", { color: MUTED }), td("—", { color: MUTED }), td("0.45", { bold: true, color: CORAL_TXT }), td("39.0%  (41%)")],
  [td("B", { bold: true, color: TEAL_TXT }), td("Sentiment", { align: "left", bold: true }), td("0.91 → 0.69"), yes("yes · p < .001"), td("94.9 → 94.1  (−0.8)"), td("0.46", { bold: true, color: CORAL_TXT }), td("38.8%  (41%)")],
  [td("C", { bold: true, color: TEAL_TXT }), td("Inference", { align: "left", bold: true }), td("0.70 → 0.62"), yes("yes · p = .04"), td("59.8 → 57.5  (−2.2)"), td("0.42", { bold: true, color: CORAL_TXT }), td("26.6%  (5%)")],
  [td("D", { bold: true, color: TEAL_TXT }), td("Science", { align: "left", bold: true }), td("0.78 → 0.79"), no("no · p = .75"), td("85.1 → 85.5  (+0.4)"), td("0.47", { bold: true, color: CORAL_TXT }), td("34.9%  (29%)")],
  [td("E", { bold: true, color: TEAL_TXT }), td("General knowledge", { align: "left", bold: true }), td("0.67 → 0.70"), no("no · p = .12"), td("58.6 → 58.5  (−0.2)"), td("0.51", { bold: true, color: CORAL_TXT }), td("55.9%  (85%)")],
].map(zebra);
s.addTable([
  [blank, blank, tg("ON THE HELD-OUT SEEN TASK", HEX.accent1, 3), tg("ON UNSEEN WORD MATH", HEX.accent2, 2)],
  [th("Config"), th("Gate trained without", { align: "left" }), th("Rescue ranking (ROC-AUC)\nsaw task → held out"), th("Significant drop?\n(5 seeds)"), th("Accuracy at 20% reasoning\nsaw → held out (Δ pts)"), th("Rescue ranking\n(0.5 = chance)"), th("Accuracy\n(% sent to reasoning)")],
  ...resRows,
], { x: 0.5, y: 1.35, w: 12.33, colW: [0.85, 2.15, 2.15, 1.75, 2.3, 1.45, 1.68], rowH: [0.32, 0.62, 0.42, 0.42, 0.42, 0.42, 0.42], border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fill: { color: HEX.lt1 }, margin: 0.05 });
txt(s, "All values are means over 5 random seeds. Editable PowerPoint table: click a cell to change it.", 0.5, 4.48, 12.33, 0.25, { fs: 9.5, italic: true, color: MUTED });
const inf = [
  ["Inference 1 · Transfer is task-dependent", "Science and general knowledge transfer with no significant drop. Sentiment and inference do not: inference alone holds 48% of rescue examples, so without it the gate has too little signal and barely escalates.", "E3F4F1", TEAL_TXT],
  ["Inference 2 · A new format breaks the gate", "On word math, rescue ranking is 0.42–0.51, i.e. chance. The gate learned task-specific cues, not a general sense of when reasoning helps.", "FBEAE5", CORAL_TXT],
  ["Inference 3 · Efficient, but not robust", "On familiar tasks it matches the confidence gate with 2.4× fewer reasoning calls. With word math included, the confidence gate wins: 71.2% vs 66.1% overall (60.0% vs 33.2% on word math alone).", "EEF2F6", HEX.dk2],
];
inf.forEach(([h, b, f, c], i) => {
  const x = 0.5 + i * 4.18, y = 4.95;
  box(s, x, y, 3.97, 1.5, null, { fill: f });
  txt(s, [{ text: h, options: { bold: true, color: c, fontSize: 12.5, breakLine: true } }, { text: b, options: { fontSize: 11 } }], x + 0.18, y + 0.12, 3.62, 1.3, { fs: 11, valign: "top", psa: 4 });
});
s.addNotes(`[Results · ~60 s]
This table shows the five configurations. Config A saw all four tasks and is our reference. For each of B to E, we compare the gate that saw the task with the gate that never saw it.
First inference: transfer depends on the task. For science and general knowledge, there is no significant drop, so the gate transfers. For sentiment and inference there is a significant drop in how well the gate ranks rescue cases. Inference alone holds almost half of all rescue examples, so without it the gate has too little to learn from and barely escalates.
Second inference: a new format breaks the gate. On word math, which no gate ever saw, rescue ranking is between 0.42 and 0.51, which is chance. So the gate learned cues specific to its training tasks, not a general sense of when reasoning helps.
Third inference: the gate is efficient but not robust. On familiar tasks it matches the confidence gate with 2.4 times fewer reasoning calls. But once word math is included, the simple confidence gate wins, 71.2 versus 66.1 percent overall, and 60 versus 33 percent on word math alone.`);

// ---------------- SLIDE 3 · what this means ----------------
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "E6 · CONCLUSION", "What this means for our gating strategy");
txt(s, "From finding to next step", 0.5, 1.4, 9, 0.3, { fs: 14, bold: true, color: HEX.accent1 });
const chain = [
  ["Learned gate", "Learns patterns from its training tasks", HEX.dk2, HEX.lt1],
  ["Generalisation gap", "Patterns do not hold on unseen tasks; word math is at chance", HEX.accent2, HEX.lt1],
  ["Next experiment", "Calibrated confidence + learned score as a hybrid gate (not yet tested)", HEX.accent1, HEX.lt1],
];
chain.forEach(([h, d, f, c], i) => {
  const x = 0.5 + i * 4.25, y = 1.85;
  box(s, x, y, 3.75, 1.3, null, { fill: f });
  txt(s, [{ text: h, options: { bold: true, fontSize: 14, breakLine: true } }, { text: d, options: { fontSize: 11.5 } }], x + 0.2, y + 0.12, 3.35, 1.1, { fs: 12, color: c, valign: "middle" });
  if (i < 2) arrow(s, x + 3.75, y + 0.65, x + 4.25, y + 0.65, HEX.dk1);
});
txt(s, "How reliable is this?", 0.5, 3.45, 6, 0.3, { fs: 14, bold: true, color: HEX.accent1 });
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, chartText, { x: 0.5, y: 3.8, w: 6.0, h: 2.75, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent2], showTitle: true, title: "Threshold instability: std of % sent to reasoning across 5 seeds", titleFontSize: 10.5, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 10, valAxisLabelFontSize: 9, showLegend: true, legendPos: "b", legendFontSize: 10 }));
s.addText(bullets([
  [{ text: "Threshold is fragile: ", options: { bold: true } }, { text: "it moves by up to 37 pts on word math between seeds, so gates are compared at equal reasoning budgets (std only 0.4–0.6 pts)." }],
  [{ text: "Significance: ", options: { bold: true } }, { text: "the sentiment and inference drops hold across seeds, but the test set is too small to confirm them alone." }],
  [{ text: "Limitations: ", options: { bold: true } }, { text: "one backbone · linear gate only · 17–33 rescue examples for 2,052 features · one unseen task family." }],
], 11.5), { x: 6.85, y: 3.8, w: 5.98, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
box(s, 6.85, 5.75, 5.98, 0.8, null, { fill: HEX.dk1 });
txt(s, [
  { text: "Takeaway  ", options: { bold: true, color: "A8DADC" } },
  { text: "Learning when to reason does not automatically mean generalising when to reason.", options: { color: HEX.lt1 } },
], 7.05, 5.75, 5.6, 0.8, { fs: 12.5, valign: "middle" });
s.addNotes(`[Conclusion · ~45 s]
So what does this mean? The learned gate learns patterns from its training tasks. Those patterns don't hold on unseen tasks, and on word math the gate is at chance. That motivates our next experiment: a hybrid gate that combines calibrated confidence with the learned score. We haven't tested that yet; it's the next step.
How reliable is this? The chart shows the chosen threshold moves a lot between seeds, especially on word math, so we compare gates at equal reasoning budgets. The sentiment and inference drops hold across seeds, but our test set is too small to confirm them on its own. The main limitations are one backbone, a linear gate only, and few rescue examples.
Our takeaway: learning when to reason does not automatically mean generalising when to reason.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
