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
const r2 = 3.3;
txt(s, "The five experiments and their results (5-seed means)", 0.5, r2, 8.4, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
// custom-drawn table for full styling control
const TX = 0.5, TY = r2 + 0.34;
const cols = [0.6, 1.15, 1.8, 0.6, 1.15, 0.8, 0.95, 1.35];
const cx = cols.reduce((acc, w, i) => (acc.push(acc[i] + w), acc), [TX]);
const gH = 0.24, hH = 0.36, rH = 0.37;
// group headers
const groupBar = (c0, c1, label, col) => {
  s.addShape(pres.shapes.RECTANGLE, { x: cx[c0] + 0.03, y: TY, w: cx[c1] - cx[c0] - 0.06, h: gH, fill: { color: col }, line: { color: col } });
  txt(s, label, cx[c0], TY, cx[c1] - cx[c0], gH, { fs: 8.5, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
};
groupBar(2, 5, "LEFT-OUT SEEN TASK", HEX.accent1);
groupBar(5, 7, "HELD-OUT WORD MATH", HEX.accent2);
// column header row
const hy = TY + gH + 0.04;
s.addShape(pres.shapes.RECTANGLE, { x: TX, y: hy, w: 8.4, h: hH, fill: { color: HEX.dk1 }, line: { color: HEX.dk1 } });
["Config", "Gate trained\nwithout", "ROC-AUC\n■ A   ■ gate never saw task", "p", "Accuracy @ 20%\nLOTO vs A", "ROC-AUC", "Acc at τ*\n(escalated)", "Result"].forEach((t, i) => {
  if (i === 2) {
    s.addText([{ text: "ROC-AUC", options: { bold: true, color: HEX.lt1, breakLine: true } }, { text: "■ ", options: { color: "8FB3DE", fontSize: 8 } }, { text: "saw task  ", options: { color: HEX.lt1, fontSize: 8 } }, { text: "■ ", options: { color: "6FD3C4", fontSize: 8 } }, { text: "left out", options: { color: HEX.lt1, fontSize: 8 } }], { x: cx[i], y: hy, w: cols[i], h: hH, isTextBox: true, margin: 0, fontSize: 9, align: "center", valign: "middle" });
  } else txt(s, t, cx[i], hy, cols[i], hH, { fs: 9, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
});
// rows
const rows = [
  { id: "A", out: "nothing (all 4)", a: null, l: null, p: "—", acc: "—", wm: "0.45", wma: "39.0% (41%)", res: "Reference", kind: "ref" },
  { id: "B", out: "Sentiment", a: 0.907, l: 0.690, p: "<.001", sig: true, acc: "94.1 vs 94.9", wm: "0.46", wma: "38.8% (41%)", res: "Ranking drops", kind: "part" },
  { id: "C", out: "Inference", a: 0.697, l: 0.620, p: ".04", sig: true, acc: "57.5 vs 59.8", wm: "0.42", wma: "26.6% (5%)", res: "Does not transfer", kind: "no" },
  { id: "D", out: "Science", a: 0.775, l: 0.786, p: ".75", acc: "85.5 vs 85.1", wm: "0.47", wma: "34.9% (29%)", res: "Transfers", kind: "yes" },
  { id: "E", out: "General know.", a: 0.670, l: 0.705, p: ".12", acc: "58.5 vs 58.6", wm: "0.51", wma: "55.9% (85%)", res: "Transfers", kind: "yes" },
];
const pillStyle = { yes: [HEX.accent1, HEX.lt1], part: [HEX.accent6, HEX.dk1], no: [HEX.accent2, HEX.lt1], ref: [HEX.lt1, HEX.dk2] };
rows.forEach((r, i) => {
  const y = hy + hH + i * rH;
  s.addShape(pres.shapes.RECTANGLE, { x: TX, y, w: 8.4, h: rH, fill: { color: r.kind === "ref" ? "E8EEF5" : (i % 2 ? HEX.lt1 : "F7F9FB") }, line: { color: "E2E8F0", width: 0.5 } });
  // config badge
  const bc = r.kind === "ref" ? HEX.dk2 : HEX.accent1;
  s.addShape(pres.shapes.OVAL, { x: cx[0] + 0.17, y: y + 0.06, w: 0.25, h: 0.25, fill: { color: bc }, line: { color: bc } });
  txt(s, r.id, cx[0] + 0.17, y + 0.06, 0.25, 0.25, { fs: 9.5, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
  txt(s, r.out, cx[1] + 0.08, y, cols[1] - 0.1, rH, { fs: 9.5, bold: r.kind !== "ref", color: r.kind === "ref" ? MUTED : HEX.dk1, valign: "middle", italic: r.kind === "ref" });
  // AUC mini bars (scale 0.5 → 1.0)
  if (r.a === null) {
    txt(s, "reference gate", cx[2], y, cols[2], rH, { fs: 9, italic: true, color: MUTED, align: "center", valign: "middle" });
  } else {
    const bx = cx[2] + 0.1, bw = 1.15, sc = (v) => bw * (v - 0.5) / 0.5;
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.08, w: sc(r.a), h: 0.09, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 } });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.2, w: sc(r.l), h: 0.09, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
    txt(s, r.a.toFixed(2), bx + bw + 0.04, y + 0.03, 0.45, 0.17, { fs: 8, color: HEX.dk2 });
    txt(s, r.l.toFixed(2), bx + bw + 0.04, y + 0.17, 0.45, 0.17, { fs: 8, bold: true, color: TEAL_TXT });
  }
  txt(s, r.p, cx[3], y, cols[3], rH, { fs: 9.5, bold: !!r.sig, color: r.sig ? CORAL_TXT : MUTED, align: "center", valign: "middle" });
  txt(s, r.acc, cx[4], y, cols[4], rH, { fs: 9.5, color: r.kind === "ref" ? MUTED : HEX.dk1, align: "center", valign: "middle" });
  txt(s, r.wm, cx[5], y, cols[5], rH, { fs: 9.5, color: CORAL_TXT, align: "center", valign: "middle" });
  txt(s, r.wma, cx[6], y, cols[6], rH, { fs: 9.5, color: HEX.dk1, align: "center", valign: "middle" });
  const [pf, pc] = pillStyle[r.kind];
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx[7] + 0.1, y: y + 0.06, w: cols[7] - 0.2, h: 0.25, rectRadius: 0.12, fill: { color: pf }, line: { color: r.kind === "ref" ? HEX.dk2 : pf, width: 1 } });
  txt(s, r.res, cx[7] + 0.1, y + 0.06, cols[7] - 0.2, 0.25, { fs: 8.5, bold: true, color: pc, align: "center", valign: "middle" });
});
const tEnd = hy + hH + rows.length * rH;
txt(s, [
  { text: "Bold p = significant. Word math: no config above chance (fast 25.6%, always-reason 60.8%). ", options: {} },
  { text: "Learned vs confidence (A): ", options: { bold: true } },
  { text: "seen tasks 74.3% at 7.3% escalated vs 74.0% at 17.4%; with word math, confidence wins 71.2% vs 66.1% (seed 2026).", options: {} },
], 0.5, tEnd + 0.08, 8.4, 0.5, { fs: 9, color: HEX.dk1 });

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

s.addNotes(`[1 · The problem with the previous experiment, ~35 s]
In our earlier experiment, we trained a learned gate to decide when the model should stop and reason before answering. It looked promising, but the evaluation had three gaps.
First, the gate was trained and tested on the same four tasks, so we never knew if it had learned a general rule or just memorised those tasks.
Second, the model's confidence and the gate were both fitted on the same 600 validation questions, so the same data was reused.
Third, the threshold was only swept on the test set. We never picked one fairly in advance.
So we couldn't tell whether the gate really works or just fits the data it was given.

[2 · The intuition, ~25 s]
Our intuition is this. If the gate has truly learned when reasoning helps, for example "the model is unsure here, and thinking will fix it", then that skill shouldn't depend on the task. It should still work on a task it has never seen.
So we hide one task from the gate, test it on that task, and keep every step on separate data. If performance holds, the gate generalises. If it drops, it was memorising.

[3 · The flowchart, left to right, ~55 s]
The flowchart shows exactly how we do this.
Box one: we start from the frozen predictions of our LoRA-tuned Qwen3-1.7B. We don't retrain the model; we only change how the gate is trained and tested.
Box two: we leave one task out. Config A is our reference and sees all four tasks. Configs B to E each hide one: sentiment, inference, science or general knowledge. Word math is hidden from every gate, as a completely new type of question.
The next three boxes split the validation data into three separate slices, and no question is used twice.
The yellow box uses thirty questions per task to calibrate the model's confidence.
The green box uses seventy-five per task to train the gate on rescue cases, where the quick answer is wrong but reasoning gets it right.
The pink box uses forty-five per task to choose the threshold: the lowest amount of reasoning that keeps accuracy within three points of always reasoning.
Then we test on 250 questions from the hidden task and from word math, and compare against Config A, the simple confidence gate, and random chance.
The arrow looping back means we repeat everything for all five configurations and five different random splits, and test which differences are statistically real.

[4 · The results table, ~55 s]
The table shows the five experiments.
The bars compare how well the gate ranks rescue cases. Navy is the gate that saw the task, teal is the gate that never saw it.
For science and general knowledge, the teal bar matches or beats the navy one, with p-values of 0.75 and 0.12, so there is no real difference. The gate transfers to these tasks. That's the green "Transfers" label.
For sentiment, ranking drops, but accuracy stays at about 94 percent, because the quick answer is already right almost every time.
For inference, the gate does not transfer. Inference holds almost half of all rescue examples, so without it the gate has too little to learn from and becomes too cautious to reason.
The orange columns show word math. Every configuration is at or below chance. Config E's 56 percent only comes from sending 85 percent of questions to reasoning.
Against the confidence gate, on familiar tasks our gate reaches the same accuracy with about 2.4 times fewer reasoning calls. With word math, the confidence gate wins.

[5 · Multi-seed chart and limitations, ~25 s]
On the right, the chart shows how much the chosen threshold changes when we only reshuffle the validation split: up to 37 points on word math. So a single threshold isn't reliable, and we compare gates at equal amounts of reasoning instead.
One caution: the sentiment and inference drops hold across splits, but our test set is too small to confirm them, and differences of one or two points are within noise.

[6 · Takeaway, ~15 s]
So this design gives us results we can trust, because nothing overlaps and we check for luck. What it tells us is that the learned gate is a cheaper router on familiar tasks, but it doesn't transfer to new formats. Next, we'll pair it with the confidence gate as a safety net.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
