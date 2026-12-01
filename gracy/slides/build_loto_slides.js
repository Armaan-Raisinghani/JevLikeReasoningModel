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

// ---------------- SLIDE 1 · why and how ----------------
let s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "LOTO EXPERIMENT · 1 / 3", "Does the learned gate still work on tasks it never trained on?");
box(s, 0.5, 1.4, 6.05, 1.55, null, { fill: "FBEAE5" });
txt(s, "Gap in the earlier evaluation", 0.7, 1.5, 5.7, 0.3, { fs: 14, bold: true, color: CORAL_TXT });
s.addText(bullets([
  "Gate trained and tested on the same 4 tasks: general rule or memorised?",
  "Confidence and gate fitted on the same 600 validation rows",
  "Threshold only swept on the test set, never chosen in advance",
], 12), { x: 0.7, y: 1.85, w: 5.7, h: 1.05, isTextBox: true, margin: 0, valign: "top" });
box(s, 6.78, 1.4, 6.05, 1.55, null, { fill: "E3F4F1" });
txt(s, "Intuition", 6.98, 1.5, 5.7, 0.3, { fs: 14, bold: true, color: TEAL_TXT });
txt(s, [
  { text: "If the gate has learned ", options: {} }, { text: "when reasoning helps", options: { bold: true } },
  { text: ", that skill should not depend on the task. Hide one task, test on it, and keep every step on separate data: if accuracy holds, the gate generalises.", options: {} },
], 6.98, 1.88, 5.7, 1.0, { fs: 12 });

txt(s, "How the experiment works", 0.5, 3.2, 9, 0.3, { fs: 14, bold: true, color: HEX.accent1 });
const fy = 3.85, fh = 1.2, fw = 1.6, fg = 0.18;
const steps = [
  ["Frozen predictions\nQwen3-1.7B + LoRA\nval 750 · test 1,250", HEX.dk1, HEX.lt1, true],
  ["Leave one task out\nA: none · B–E: drop one\nword math always out", HEX.accent1, HEX.lt1, true],
  ["val_temp\n30 / task\nfit temperature T", "FBF1D3", HEX.dk1, false],
  ["val_gate_train\n75 / task\nfit gate on rescue labels", "D9F0EC", HEX.dk1, false],
  ["val_thresh\n45 / task\nchoose τ*", "F9DED6", HEX.dk1, false],
  ["Test\n250 / task\nleft-out task + word math", HEX.lt2, HEX.dk1, false],
  ["Compare\nvs Config A\nvs confidence gate\nvs chance", HEX.dk2, HEX.lt1, true],
];
steps.forEach(([t, f, c, b], i) => {
  const x = 0.5 + i * (fw + fg);
  box(s, x, fy, fw, fh, t, { fs: 10, fill: f, color: c, bold: b });
  if (i < steps.length - 1) arrow(s, x + fw, fy + fh / 2, x + fw + fg, fy + fh / 2);
});
const vx0 = 0.5 + 2 * (fw + fg), vx1 = 0.5 + 4 * (fw + fg) + fw;
s.addShape(pres.shapes.LINE, { x: vx0, y: fy - 0.12, w: vx1 - vx0, h: 0, line: { color: MUTED, width: 1 } });
txt(s, "disjoint validation slices: no question is used twice", vx0, fy - 0.4, vx1 - vx0, 0.24, { fs: 9.5, bold: true, color: MUTED, align: "center" });
const lastX = 0.5 + 6 * (fw + fg) + fw / 2, secX = 0.5 + 1 * (fw + fg) + fw / 2, ly = fy + fh + 0.38;
seg(s, lastX, fy + fh, lastX, ly, HEX.accent1);
seg(s, lastX, ly, secX, ly, HEX.accent1);
arrow(s, secX, ly, secX, fy + fh, HEX.accent1);
box(s, 3.3, ly - 0.2, 6.8, 0.4, "Repeat for 5 configurations (A–E) × 5 split seeds → significance tests", { fs: 11, bold: true, fill: HEX.lt1, line: HEX.accent1, color: TEAL_TXT });
txt(s, "Gate: class-balanced logistic regression on 2,052 fast-pass features, predicting rescue (fast answer wrong, reasoning right).", 0.5, ly + 0.38, 12.3, 0.28, { fs: 10.5, italic: true, color: MUTED, align: "center" });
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
The arrow looping back means we repeat everything for all five configurations and five different random splits, and test which differences are statistically real.`);

// ---------------- SLIDE 2 · the five experiments ----------------
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "LOTO EXPERIMENT · 2 / 3", "The five experiments: what transfers and what does not");
const TX = 0.5, TY = 1.5, k = 12.33 / 8.4;
const cols = [1.95, 2.0, 0.9, 1.55, 0.9, 1.1].map((w) => w * k);
const cx = cols.reduce((acc, w, i) => (acc.push(acc[i] + w), acc), [TX]);
const gH = 0.34, hH = 0.66, rH = 0.62;
const groupBar = (c0, c1, label, col) => {
  s.addShape(pres.shapes.RECTANGLE, { x: cx[c0] + 0.04, y: TY, w: cx[c1] - cx[c0] - 0.08, h: gH, fill: { color: col }, line: { color: col } });
  txt(s, label, cx[c0], TY, cx[c1] - cx[c0], gH, { fs: 11, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
};
groupBar(1, 4, "ON THE HIDDEN SEEN TASK", HEX.accent1);
groupBar(4, 6, "ON HELD-OUT WORD MATH", HEX.accent2);
const hy = TY + gH + 0.06;
s.addShape(pres.shapes.RECTANGLE, { x: TX, y: hy, w: 12.33, h: hH, fill: { color: HEX.dk1 }, line: { color: HEX.dk1 } });
const heads = [["Experiment", "gate trained without…"], ["Rescue ranking (ROC-AUC)", null], ["Real drop?", "p, 5 seeds"], ["Accuracy", "20% reasoned · hidden vs saw"], ["Ranking", "0.5 = chance"], ["Accuracy", "% sent to reasoning"]];
heads.forEach(([h, sub], i) => {
  const runs = [{ text: h, options: { bold: true, color: HEX.lt1, fontSize: 12, breakLine: true } }];
  if (i === 1) runs.push({ text: "■ ", options: { color: "8FB3DE", fontSize: 10 } }, { text: "gate saw task    ", options: { color: "D9E2EC", fontSize: 10 } }, { text: "■ ", options: { color: "6FD3C4", fontSize: 10 } }, { text: "task hidden", options: { color: "D9E2EC", fontSize: 10 } });
  else runs.push({ text: sub, options: { color: "D9E2EC", fontSize: 10 } });
  s.addText(runs, { x: cx[i] + (i === 0 ? 0.2 : 0), y: hy, w: cols[i] - (i === 0 ? 0.2 : 0), h: hH, isTextBox: true, margin: 0, align: i === 0 ? "left" : "center", valign: "middle" });
});
const rows = [
  { id: "A", out: "nothing", a: null, p: "—", acc: "—", wm: "0.45", wma: "39.0%", esc: "41%", kind: "ref" },
  { id: "B", out: "Sentiment", a: 0.907, l: 0.690, p: "yes · <.001", sig: true, acc: "94.1 vs 94.9", d: "−0.8", wm: "0.46", wma: "38.8%", esc: "41%" },
  { id: "C", out: "Inference", a: 0.697, l: 0.620, p: "yes · .04", sig: true, acc: "57.5 vs 59.8", d: "−2.2", wm: "0.42", wma: "26.6%", esc: "5%" },
  { id: "D", out: "Science", a: 0.775, l: 0.786, p: "no · .75", acc: "85.5 vs 85.1", d: "+0.4", wm: "0.47", wma: "34.9%", esc: "29%" },
  { id: "E", out: "General knowledge", a: 0.670, l: 0.705, p: "no · .12", acc: "58.5 vs 58.6", d: "−0.2", wm: "0.51", wma: "55.9%", esc: "85%" },
];
rows.forEach((r, i) => {
  const y = hy + hH + i * rH, ref = r.kind === "ref";
  s.addShape(pres.shapes.RECTANGLE, { x: TX, y, w: 12.33, h: rH, fill: { color: ref ? "E8EEF5" : (i % 2 ? HEX.lt1 : "F7F9FB") }, line: { color: "E2E8F0", width: 0.5 } });
  [1, 4].forEach((kk) => s.addShape(pres.shapes.LINE, { x: cx[kk], y, w: 0, h: rH, line: { color: "D5DCE2", width: 0.75 } }));
  const bc = ref ? HEX.dk2 : HEX.accent1;
  s.addShape(pres.shapes.OVAL, { x: cx[0] + 0.2, y: y + 0.13, w: 0.36, h: 0.36, fill: { color: bc }, line: { color: bc } });
  txt(s, r.id, cx[0] + 0.2, y + 0.13, 0.36, 0.36, { fs: 12, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
  txt(s, ref ? [{ text: "nothing  ", options: { bold: true } }, { text: "(reference)", options: { italic: true, color: MUTED, fontSize: 11 } }] : r.out, cx[0] + 0.72, y, cols[0] - 0.75, rH, { fs: 12.5, bold: !ref, valign: "middle" });
  if (r.a === null) {
    txt(s, "—", cx[1], y, cols[1], rH, { fs: 12, color: MUTED, align: "center", valign: "middle" });
  } else {
    const bx = cx[1] + 0.25, bw = 1.9, sc = (v) => bw * (v - 0.5) / 0.5;
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.13, w: bw, h: 0.36, fill: { color: "EEF2F6" }, line: { color: "EEF2F6" } });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.14, w: sc(r.a), h: 0.15, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 } });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.33, w: sc(r.l), h: 0.15, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
    txt(s, r.a.toFixed(2), bx + bw + 0.1, y + 0.06, 0.6, 0.25, { fs: 10.5, color: HEX.dk2 });
    txt(s, r.l.toFixed(2), bx + bw + 0.1, y + 0.29, 0.6, 0.25, { fs: 10.5, bold: true, color: TEAL_TXT });
  }
  txt(s, r.p, cx[2], y, cols[2], rH, { fs: 12, bold: !!r.sig, color: r.sig ? CORAL_TXT : (ref ? MUTED : TEAL_TXT), align: "center", valign: "middle" });
  txt(s, ref ? "—" : [{ text: r.acc + "  " }, { text: "(" + r.d + ")", options: { color: MUTED, fontSize: 11 } }], cx[3], y, cols[3], rH, { fs: 12.5, color: ref ? MUTED : HEX.dk1, align: "center", valign: "middle" });
  txt(s, r.wm, cx[4], y, cols[4], rH, { fs: 12.5, bold: true, color: CORAL_TXT, align: "center", valign: "middle" });
  txt(s, [{ text: r.wma + "  " }, { text: r.esc, options: { color: MUTED, fontSize: 11 } }], cx[5], y, cols[5], rH, { fs: 12.5, color: HEX.dk1, align: "center", valign: "middle" });
});
const tEnd = hy + hH + rows.length * rH;
const cards = [
  ["Transfers", "Science and general knowledge: no real difference from the gate that saw them.", "E3F4F1", TEAL_TXT],
  ["Does not transfer", "Inference holds 48% of rescue examples; without it the gate barely reasons. Word math is never above chance.", "FBEAE5", CORAL_TXT],
  ["vs confidence gate", "Seen tasks: same accuracy with 2.4× fewer reasoning calls. With word math, confidence wins (71.2% vs 66.1%).", "EEF2F6", HEX.dk2],
];
cards.forEach(([h, b, f, c], i) => {
  const x = 0.5 + i * 4.18, y = tEnd + 0.3;
  box(s, x, y, 3.97, 1.0, null, { fill: f });
  txt(s, [{ text: h, options: { bold: true, color: c, fontSize: 12.5, breakLine: true } }, { text: b, options: { fontSize: 10.5 } }], x + 0.18, y + 0.06, 3.65, 0.9, { fs: 11, valign: "middle" });
});
s.addNotes(`[4 · The results table, ~55 s]
The table shows the five experiments.
The bars compare how well the gate ranks rescue cases. Navy is the gate that saw the task, teal is the gate that never saw it.
For science and general knowledge, the teal bar matches or beats the navy one, with p-values of 0.75 and 0.12, so there is no real difference. The gate transfers to these tasks.
For sentiment, ranking drops, but accuracy stays at about 94 percent, because the quick answer is already right almost every time.
For inference, the gate does not transfer. Inference holds almost half of all rescue examples, so without it the gate has too little to learn from and becomes too cautious to reason.
The orange columns show word math. Every configuration is at or below chance. Config E's 56 percent only comes from sending 85 percent of questions to reasoning.
Against the confidence gate, on familiar tasks our gate reaches the same accuracy with about 2.4 times fewer reasoning calls. With word math, the confidence gate wins.`);

// ---------------- SLIDE 3 · reliability ----------------
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
header(s, "LOTO EXPERIMENT · 3 / 3", "How reliable are these results?");
txt(s, "The chosen threshold moves a lot between seeds", 0.5, 1.4, 6.5, 0.3, { fs: 14, bold: true, color: HEX.accent1 });
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, chartText, { x: 0.5, y: 1.8, w: 6.6, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent2], showTitle: true, title: "Std of the share of questions sent to reasoning, across 5 seeds", titleFontSize: 11, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, showLegend: true, legendPos: "b", legendFontSize: 11 }));
txt(s, "Seeds only reshuffle the validation split; the test set stays fixed. Because τ* is this fragile, gates are compared at equal amounts of reasoning (20% std just 0.4–0.6 pts).", 0.5, 5.8, 6.6, 0.7, { fs: 11, color: MUTED });
const rc = [
  ["What counts as significant", "p < 0.05 in a Welch t-test across 5 seeds, checked against 95% test-set intervals. The sentiment and inference drops hold across seeds, but the test set is too small to confirm them (only 5 sentiment rescues).", HEX.lt2, HEX.accent1],
  ["Limitations", "One backbone and one set of predictions · 17–33 rescue examples for 2,052 features · linear gate only · single-task accuracy gaps (≤ 2 pts) sit inside test noise (±6 pts).", "FBEAE5", CORAL_TXT],
];
rc.forEach(([h, b, f, c], i) => {
  const y = 1.4 + i * 1.5;
  box(s, 7.45, y, 5.38, 1.32, null, { fill: f });
  txt(s, [{ text: h, options: { bold: true, color: c, fontSize: 14, breakLine: true } }, { text: b, options: { fontSize: 11.5 } }], 7.65, y + 0.1, 5.0, 1.15, { fs: 12, valign: "top" });
});
box(s, 7.45, 4.45, 5.38, 1.25, null, { fill: HEX.dk1 });
txt(s, [
  { text: "Takeaway", options: { bold: true, color: "A8DADC", fontSize: 14, breakLine: true } },
  { text: "The learned gate is a cheaper router on familiar task types, but it does not transfer to new formats. Next: a learned + confidence hybrid gate.", options: { color: HEX.lt1, fontSize: 12 } },
], 7.65, 4.5, 5.0, 1.15, { fs: 12, valign: "middle" });
s.addNotes(`[5 · Multi-seed chart and limitations, ~25 s]
On the right, the chart shows how much the chosen threshold changes when we only reshuffle the validation split: up to 37 points on word math. So a single threshold isn't reliable, and we compare gates at equal amounts of reasoning instead.
One caution: the sentiment and inference drops hold across splits, but our test set is too small to confirm them, and differences of one or two points are within noise.

[6 · Takeaway, ~15 s]
So this design gives us results we can trust, because nothing overlaps and we check for luck. What it tells us is that the learned gate is a cheaper router on familiar tasks, but it doesn't transfer to new formats. Next, we'll pair it with the confidence gate as a safety net.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
