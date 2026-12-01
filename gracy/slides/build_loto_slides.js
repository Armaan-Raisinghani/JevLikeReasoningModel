// Builds gracy/slides/JEV_LOTO_Experiment.pptx (3 slides: summary, LOTO protocol, multi-seed & significance).
// Usage: npm install pptxgenjs && node gracy/slides/build_loto_slides.js
// All numbers are taken from gracy/results/*.csv and gracy/logs/*.log.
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


// ================= ONE-SLIDE SUMMARY (13.33 x 7.5) =================
pres.addSection({ title: "LOTO experiment" });
let s = pres.addSlide({ sectionTitle: "LOTO experiment" });
s.background = { color: HEX.lt1 };

// ---- header
txt(s, "LOTO EXPERIMENT · JEV", 0.5, 0.22, 6, 0.25, { fs: 11, bold: true, color: HEX.accent1 });
s.addText("Does a learned escalation gate generalise to tasks it never saw?", { x: 0.5, y: 0.45, w: 12.3, h: 0.5, isTextBox: true, margin: 0, fontSize: 24, bold: true, color: HEX.dk1, fontFace: THEME.headFontFace });
txt(s, "Setup: Qwen3-1.7B + LoRA · Configs B–E each leave one seen task out of gate training (A = all 4) · word math held out from every gate · val per task 30 / 75 / 45 (temp / gate / τ*) · test 1,250", 0.5, 0.98, 12.3, 0.3, { fs: 10.5, color: MUTED });

// ---- hypotheses column
const colTop = 1.33;
txt(s, "Hypotheses  →  verdict", 0.5, colTop, 4, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
const hyp = [
  ["H1", "Seen-task transfer", "A gate trained on 3 of 4 tasks ranks rescues on the 4th as well as Config A", "Partial", "FCE9D2", AMBER_TXT],
  ["H2", "Held-out word math", "The gate transfers to 5-option arithmetic it never trained on", "Not supported", "F9DED6", CORAL_TXT],
  ["H3", "Learned > confidence", "Beats 1 − max p at the same reasoning budget", "In-domain only", "FCE9D2", AMBER_TXT],
];
hyp.forEach(([id, name, desc, v, vf, vc], i) => {
  const y = colTop + 0.33 + i * 0.72;
  box(s, 0.5, y, 4.0, 0.64, null, { fill: C.background2 });
  txt(s, id, 0.62, y, 0.45, 0.64, { fs: 14, bold: true, color: TEAL_TXT, valign: "middle", font: THEME.headFontFace });
  txt(s, [{ text: name, options: { bold: true, breakLine: true } }, { text: desc, options: { fontSize: 9.5, color: MUTED } }], 1.07, y + 0.03, 2.2, 0.58, { fs: 10.5, valign: "middle" });
  box(s, 3.3, y + 0.15, 1.1, 0.34, v, { fs: 9.5, bold: true, fill: vf, color: vc });
});
txt(s, "H0: the learned gate is no better than Config A / chance / confidence.", 0.5, colTop + 2.5, 4.0, 0.25, { fs: 9, italic: true, color: MUTED });

// ---- architecture flowchart
const ax0 = 4.8;
txt(s, "Architecture", ax0, colTop, 4, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
txt(s, "FIT · validation only", ax0, colTop + 0.32, 3, 0.2, { fs: 8.5, bold: true, color: MUTED });
const fy = colTop + 0.55, fh = 0.5, fw = 1.42, fg = 0.26;
const fit = [["val_temp\n→ temperature T", "FBF1D3", HEX.dk1], ["val_gate_train\n→ rescue label y", "D9F0EC", HEX.dk1], ["2,052 features\nfrom fast pass", HEX.lt2, HEX.dk1], ["Scaler + LogReg\n(balanced BCE)", HEX.dk2, HEX.lt1], ["val_thresh\n→ choose τ*", "F9DED6", HEX.dk1]];
fit.forEach(([t, f, c], i) => {
  const x = ax0 + i * (fw + fg);
  box(s, x, fy, fw, fh, t, { fs: 9.5, fill: f, color: c, bold: f === HEX.dk2 });
  if (i < fit.length - 1) arrow(s, x + fw, fy + fh / 2, x + fw + fg, fy + fh / 2);
});
s.addShape(pres.shapes.LINE, { x: ax0, y: fy + fh + 0.12, w: 8.03, h: 0, line: { color: "D5DCE2", width: 0.75, dashType: "dash" } });
txt(s, "ROUTE · test time", ax0, fy + fh + 0.17, 3, 0.2, { fs: 8.5, bold: true, color: MUTED });
const ry = fy + fh + 0.42, rh = 0.62;
const route = [["Question\n+ options", 0.95, HEX.lt2, HEX.dk1], ["Qwen3-1.7B\n+ LoRA\nfast pass", 1.2, HEX.dk1, HEX.lt1], ["max p · margin · entropy\n· #options · h ∈ ℝ²⁰⁴⁸", 1.95, HEX.lt2, HEX.dk1], ["gate score\ns = P(rescue)", 1.15, HEX.dk2, HEX.lt1]];
let rx = ax0;
route.forEach(([t, w, f, c]) => {
  box(s, rx, ry, w, rh, t, { fs: 9.5, fill: f, color: c, bold: f !== HEX.lt2 });
  arrow(s, rx + w, ry + rh / 2, rx + w + 0.2, ry + rh / 2);
  rx += w + 0.2;
});
s.addShape(pres.shapes.DIAMOND, { x: rx, y: ry - 0.04, w: 0.92, h: rh + 0.08, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
txt(s, "s ≥ τ*?", rx, ry - 0.04, 0.92, rh + 0.08, { fs: 9.5, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
const ox = rx + 1.12, ow = 12.83 - ox;
seg(s, rx + 0.92, ry + rh / 2, rx + 1.0, ry + rh / 2);
seg(s, rx + 1.0, ry + 0.08, rx + 1.0, ry + rh - 0.08);
arrow(s, rx + 1.0, ry + 0.08, ox, ry + 0.08, HEX.accent2);
arrow(s, rx + 1.0, ry + rh - 0.08, ox, ry + rh - 0.08, HEX.accent3);
box(s, ox, ry - 0.12, ow, 0.38, "yes: reason (≤256 tok)", { fs: 8.5, fill: "F9DED6" });
box(s, ox, ry + rh - 0.26, ow, 0.38, "no: fast answer", { fs: 8.5 });
txt(s, [
  { text: "y = 1[fast wrong ∧ reasoning right]   ·   ", options: {} },
  { text: "τ* = lowest escalation with val acc ≥ always-reason − 3 pts   ·   ", options: {} },
  { text: "baseline: s = 1 − max p", options: { color: CORAL_TXT } },
], ax0, ry + rh + 0.17, 8.03, 0.26, { fs: 9.5, font: "Cambria", color: HEX.dk1 });

// ---- results row
const yR = 4.12, chH = 1.92, chW = 4.0;
const xs = [0.5, 4.67, 8.83];
const panelTitle = ["H1 · Rescue ROC-AUC on the left-out task", "H2 · Rescue ROC-AUC on word math (0.5 = chance)", "H3 · Seen tasks: accuracy (%) at matched escalation"];
panelTitle.forEach((t, i) => txt(s, t, xs[i], yR, chW, 0.25, { fs: 10.5, bold: true, color: HEX.dk1 }));
const cBase = Object.assign({}, chartText, { showTitle: false, catAxisLabelFontSize: 9, valAxisLabelFontSize: 8, legendFontSize: 8.5 });
s.addChart(pres.charts.BAR, [
  { name: "Config A (all 4)", labels: ["Sentiment", "Inference", "Science", "Gen. know."], values: [0.808, 0.743, 0.830, 0.624] },
  { name: "LOTO (left out)", labels: ["Sentiment", "Inference", "Science", "Gen. know."], values: [0.676, 0.670, 0.842, 0.664] },
], Object.assign({}, cBase, { x: xs[0], y: yR + 0.25, w: chW, h: chH, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));
s.addChart(pres.charts.BAR, [
  { name: "AUC", labels: ["A", "B", "C", "D", "E"], values: [0.460, 0.468, 0.424, 0.477, 0.536] },
], Object.assign({}, cBase, { x: xs[1], y: yR + 0.25, w: chW, h: chH, barDir: "col", barGapWidthPct: 55, chartColors: [HEX.dk2, HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8.5, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0.3, valAxisMaxVal: 0.6, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: false }));
s.addChart(pres.charts.LINE, [
  { name: "Learned (A)", labels: ["10%", "20%", "30%", "40%"], values: [74.4, 75.3, 76.0, 76.6] },
  { name: "Confidence", labels: ["10%", "20%", "30%", "40%"], values: [73.3, 74.7, 75.1, 76.7] },
  { name: "Random", labels: ["10%", "20%", "30%", "40%"], values: [72.6, 73.1, 73.7, 74.2] },
], Object.assign({}, cBase, { x: xs[2], y: yR + 0.25, w: chW, h: chH, chartColors: [HEX.dk2, HEX.accent2, HEX.accent3], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5, valAxisMinVal: 72, valAxisMaxVal: 77.5, valAxisMajorUnit: 1, showLegend: true, legendPos: "b" }));
const verdicts = [
  [{ text: "Science and general knowledge transfer; ", options: {} }, { text: "inference does not", options: { bold: true, color: CORAL_TXT } }, { text: " (AUC drop p = 0.04 over seeds): it holds 47.7% of rescues, so τ* collapses to 0.87.", options: {} }],
  [{ text: "No gate is above chance (95% CIs include 0.5; C is below). E reaches 59.2% only by escalating 95.6%, ", options: {} }, { text: "like the confidence gate.", options: { bold: true, color: CORAL_TXT } }],
  [{ text: "Seen tasks: 74.3% at 7.3% escalated vs 74.0% at 17.4% (", options: {} }, { text: "2.4× fewer calls", options: { bold: true, color: TEAL_TXT } }, { text: "). All 5: confidence wins, 71.2% vs 66.1%.", options: {} }],
];
verdicts.forEach((v, i) => txt(s, v, xs[i], yR + chH + 0.27, chW, 0.5, { fs: 9.5 }));

// ---- limitations + takeaway
const yL = 6.92;
box(s, 0.5, yL - 0.05, 8.15, 0.5, null, { fill: C.background2 });
txt(s, [
  { text: "Limitations  ", options: { bold: true, color: CORAL_TXT } },
  { text: "Small threshold pools (135–180 questions, 10–19 rescues), so τ* is noisy across 5 seeds · 17–33 rescue labels for 2,052 features · one backbone and cached predictions · linear gate only · reasoning fixed at 256 tokens · no per-question paired test yet (see slide 3)" },
], 0.62, yL - 0.05, 7.95, 0.5, { fs: 9, valign: "middle" });
box(s, 8.83, yL - 0.05, 4.0, 0.5, null, { fill: HEX.dk1 });
txt(s, [
  { text: "Takeaway  ", options: { bold: true, color: "A8DADC" } },
  { text: "A cheaper router on familiar tasks, not across task formats. Next: hybrid learned + confidence gate.", options: { color: HEX.lt1 } },
], 8.95, yL - 0.05, 3.8, 0.5, { fs: 9.5, valign: "middle" });

s.addNotes(`[~2 min]
This experiment asks whether our learned gate, the classifier that decides when the model should reason, works on a task it never saw.
Setup: we train five gates. Config A sees all four seen tasks; B to E each leave one out. Word math is held out from all of them. Validation is split three ways, with no overlap, for temperature, gate training and threshold choice; the test set is used only at the end.
Architecture: during fitting, we calibrate a temperature, label each question as a rescue (fast wrong, reasoning right), extract 2,052 features from the fast pass, train a balanced logistic regression, and choose tau-star. At test time, one fast pass gives the features, the gate scores the chance of a rescue, and the model reasons only if the score clears tau-star. The baseline is the confidence gate.
Results. H1 is partial: science and general knowledge transfer, but inference does not. It holds almost half of all rescues, so without it the threshold collapses and the gate never escalates.
H2 is not supported: on word math every gate is at or below chance. Config E only looks good because it escalates almost everything, which is what the confidence gate does too.
H3 holds in-domain only: on seen tasks the learned gate matches confidence with 2.4 times fewer reasoning calls, but once word math is included, confidence wins.
Limitations: small validation pools, few rescue labels, one backbone and a linear gate.
Takeaway: a learned gate is a cheaper router on familiar tasks, but it needs a confidence fallback for unfamiliar ones. That hybrid is our next experiment.`);


// ---------- shared header for wide slides ----------
function wideHeader(sl, kicker, title) {
  sl.background = { color: HEX.lt1 };
  txt(sl, kicker, 0.5, 0.22, 8, 0.25, { fs: 11, bold: true, color: HEX.accent1 });
  sl.addText(title, { x: 0.5, y: 0.45, w: 12.3, h: 0.5, isTextBox: true, margin: 0, fontSize: 24, bold: true, color: HEX.dk1, fontFace: THEME.headFontFace });
  txt(sl, "JEV · LOTO gate generalisation", 0.5, 7.15, 6, 0.22, { fs: 9, color: MUTED });
}

// =========================================================
// SLIDE 2 · LOTO protocol
// =========================================================
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
wideHeader(s, "LOTO PROTOCOL", "How leave-one-task-out isolates what the gate has learned");

// left: idea
txt(s, "One configuration, step by step", 0.5, 1.2, 5.6, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
const steps = [
  ["1", "Remove one seen task from every validation slice", "temperature, gate training and threshold choice never see it"],
  ["2", "Fit the gate on the remaining three tasks", "same 2,052 features, same balanced logistic regression"],
  ["3", "Evaluate on the removed task's 250 test questions", "against Config A, whose gate did see that task"],
];
steps.forEach(([n, h, b], i) => {
  const y = 1.58 + i * 0.68;
  s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.05, w: 0.36, h: 0.36, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
  txt(s, n, 0.5, y + 0.05, 0.36, 0.36, { fs: 12, bold: true, color: HEX.lt1, align: "center", valign: "middle" });
  txt(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: b, options: { fontSize: 10, color: MUTED } }], 1.0, y, 5.1, 0.6, { fs: 11.5 });
});
txt(s, "Two kinds of “unseen”", 0.5, 3.7, 5.6, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
const kinds = [
  ["Left-out seen task (B–E)", "Unseen by the gate only. The LoRA backbone was fine-tuned on all four seen tasks, so its hidden states already encode them.", "D9F0EC"],
  ["Word math (all configs)", "Unseen by both the backbone and the gate: a new format (5 options, arithmetic). This is the harder test.", "F9DED6"],
];
kinds.forEach(([h, b, f], i) => {
  const x = 0.5 + i * 2.85;
  box(s, x, 4.05, 2.7, 1.25, null, { fill: f });
  txt(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: b, options: { fontSize: 10, color: HEX.dk1 } }], x + 0.15, 4.12, 2.4, 1.12, { fs: 11.5, valign: "top" });
});
txt(s, "Control: rerunning on the untuned backbone lowers left-out AUC further (sentiment 0.35, inference 0.45, science 0.60), so part of the transfer comes from LoRA, not the gate.", 0.5, 5.45, 5.6, 0.7, { fs: 10, italic: true, color: MUTED });

// right: per-config table
txt(s, "What each gate actually trained on (seed 2026)", 6.45, 1.2, 6.4, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
const pt = [
  [hdr("Cfg"), hdr("Left out"), hdr("Temp / gate / τ* n", { align: "center" }), hdr("Rescues gate / τ*", { align: "center" }), hdr("T fast", { align: "center" }), hdr("τ* learned", { align: "center" }), hdr("τ* conf.", { align: "center" })],
  [cell("A", { bold: true, color: HEX.dk2 }), cell("—"), cell("120 / 299 / 180", { align: "center" }), cell("33 / 19", { align: "center" }), cell("3.53", { align: "center" }), cell("0.65", { align: "center" }), cell("0.42", { align: "center" })],
  [cell("B", { bold: true, color: TEAL_TXT }), cell("Sentiment"), cell("90 / 224 / 135", { align: "center" }), cell("31 / 18", { align: "center" }), cell("3.77", { align: "center" }), cell("0.31", { align: "center" }), cell("0.43", { align: "center" })],
  [cell("C", { bold: true, color: TEAL_TXT }), cell("Inference"), cell("90 / 224 / 135", { align: "center" }), cell("17 / 10", { align: "center", bold: true, color: CORAL_TXT }), cell("3.26", { align: "center" }), cell("0.87", { align: "center", bold: true, color: CORAL_TXT }), cell("0.54", { align: "center" })],
  [cell("D", { bold: true, color: TEAL_TXT }), cell("Science"), cell("90 / 224 / 135", { align: "center" }), cell("26 / 15", { align: "center" }), cell("3.52", { align: "center" }), cell("0.40", { align: "center" }), cell("0.32", { align: "center" })],
  [cell("E", { bold: true, color: TEAL_TXT }), cell("Gen. know."), cell("90 / 225 / 135", { align: "center" }), cell("25 / 14", { align: "center" }), cell("3.58", { align: "center" }), cell("0.40", { align: "center" }), cell("0.42", { align: "center" })],
];
s.addTable(pt, tblOpts(6.45, 1.55, 6.38, [0.5, 1.05, 1.35, 1.2, 0.68, 0.85, 0.75], 0.34));
txt(s, "Temperatures stay in a narrow band (3.26–3.77), so calibration is not what breaks transfer. The number of rescue examples is: C has the fewest, and the strictest threshold.", 6.45, 3.88, 6.38, 0.5, { fs: 10.5 });
txt(s, "Leakage guarantees, asserted in code", 6.45, 4.55, 6.4, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
s.addText(bullets([
  "Val, test and the three val slices are disjoint by SHA-256 ID (1 duplicate general-knowledge row dropped → 74 gate rows)",
  "Left-out task and word math never enter temperature, gate or threshold fitting",
  "Temperatures refit per configuration; original gate reproduced (coef diff 6.5e-6, holdout acc 0.887)",
], 10.5), { x: 6.45, y: 4.88, w: 6.38, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
s.addNotes(`[~60 s]
This slide explains the leave-one-task-out protocol in detail. For each configuration we remove one seen task from every validation slice, fit the gate on the other three, and then test on the removed task, comparing against Config A, whose gate did see it.
One subtlety: there are two kinds of unseen. A left-out seen task is unseen by the gate only. The backbone's LoRA was fine-tuned on all four seen tasks, so it already represents them. Word math is unseen by both, which makes it the harder test. Our untuned-backbone control shows transfer gets worse without LoRA, so some of the transfer comes from the backbone, not the gate.
The table shows what each gate actually saw. Config C, without inference, has only 17 rescue examples to learn from and 10 to set the threshold, which is why its threshold jumps to 0.87. Every partition is checked in code for overlap and leakage.`);

// =========================================================
// SLIDE 3 · Multi-seed + significance
// =========================================================
s = pres.addSlide({ sectionTitle: "LOTO experiment" });
wideHeader(s, "MULTI-SEED ROBUSTNESS & SIGNIFICANCE", "Which differences are real? Five split seeds plus test-set intervals");

box(s, 0.5, 1.15, 6.05, 1.25, null, { fill: C.background2 });
txt(s, [
  { text: "What the 5 seeds change", options: { bold: true, color: HEX.accent1, breakLine: true } },
  { text: "Seeds 2026–2030 redraw the 30 / 75 / 45 validation split, so temperature, gate and τ* are refit each time. Test set and backbone stay fixed. ", options: {} },
  { text: "Seed spread therefore measures sensitivity to the split, not test-set noise.", options: { bold: true } },
], 0.68, 1.2, 5.75, 1.15, { fs: 10.5, valign: "middle" });
box(s, 6.78, 1.15, 6.05, 1.25, null, { fill: C.background2 });
txt(s, [
  { text: "What counts as a significant difference", options: { bold: true, color: HEX.accent1, breakLine: true } },
  { text: "One that is unlikely to come from chance (p < 0.05, or a 95% interval that excludes no-difference). We check both noise sources: a Welch t-test across seeds, and a 95% test-set CI for AUC (Hanley–McNeil). On 250 questions an accuracy is only known to about ±6 pts.", options: {} },
], 6.95, 1.2, 5.75, 1.15, { fs: 10.5, valign: "middle" });

const sig = [
  [hdr("Comparison (rescue ROC-AUC)"), hdr("5-seed mean ± sd", { align: "center" }), hdr("Δ", { align: "center" }), hdr("p (seeds)", { align: "center" }), hdr("Test 95% CI, seed 2026", { align: "center" }), hdr("Reading", { align: "center" })],
  [cell("Sentiment: B vs A"), cell("0.690 ± 0.057 vs 0.907 ± 0.057", { align: "center" }), cell("−0.22", { align: "center" }), cell("0.0003", { align: "center", bold: true }), cell("0.41–0.94 vs 0.58–1.00 (5 rescues)", { align: "center" }), pill("Robust to split; test too small", "part")],
  [cell("Inference: C vs A"), cell("0.620 ± 0.059 vs 0.697 ± 0.032", { align: "center" }), cell("−0.08", { align: "center" }), cell("0.04", { align: "center", bold: true }), cell("0.58–0.76 vs 0.66–0.83", { align: "center" }), pill("Borderline real drop", "part")],
  [cell("Science: D vs A"), cell("0.786 ± 0.054 vs 0.775 ± 0.056", { align: "center" }), cell("+0.01", { align: "center" }), cell("0.75", { align: "center" }), cell("0.72–0.96 vs 0.71–0.95", { align: "center" }), pill("No difference: transfers", "yes")],
  [cell("Gen. know.: E vs A"), cell("0.705 ± 0.032 vs 0.670 ± 0.034", { align: "center" }), cell("+0.04", { align: "center" }), cell("0.12", { align: "center" }), cell("0.54–0.79 vs 0.50–0.75", { align: "center" }), pill("No difference: transfers", "yes")],
  [cell("Word math vs 0.5 (A–E)"), cell("0.42 – 0.51", { align: "center" }), cell("≤ +0.01", { align: "center" }), cell("A .02 · B .02 · C <.001 · D .06 · E .53", { align: "center" }), cell("all include 0.5 except C (0.35–0.50)", { align: "center" }), pill("Never above chance", "no")],
];
s.addTable(sig, tblOpts(0.5, 2.6, 12.33, [2.15, 2.6, 0.75, 2.25, 2.55, 2.03], 0.36));

// tau stability chart
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, chartText, {
  x: 0.5, y: 4.95, w: 6.05, h: 2.15, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
  chartColors: [HEX.dk2, HEX.accent2], showTitle: true, title: "Escalation-rate std at τ* across 5 seeds", titleFontSize: 10.5,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 9, valAxisLabelFontSize: 8,
  showLegend: true, legendPos: "r", legendFontSize: 9,
}));
txt(s, "What this means for the claims", 6.78, 5.0, 6.05, 0.28, { fs: 12, bold: true, color: HEX.accent1 });
s.addText(bullets([
  [{ text: "τ* is unstable ", options: { bold: true } }, { text: "(escalation can swing by up to 37 pts on word math), so fixed-threshold accuracies are fragile. Matched-escalation accuracy is stable: 20% std is 0.4–0.6 pts overall." }],
  [{ text: "Accuracy gaps on one task ", options: { bold: true } }, { text: "(−2.2 to +0.4 pts at 20%) are well inside ±6-pt test noise. Only ROC-AUC differences carry the H1 and H2 verdicts." }],
  [{ text: "Missing: ", options: { bold: true } }, { text: "a paired McNemar test on per-question outputs (stage5_test.json) would settle the accuracy comparisons." }],
], 10.5), { x: 6.78, y: 5.32, w: 6.05, h: 1.8, isTextBox: true, margin: 0, valign: "top" });
s.addNotes(`[~60 s]
How do we know which differences are real? A difference is significant if it is unlikely to come from chance, which we take as p below 0.05 or a 95% interval that excludes no difference. There are two sources of chance here.
First, the validation split. We reran everything with five seeds, which redraw the 30/75/45 split and refit the temperature, gate and threshold. The test set stays fixed, so this spread only tells us about split sensitivity. A Welch t-test across seeds shows the sentiment and inference drops are real with respect to the split, while science and general knowledge show no difference, meaning they transfer.
Second, the test set itself. With only 5 sentiment rescues, the test confidence intervals are huge, so the sentiment drop can't be confirmed on this test set. For word math, every interval includes 0.5 except Config C, so the correct claim is never above chance.
The chart shows the threshold is unstable across seeds, especially on word math, which is why we rely on matched-escalation comparisons. Accuracy gaps of a couple of points on one task are within test noise. A paired per-question test is the next step.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
