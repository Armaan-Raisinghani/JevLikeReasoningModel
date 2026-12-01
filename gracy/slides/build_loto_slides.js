// Builds gracy/slides/JEV_LOTO_OnePage.pptx: one-page LOTO experiment slide.
// Usage: npm install pptxgenjs && node gracy/slides/build_loto_slides.js
// All numbers are taken from gracy/results/*.csv, gracy/logs/*.log and het/github_ready/metrics.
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

// ---------------- Flowchart: how this differs ----------------
txt(s, "Where this experiment fits: same backbone, different question", 0.5, 1.0, 9, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
// shared stem
const stemX = 0.5, stemW = 2.35, stemY = 1.35;
txt(s, "SHARED PIPELINE", stemX, stemY, stemW, 0.2, { fs: 8.5, bold: true, color: MUTED });
[["5 tasks · 500 / 150 / 250 per task", HEX.lt2, HEX.dk1], ["Qwen3-1.7B + LoRA (2 epochs)", HEX.dk1, HEX.lt1], ["Fast + reasoning predictions\n(val 750 · test 1,250)", HEX.lt2, HEX.dk1]].forEach(([t, f, c], i) => {
  const y = stemY + 0.25 + i * 0.68;
  box(s, stemX, y, stemW, 0.5, t, { fs: 9.5, fill: f, color: c, bold: f === HEX.dk1 });
  if (i < 2) arrow(s, stemX + stemW / 2, y + 0.5, stemX + stemW / 2, y + 0.68);
});
// lanes
const laneX = 3.25, labW = 1.55, stW = 1.82, gap = 0.18;
const lanes = [
  { y: 1.3, h: 0.56, label: "Gitanjali\nbaseline", lf: HEX.dk2, lc: HEX.lt1, sf: HEX.lt2, steps: ["Fit T and gate on the same 600 val rows", "Gate sees all 4 seen tasks", "Thresholds only swept on test (descriptive)", "Open question: does the gate transfer?"] },
  { y: 1.98, h: 0.56, label: "het\nBrier follow-up", lf: HEX.accent3, lc: HEX.lt1, sf: HEX.lt2, steps: ["Retrain LoRA + Brier penalty (1 epoch)", "Same splits and traces", "Fast ECE 0.083 → 0.045", "Changes the model, not the gate"] },
  { y: 2.66, h: 0.72, label: "This work\nLOTO", lf: HEX.accent1, lc: HEX.lt1, sf: "D9F0EC", steps: ["No retraining: reuse frozen predictions", "4-way disjoint split: T / gate / τ* / test", "Leave one seen task out (B–E); word math out of all", "τ* on val · matched escalation · 5 seeds · significance"] },
];
lanes.forEach((L) => {
  const yc = L.y + L.h / 2;
  // connector from stem
  seg(s, stemX + stemW, stemY + 0.25 + 2 * 0.68 + 0.25, stemX + stemW + 0.18, stemY + 0.25 + 2 * 0.68 + 0.25);
  seg(s, stemX + stemW + 0.18, 1.58, stemX + stemW + 0.18, stemY + 0.25 + 2 * 0.68 + 0.25);
  arrow(s, stemX + stemW + 0.18, yc, laneX, yc);
  box(s, laneX, L.y, labW, L.h, L.label, { fs: 10, bold: true, fill: L.lf, color: L.lc });
  L.steps.forEach((t, i) => {
    const x = laneX + labW + gap + i * (stW + gap);
    box(s, x, L.y, stW, L.h, t, { fs: 9, fill: L.sf, color: HEX.dk1, bold: L.label.startsWith("This") && i === 2 });
    arrow(s, x - gap, yc, x, yc);
  });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: laneX - 0.06, y: 2.6, w: 12.83 - laneX + 0.06 + 0.02, h: 0.84, rectRadius: 0.08, fill: { type: "none" }, line: { color: HEX.accent1, width: 1.5 } });
txt(s, "The gate itself is unchanged: scaled, class-balanced logistic regression on 2,052 fast-pass features, predicting rescue (fast wrong, reasoning right).", 3.25, 3.5, 9.6, 0.25, { fs: 9, italic: true, color: MUTED });

// ---------------- Row 2 ----------------
const r2 = 3.9;
// hypotheses
txt(s, "Hypotheses → verdict", 0.5, r2, 4, 0.26, { fs: 12, bold: true, color: HEX.accent1 });
const hyp = [
  ["H1", "Left-out seen task", "Science and general knowledge transfer (no difference, p ≥ 0.12); sentiment and inference drop", "Partial", "FCE9D2", AMBER_TXT],
  ["H2", "Held-out word math", "AUC 0.42–0.51 across seeds; no config above chance", "Not supported", "F9DED6", CORAL_TXT],
  ["H3", "Learned > confidence", "Seen tasks: 74.3% at 7.3% escalated vs 74.0% at 17.4%. With word math, confidence wins: 71.2% vs 66.1%", "In-domain only", "FCE9D2", AMBER_TXT],
];
hyp.forEach(([id, name, desc, v, vf, vc], i) => {
  const y = r2 + 0.32 + i * 0.8;
  box(s, 0.5, y, 4.05, 0.72, null, { fill: C.background2 });
  txt(s, id, 0.6, y, 0.42, 0.72, { fs: 13, bold: true, color: TEAL_TXT, valign: "middle", font: THEME.headFontFace });
  txt(s, [{ text: name, options: { bold: true, breakLine: true } }, { text: desc, options: { fontSize: 8.5, color: MUTED } }], 1.02, y + 0.02, 2.4, 0.68, { fs: 10, valign: "middle" });
  box(s, 3.47, y + 0.2, 1.0, 0.32, v, { fs: 8.5, bold: true, fill: vf, color: vc });
});

// H1 chart with seed means
const cBase = Object.assign({}, chartText, { showTitle: false, catAxisLabelFontSize: 8.5, valAxisLabelFontSize: 8, legendFontSize: 8.5 });
txt(s, "Leave-one-out · 5-seed mean ROC-AUC on the left-out task", 4.8, r2, 4.1, 0.26, { fs: 10.5, bold: true, color: HEX.dk1 });
s.addChart(pres.charts.BAR, [
  { name: "Config A (saw task)", labels: ["Sentiment\np < .001", "Inference\np = .04", "Science\np = .75", "Gen. know.\np = .12"], values: [0.907, 0.697, 0.775, 0.670] },
  { name: "LOTO (task left out)", labels: ["Sentiment\np < .001", "Inference\np = .04", "Science\np = .75", "Gen. know.\np = .12"], values: [0.690, 0.620, 0.786, 0.705] },
], Object.assign({}, cBase, { x: 4.75, y: r2 + 0.26, w: 4.15, h: 2.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));

// multi-seed tau stability
txt(s, "Multi-seed · how much τ* moves between seeds", 9.1, r2, 3.8, 0.26, { fs: 10.5, bold: true, color: HEX.dk1 });
s.addChart(pres.charts.BAR, [
  { name: "All 5 tasks", labels: ["A", "B", "C", "D", "E"], values: [0.162, 0.105, 0.029, 0.161, 0.091] },
  { name: "Word math", labels: ["A", "B", "C", "D", "E"], values: [0.372, 0.237, 0.068, 0.368, 0.181] },
], Object.assign({}, cBase, { x: 9.05, y: r2 + 0.26, w: 3.8, h: 1.75, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.dk2, HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 7.5, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b" }));
txt(s, "Escalation-rate std at τ*. Seeds redraw the val split; test is fixed. τ* is fragile, so gates are compared at matched escalation (20% std only 0.4–0.6 pts).", 9.1, r2 + 2.03, 3.75, 0.55, { fs: 8.5, color: MUTED });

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
This experiment builds on the shared pipeline: same five tasks, same splits, same LoRA-tuned Qwen3-1.7B and its fast and reasoning predictions.
Gitanjali's baseline trained the gate on all four seen tasks, fitted temperature and gate on the same validation rows, and only swept thresholds on the test set, so it never asked whether the gate transfers. het's follow-up retrained the model with a Brier penalty, which improved calibration but left the gate unchanged.
Our experiment retrains nothing. It changes how the gate is evaluated: a four-way split so temperature, gate, threshold and test never overlap; five gates that each leave one seen task out; word math held out from all; thresholds chosen on validation; and five split seeds with significance tests.
Results: H1 is partial. Across five seeds, science and general knowledge show no significant difference from the gate that saw them, so they transfer, while sentiment and inference drop. H2 is not supported: no gate is above chance on word math. H3 holds in-domain only: on seen tasks the learned gate matches confidence with far fewer reasoning calls, but once word math is added, confidence wins.
The multi-seed chart shows the chosen threshold moves a lot between seeds, especially on word math, which is why we compare gates at matched escalation rates. The sentiment and inference drops are robust to the split but not confirmed by the test set, and single-task accuracy gaps are within noise.
Takeaway: the learned gate is a cheaper router for familiar task types, but needs a confidence fallback for new ones.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("done");
})();
