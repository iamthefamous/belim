// Builds yolo-posture.pptx from assets/data.json (written by make_assets.py).
// Usage: NODE_PATH=node_modules node build_deck.js <path to the pptx skill's scripts/apply_theme.js>

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ASSETS = path.join(__dirname, "assets");
const D = JSON.parse(fs.readFileSync(path.join(ASSETS, "data.json"), "utf8"));
const POSTURES = ["good", "forward_head", "head_down", "side_lean"];
const ROBOFLOW_URL = "universe.roboflow.com/asylbek/posture-yolo";

const THEME = {
  name: "Posture YOLO",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2428", lt1: "FFFFFF", dk2: "12343B", lt2: "EEF4F3",
    accent1: "0F7C78", accent2: "E4572E", accent3: "D99A2B", accent4: "3A7CA5", accent5: "8E4585", accent6: "5C6B73",
    hlink: "0F7C78", folHlink: "3A7CA5",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Catching bad posture with YOLO";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const img = (name) => path.join(ASSETS, name);
const pct = (v) => v.toFixed(2);

pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 1.25, w: 4.6, h: 1.6, fontFace: THEME.headFontFace,
      fontSize: 38, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.8, fontFace: THEME.headFontFace,
      fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "YOLO posture detection · final project", options: { x: 0.5, y: 5.22, w: 5, h: 0.28, fontSize: 10,
      color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.28, fontSize: 10, color: C.accent6, align: "right" },
});

function chip(slide, label, x, y, color, opts = {}) {
  const w = opts.w || 0.16 + label.length * 0.085;
  slide.addText(label, {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x, y, w, h: 0.28, fill: { color }, color: C.background1,
    fontSize: opts.fontSize || 11, bold: true, align: "center", valign: "middle", margin: 0, isTextBox: true,
    objectName: `chip ${label}`,
  });
  return w;
}

function classChip(slide, name, x, y) {
  return chip(slide, name, x, y, D.class_colors[name]);
}

function framedImage(slide, file, x, y, w, h, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - 0.06, y: y - 0.06, w: w + 0.12, h: h + 0.12, rectRadius: 0.08,
    fill: { color: C.background2 }, line: { color: C.background2 }, objectName: `${name} frame` });
  slide.addImage({ path: img(file), x, y, w, h, objectName: name, altText: name });
}

function stat(slide, value, label, x, y, w, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.15, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: `stat ${label}` });
  slide.addText(value, { x: x + 0.2, y: y + 0.1, w: w - 0.4, h: 0.6, fontFace: THEME.headFontFace, fontSize: 30, bold: true,
    color, margin: 0, isTextBox: true, objectName: `stat value ${label}` });
  slide.addText(label, { x: x + 0.2, y: y + 0.7, w: w - 0.4, h: 0.35, fontSize: 12, color: C.text1, margin: 0,
    isTextBox: true, objectName: `stat label ${label}` });
}

// 1. Title
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("FINAL PROJECT · YOLO OBJECT DETECTION", { x: 0.5, y: 0.75, w: 4.6, h: 0.3, fontSize: 11, bold: true,
    charSpacing: 2, color: "8FC1B5", margin: 0, isTextBox: true, objectName: "kicker" });
  s.addText("Catching bad posture with YOLO", { placeholder: "title" });
  s.addText("Sitting posture, detected live from a laptop webcam", { x: 0.5, y: 2.95, w: 4.4, h: 0.7,
    fontSize: 16, color: C.background2, margin: 0, isTextBox: true, objectName: "subtitle" });
  let x = 0.5;
  for (const name of POSTURES) x += classChip(s, name, x, 3.95) + 0.1;
  framedImage(s, D.hero_image, 5.4, 0.95, 4.1, 3.075, "test prediction");
  s.addText("Trained model on an unseen test photo", { x: 5.4, y: 4.15, w: 4.1, h: 0.3, fontSize: 11, color: "8FC1B5",
    margin: 0, isTextBox: true, objectName: "hero caption" });
  s.addNotes("I built a YOLO model that watches a laptop webcam and detects four sitting postures. " +
    "This is the trained model on a test photo it never saw. Together with Belim, our posture-reminder app, it makes up our final project.");
}

// 2. Problem
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Hours at a laptop bend us forward", { placeholder: "title" });
  const points = [
    ["The problem", "Forward head, slouching and looking down at a phone (“text neck”) strain the neck over hours."],
    ["The idea", "The webcam that is already there can watch posture and warn early. No wearables."],
    ["The task", "One YOLO model finds the person and labels the posture, live on a laptop CPU."],
  ];
  points.forEach(([head, body], i) => {
    const y = 1.35 + i * 1.12;
    s.addText(head, { x: 0.5, y, w: 4.2, h: 0.32, fontFace: THEME.headFontFace, fontSize: 16, bold: true, color: C.accent1,
      margin: 0, isTextBox: true, objectName: `point head ${i}` });
    s.addText(body, { x: 0.5, y: y + 0.34, w: 4.2, h: 0.75, fontSize: 14, color: C.text1, margin: 0, valign: "top",
      isTextBox: true, objectName: `point body ${i}` });
  });
  POSTURES.forEach((p, i) => {
    const x = 5.15 + (i % 2) * 2.25, y = 1.35 + Math.floor(i / 2) * 1.8;
    framedImage(s, D.class_examples[p], x, y, 2.05, 1.54, `example ${p}`);
    classChip(s, p, x + 0.08, y + 0.08);
  });
  s.addNotes("Long sitting sessions slowly pull us into bad postures. Instead of a wearable, the webcam can watch. " +
    "These are my four posture classes from the same camera setup: good, forward head, head down and side lean.");
}

// 3. Dataset
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  const sc = D.split_counts;
  s.addText(`${sc.train + sc.valid + sc.test} photos from 6 camera setups`, { placeholder: "title" });
  const sessions = [
    ["s1", "Front", "about 60 cm, room light", "train"],
    ["s2", "From left", "turned 30–45°, hoodie", "train"],
    ["s3", "From right", "closer, hood up", "train"],
    ["s4", "From above", "laptop raised, new light", "valid"],
    ["s5", "Front, far", "about 90 cm, new wall", "test"],
    ["s6", "Mixed", "holds of 10; light, angle, clothes vary", "train"],
  ];
  const splitColor = { train: C.accent1, valid: C.accent4, test: C.accent2 };
  sessions.forEach(([id, name, detail, split], i) => {
    const w = 1.37, x = 0.5 + i * (w + 0.156);
    framedImage(s, D.sessions[id], x, 1.35, w, w * 0.75, `session ${id}`);
    chip(s, split, x + 0.07, 1.42, splitColor[split]);
    s.addText(`${id} · ${name}`, { x, y: 2.5, w, h: 0.28, fontSize: 13, bold: true, color: C.text1, margin: 0,
      isTextBox: true, objectName: `session name ${id}` });
    s.addText(detail, { x, y: 2.78, w, h: 0.5, fontSize: 11, color: C.accent6, margin: 0, valign: "top", isTextBox: true,
      objectName: `session detail ${id}` });
  });
  stat(s, `${sc.train} · ${sc.valid} · ${sc.test}`, "train · valid · test", 0.5, 3.45, 2.9, C.accent1);
  stat(s, "8", "per posture in s1–s5", 3.55, 3.45, 2.9, C.accent3);
  stat(s, String(D.session_counts.s6), "in s6, no head down", 6.6, 3.45, 2.9, C.accent4);
  s.addText("Split by whole setup, so near-identical frames never sit in both train and test.", { x: 0.5, y: 4.72,
    w: 9, h: 0.3, fontSize: 12, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "split note" });
  s.addNotes("All photos are of me, taken with a small capture script: press 1 to 4 for a posture and it saves one photo a second. " +
    "Each session changes the camera perspective. Sessions 1 to 3 train the model, session 4 validates, and session 5, " +
    `farther away with a new background, is the test set. Session 6 adds ${D.session_counts.s6} training photos, taken in holds of ten ` +
    "with the light, angle and clothes changed between holds; it has no head down. Splitting by session keeps near-duplicate " +
    "frames out of the test set.");
}

// 4. Annotation
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Boxes in Roboflow: pre-filled, then checked", { placeholder: "title" });
  const steps = [
    ["Capture", "Posture key 1–4 sets each photo’s class folder."],
    ["Pre-fill", "Pretrained YOLO11n draws the person box."],
    ["Check", "Every photo reviewed; photos that miss their posture removed."],
    ["Roboflow", "Uploaded with session splits; version 2 exported as YOLOv11, no extra augmentation."],
  ];
  steps.forEach(([head, body], i) => {
    const y = 1.35 + i * 0.92;
    s.addText(String(i + 1), { shape: pres.shapes.OVAL, x: 0.5, y, w: 0.42, h: 0.42, fill: { color: C.accent1 },
      color: C.background1, fontSize: 14, bold: true, align: "center", valign: "middle", margin: 0, isTextBox: true,
      objectName: `step number ${i + 1}` });
    s.addText([
      { text: head, options: { bold: true, color: C.text2, breakLine: true } },
      { text: body, options: { color: C.text1 } },
    ], { x: 1.1, y: y - 0.04, w: 3.8, h: 0.85, fontSize: 14, valign: "top", margin: 0, isTextBox: true,
      objectName: `step text ${i + 1}` });
  });
  framedImage(s, D.annotation_example, 5.25, 1.35, 4.25, 3.19, "annotated photo");
  s.addText(`Dataset: ${ROBOFLOW_URL}`, { x: 5.25, y: 4.68, w: 4.25, h: 0.3, fontSize: 11, color: C.accent1, margin: 0,
    hyperlink: { url: `https://${ROBOFLOW_URL}` }, isTextBox: true, objectName: "roboflow link" });
  s.addNotes(`Drawing ${D.split_counts.train + D.split_counts.valid + D.split_counts.test} boxes by hand is slow, so the boxes ` +
    "were pre-filled. The posture class comes from the capture folder, and a pretrained YOLO draws the person box. Every photo " +
    "was then checked, and photos that did not show their posture were removed. The dataset lives in Roboflow with its train, " +
    "valid and test split. Version 1 also had a phone class; version 2 drops it to focus on the four postures.");
}

// 5. Training
{
  const t = D.training;
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(`YOLO11n trained on a laptop CPU in ${Math.round(t.minutes)} min`, { placeholder: "title" });
  const a = t.augmentation;
  const rows = [
    ["Model", "YOLO11n, COCO-pretrained (2.6 M parameters)"],
    ["Image size", `${t.imgsz} px`],
    ["Epochs", `${t.epoch.length} of ${t.epochs_limit} (early stop, patience ${t.patience})`],
    ["Batch", String(t.batch)],
    ["Hardware", `Intel i5-1235U CPU, ${t.minutes} min`],
    ["Augmentation", `mosaic ${a.mosaic}, HSV (h ${a.hsv_h}, s ${a.hsv_s}, v ${a.hsv_v}), translate ${a.translate}, ` +
      `scale ${a.scale}, flip left-right ${a.fliplr}; mosaic off for the last ${a.close_mosaic} epochs`],
  ];
  s.addTable(rows.map(([k, v]) => [
    { text: k, options: { bold: true, color: C.text2, fill: { color: THEME.colors.lt2 } } },
    { text: v, options: { color: C.text1 } },
  ]), { x: 0.5, y: 1.35, w: 4.5, colW: [1.3, 3.2], fontSize: 12, valign: "middle", margin: 0.06,
    border: { type: "solid", pt: 0.75, color: "D5DFDD" }, objectName: "training settings" });
  s.addChart(pres.charts.LINE, [{ name: "Validation mAP50", labels: t.epoch.map(String), values: t.val_map50 }], {
    x: 5.3, y: 1.3, w: 4.2, h: 3.6, showTitle: true, title: "Validation mAP50 by epoch", titleFontSize: 13,
    titleColor: C.text2, titleFontFace: "+mn-lt", chartColors: [THEME.colors.accent1], lineSize: 2, lineDataSymbol: "none",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", catAxisLabelFrequency: 10, catAxisLabelRotate: 0,
    catAxisLabelColor: C.accent6, valAxisLabelColor: C.accent6, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, valGridLine: { color: "D5DFDD", size: 0.5 },
    catGridLine: { style: "none" }, showLegend: false, objectName: "validation curve",
  });
  s.addNotes(`I fine-tuned the smallest YOLO11 model from COCO weights at ${t.imgsz} pixels. Training ran on this laptop's CPU ` +
    `and stopped early after ${t.epoch.length} epochs. Augmentation is the Ultralytics default: mosaic, color jitter, ` +
    "translation, scaling and horizontal flips. Flipping is safe because side lean covers both sides.");
}

// 6. Results
{
  const r = D.test;
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(`Unseen test setup: mAP50 ${pct(r.map50)}`, { placeholder: "title" });
  stat(s, pct(r.map50), "test mAP50", 0.5, 1.35, 2.1, C.accent1);
  stat(s, pct(r.map50_95), "test mAP50-95", 2.8, 1.35, 2.1, C.accent4);
  stat(s, `${r.posture_correct}/${r.posture_total}`, "photos, right posture", 5.1, 1.35, 2.1, C.accent3);
  stat(s, `${Math.round(r.inference_ms)} ms`, "per photo on the CPU", 7.4, 1.35, 2.1, C.accent5);
  const present = POSTURES.filter((c) => r.per_class[c]);
  s.addChart(pres.charts.BAR, [{ name: "mAP50", labels: present, values: present.map((c) => r.per_class[c].map50) }], {
    x: 0.5, y: 2.7, w: 9, h: 2.35, barDir: "col", showTitle: true, title: "mAP50 per class (test setup)",
    titleFontSize: 13, titleColor: C.text2, titleFontFace: "+mn-lt", chartColors: present.map((c) => D.class_colors[c]),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11,
    dataLabelColor: C.text1, dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1.25, valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, catAxisLabelColor: C.text1,
    catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, showLegend: false, barGapWidthPct: 60,
    objectName: "per class map50",
  });
  s.addNotes(`On session 5, a setup the model never trained on, mAP50 is ${pct(r.map50)} and mAP50-95 is ${pct(r.map50_95)}. ` +
    `Counting the top posture per photo, ${r.posture_correct} of ${r.posture_total} photos are right. ` +
    `Inference takes about ${Math.round(r.inference_ms)} ms per image on the CPU.`);
}

// 7. Errors
{
  const r = D.test;
  const wrong = r.per_image.filter((p) => p.truth !== p.pred);
  const byPred = {};
  wrong.forEach((p) => { byPred[p.pred] = (byPred[p.pred] || 0) + 1; });
  const top = Object.entries(byPred).sort((a, b) => b[1] - a[1])[0];
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(top ? `${top[1]} of ${wrong.length} mistakes say \u201c${top[0]}\u201d` : "No posture mistakes on the test setup",
    { placeholder: "title" });

  const cols = [...POSTURES, "missed"];
  const header = [{ text: "true \u2193 / pred \u2192", options: { bold: true, fontSize: 10, color: C.accent6 } },
    ...cols.map((c) => ({ text: c.replace("_", " "), options: { bold: true, fontSize: 10, color: C.text2, align: "center" } }))];
  const tint = (v, max) => {
    if (!v) return "FFFFFF";
    const f = 0.25 + 0.75 * (v / max);
    const base = [0x0f, 0x7c, 0x78];
    return base.map((b) => Math.round(255 - (255 - b) * f).toString(16).padStart(2, "0")).join("").toUpperCase();
  };
  const body = POSTURES.map((t) => {
    const counts = cols.map((p) => r.per_image.filter((x) => x.truth === t && x.pred === p).length);
    const max = Math.max(1, ...counts);
    return [{ text: t.replace("_", " "), options: { bold: true, fontSize: 11, color: C.text2 } },
      ...counts.map((v) => ({ text: String(v), options: { align: "center", fontSize: 13, bold: v > 0,
        color: v / max > 0.6 ? THEME.colors.lt1 : THEME.colors.dk1, fill: { color: tint(v, max) } } }))];
  });
  s.addTable([header, ...body], { x: 0.5, y: 1.4, w: 5.1, colW: [1.1, 0.8, 0.8, 0.8, 0.8, 0.8], rowH: 0.5,
    valign: "middle", margin: 0.04, border: { type: "solid", pt: 0.75, color: "D5DFDD" }, objectName: "posture confusion" });
  s.addText(`Top posture per test photo (confidence \u2265 0.25). Right: ${r.posture_correct} of ${r.posture_total}.`,
    { x: 0.5, y: 4.05, w: 5.1, h: 0.5, fontSize: 11, color: C.accent6, margin: 0, valign: "top", isTextBox: true,
      objectName: "matrix note" });

  D.failure_examples.forEach((f, i) => {
    const y = 1.35 + i * 1.9;
    framedImage(s, f.file, 5.95, y, 2.2, 1.65, `failure ${i}`);
    s.addText([
      { text: "true", options: { fontSize: 10, color: C.accent6, breakLine: true } },
      { text: f.truth, options: { fontSize: 13, bold: true, color: D.class_colors[f.truth] || C.text1, breakLine: true } },
      { text: "predicted", options: { fontSize: 10, color: C.accent6, breakLine: true } },
      { text: f.pred, options: { fontSize: 13, bold: true, color: D.class_colors[f.pred] || C.accent6 } },
    ], { x: 8.3, y, w: 1.2, h: 1.65, valign: "middle", margin: 0, isTextBox: true, objectName: `failure caption ${i}` });
  });
  s.addNotes("This table counts the top posture the model gives each test photo. On the far setup with a new background, " +
    "forward head is now always right and good mostly right, but forward head has become the fallback: every head-down photo " +
    "is read as forward head. Head down has the fewest training photos, because session 6 added none.");
}

// 8. Demo and next steps
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Live demo, then Belim", { placeholder: "title" });
  const demo = [
    ["ByteTrack tracking", "keeps one ID per person across frames"],
    ["Bad-posture timer", "how long the current bad posture has lasted"],
  ];
  demo.forEach(([head, body], i) => {
    s.addText([
      { text: head, options: { bold: true, color: C.background1, breakLine: true } },
      { text: body, options: { color: C.background2 } },
    ], { x: 0.5, y: 2.75 + i * 0.6, w: 4.6, h: 0.55, fontSize: 14, margin: 0, valign: "top", isTextBox: true,
      objectName: `demo feature ${i}` });
  });
  s.addText("python demo.py --source 0", { x: 0.5, y: 4.7, w: 4.6, h: 0.32, fontFace: "Courier New", fontSize: 12,
    color: "8FC1B5", margin: 0, isTextBox: true, objectName: "demo command" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.5, y: 0.9, w: 4.0, h: 3.9, rectRadius: 0.1, fill: { color: "1C4A52" },
    line: { color: "1C4A52" }, objectName: "next card" });
  s.addText("Limits and next steps", { x: 5.8, y: 1.1, w: 3.4, h: 0.4, fontFace: THEME.headFontFace, fontSize: 18,
    bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "next title" });
  s.addText([
    { text: `Session 6 lifted right postures on the far test setup from 9 to ${D.test.posture_correct} of ${D.test.posture_total}.`,
      options: { bullet: true, breakLine: true } },
    { text: "Head down has the fewest photos and is read as forward head: more head-down photos would help most.",
      options: { bullet: true, breakLine: true } },
    { text: "Belim, the other half of the final project, compares this model with BlazePose landmarks + rules on the same test set.",
      options: { bullet: true } },
  ], { x: 5.8, y: 1.6, w: 3.45, h: 3.0, fontSize: 14, color: C.background2, paraSpaceAfter: 8, valign: "top",
    margin: 0, isTextBox: true, objectName: "next list" });
  s.addNotes("Now the live demo on the webcam: tracking keeps an ID per person, and a timer shows how long a bad posture has lasted. " +
    `The main limit is the data: one person, ${D.split_counts.train + D.split_counts.valid + D.split_counts.test} photos, ` +
    "and head down only in the first five sessions. " +
    "In Belim, the other half of our final project, I compare this model with a pose-landmark approach on the same test set.");
}

(async () => {
  const out = path.join(__dirname, "yolo-posture.pptx");
  await pres.writeFile({ fileName: out });
  const applyThemePath = process.argv[2];
  if (!applyThemePath) throw new Error("Pass the path to the pptx skill's scripts/apply_theme.js");
  const { applyTheme } = require(applyThemePath);
  await applyTheme(out, THEME);
  console.log(`wrote ${out}`);
})();
