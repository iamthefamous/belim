// Builds belim.pptx from the HTML pitch deck in pitch/, so the two always show the same slides.
// Chrome prints pitch/index.html to PDF (its print styles give one 16:9 slide per page), pdftoppm turns
// each page into a PNG, and every PNG becomes one full-slide picture.
// Usage: CHROME=<chrome or chromium binary> NODE_PATH=node_modules node build_deck.js
// Needs pdftoppm (poppler-utils).

const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const JSZip = require("jszip");
const pptxgen = require("pptxgenjs");

const HTML = path.join(__dirname, "pitch", "index.html");
const OUT = path.join(__dirname, "belim.pptx");
const chrome = process.env.CHROME || "chromium";

// The slide names come from each <section aria-label="..."> and become the pictures' alt text.
const slideNames = [...fs.readFileSync(HTML, "utf8").matchAll(/<section class="slide[^"]*" aria-label="([^"]+)"/g)]
  .map((m) => m[1]);

const work = fs.mkdtempSync(path.join(os.tmpdir(), "belim-deck-"));
try {
  const pdf = path.join(work, "deck.pdf");
  execFileSync(chrome, ["--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
    "--virtual-time-budget=3000", `--print-to-pdf=${pdf}`, `file://${HTML}`], { stdio: "ignore" });
  execFileSync("pdftoppm", ["-png", "-r", "160", pdf, path.join(work, "slide")], { stdio: "ignore" });
  const pages = fs.readdirSync(work).filter((f) => f.endsWith(".png")).sort();
  if (pages.length !== slideNames.length) {
    throw new Error(`printed ${pages.length} pages but index.html has ${slideNames.length} slides`);
  }

  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in, the same 16:9 as the HTML deck
  pres.title = "Belim: posture coaching with the webcam you already have";
  pres.author = "Aidar Nasirov, Asylbek Zhunusov, Emir Sakiev, Kairat Kubatov";
  pages.forEach((page, i) => {
    pres.addSlide().addImage({ path: path.join(work, page), x: 0, y: 0, w: 13.333, h: 7.5,
      altText: slideNames[i], objectName: slideNames[i] });
  });
  pres.write({ outputType: "nodebuffer" })
    .then((buf) => JSZip.loadAsync(buf))
    .then(async (zip) => {
      // Folder entries in the zip stop OneDrive and SharePoint from opening or co-editing the deck,
      // so only the files are copied. JSZip's remove() on a folder would delete its files too.
      const files = new JSZip();
      for (const entry of Object.values(zip.files).filter((e) => !e.dir)) {
        files.file(entry.name, await entry.async("nodebuffer"), { createFolders: false });
      }
      return files.generateAsync({ type: "nodebuffer", compression: "DEFLATE" });
    })
    .then((buf) => {
      fs.writeFileSync(OUT, buf);
      fs.rmSync(work, { recursive: true, force: true });
      console.log(`wrote ${OUT} (${pages.length} slides)`);
    });
} catch (err) {
  fs.rmSync(work, { recursive: true, force: true });
  throw err;
}
