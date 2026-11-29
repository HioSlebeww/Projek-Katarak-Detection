// Helper untuk tests/test_web.py: jalankan preprocessing JavaScript (web/js/preprocess.js) di Node.
// Pemakaian: node preprocess_cli.mjs <in.rgb> <w> <h> <pre.json> <out.rgb>  → stdout: JSON
//   in.rgb/out.rgb = byte RGB mentah; pre.json = metadata preprocessing (tanpa JPEG).
import { readFileSync, writeFileSync } from "node:fs";
import { fundusCheck, preprocessRgb } from "../../web/js/preprocess.js";

const [inPath, w, h, prePath, outPath] = process.argv.slice(2);
const img = { width: +w, height: +h, data: new Uint8Array(readFileSync(inPath)) };
const pre = JSON.parse(readFileSync(prePath, "utf8"));
const out = await preprocessRgb(img, pre, null);
writeFileSync(outPath, out.data);
console.log(JSON.stringify({ width: out.width, height: out.height, check: fundusCheck(img) }));
