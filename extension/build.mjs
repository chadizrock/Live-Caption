// build.mjs - assembles the ready-to-load extension folder in ./dist
//   npm install && node build.mjs     ->  then in Edge: edge://extensions > Load unpacked > dist
import { build } from 'esbuild';
import { copyFileSync, cpSync, existsSync, mkdirSync, readdirSync, rmSync, statSync } from 'node:fs';

const OUT = 'dist';
rmSync(OUT, { recursive: true, force: true });
mkdirSync(`${OUT}/ort`, { recursive: true });

// 1. plain files
cpSync('src', OUT, { recursive: true, filter: (p) => !p.endsWith('asr-worker.js') });

// 2. the Whisper worker, bundled together with Transformers.js
await build({
  entryPoints: ['src/asr-worker.js'],
  outfile: `${OUT}/asr-worker.js`,
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  minify: true,
  external: ['onnxruntime-node', 'sharp'],
  logLevel: 'info',
});

// 3. ONNX Runtime's WebAssembly files must ship inside the extension (extensions cannot load remote code)
const dirs = ['node_modules/onnxruntime-web/dist',
              'node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist'];
const ortDir = dirs.find((d) => existsSync(d));
if (!ortDir) throw new Error('onnxruntime-web was not installed - run "npm install" first');
let copied = 0;
for (const f of readdirSync(ortDir)) {
  if (/^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f)) {
    copyFileSync(`${ortDir}/${f}`, `${OUT}/ort/${f}`);
    copied++;
  }
}
if (!copied) throw new Error(`no ort-wasm files found in ${ortDir}`);

const size = (p) => (statSync(p).size / 1e6).toFixed(1);
console.log(`\nBuilt ${OUT}/  (worker ${size(`${OUT}/asr-worker.js`)} MB, ${copied} runtime files)`);
