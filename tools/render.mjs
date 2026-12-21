// Convert pinned CodeVideoBench scenes to the input format of `ubb import-dense`.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const revision = "dc00c44a3b8719b0b94ef92c34d738aa6d5dea83";
const root = process.env.UBB_HOME || fileURLToPath(new URL("../../ubb-storage/", import.meta.url));
const origin = "https://codevideobench.invalid";
const base = `https://huggingface.co/datasets/code-video-model/CodeVideoBench/resolve/${revision}/Programs`;
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const palette = ["000000", "ff3030", "2080ff", "ffdf20", "30ef70", "e040ff"];
const scenes = {
  robot: {
    id: "robotics_simulation_01_a", source: "main.js", range: [2, 18],
    groups: "[robotRig,person]", names: ["biped", "pedestrian"],
  },
  loft: {
    id: "architectural_cinematics_01", source: "scene.js", range: [0.5, 21],
    groups: "[/^sofa /,/^(floating stair tread|stair wall bracket)/,/^lounge chair/]",
    names: ["sofa", "stair treads and brackets", "lounge chair"],
  },
  ball: {
    id: "physical_grounding_02", source: "scene.js", range: [5, 14],
    groups: "[smallBall,bowlingGroup,bellPivot,seesawPivot,plankPivot]",
    names: ["small ball", "bowling ball", "hanging bell and clapper", "seesaw and cup", "plank"],
  },
};
const hashes = {
  "shared/scene-host.js": "95297ae4db1fdf41405d0da39bbcb94303a46b147785001c185eadc0d1394e04",
  "shared/three.module.js": "39e62f76ce2c8fcb943b6e271679bd64e04edda17baa7c7cc3d217c799f45513",
  "robotics_simulation_01_a/index.html": "862786785d5d3c1b4d722e86025b54a75310a061a606989c8e3badc9d2dc04bb",
  "robotics_simulation_01_a/main.js": "1807074c9e672be0518ef3f94c7f9598954195b7466a257cca9baa755c73664f",
  "robotics_simulation_01_a/selection-adapter.mjs": "aef52ae255a5d5d8e83b80c8cf735533397cc5d3f5b6ee027237e19ced74a954",
  "architectural_cinematics_01/index.html": "a500caccb37a69f6e9ae68c878a22d5e3ea559f8b01a7a5baa34497642d58f21",
  "architectural_cinematics_01/scene.js": "e4895c22ecb10f117b34a7be2cabaac4d058c72d200320586aacf96c345c942d",
  "physical_grounding_02/index.html": "372c278b3c9505c95a9a7cad6584beb5fba509eb51ad2d2786656aacc3cdaa15",
  "physical_grounding_02/scene.js": "b9446768e378388727806beb3543ec8ce18232068d326da413047c7345bf25f7",
};

async function load(path) {
  let bytes;
  if (process.env.CVB_PROGRAMS) {
    bytes = readFileSync(join(process.env.CVB_PROGRAMS, path));
  } else {
    const response = await fetch(`${base}/${path}`, {signal: AbortSignal.timeout(90000)});
    if (!response.ok) throw Error(`${path}: HTTP ${response.status}`);
    bytes = Buffer.from(await response.arrayBuffer());
  }
  assert.equal(sha(bytes), hashes[path], `SHA256 mismatch for ${path}`);
  return bytes.toString();
}

function setup([near, far]) {
  const {THREE, renderer, scene, camera, groups} = window.ubb;
  window.reconstruction.pause();
  const width = 960, height = 544;
  const target = new THREE.WebGLRenderTarget(width, height, {samples: 0});
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const rgba = new Uint8Array(width * height * 4);
  const image = ctx.createImageData(width, height);
  // Unlabelled opaque surfaces keep writing to the depth buffer for occlusion.
  const materials = Array.from({length: groups.length + 1}, (_, id) =>
    new THREE.ShaderMaterial({
      uniforms: {label: {value: id / 255}},
      vertexShader: `varying float depth;
        void main() {
          vec4 p = modelViewMatrix * vec4(position, 1.);
          depth = -p.z;
          gl_Position = projectionMatrix * p;
        }`,
      fragmentShader: `varying float depth;
        uniform float label;
        void main() {
          float z = (${far.toFixed(2)} - depth) / ${(far - near).toFixed(2)};
          gl_FragColor = vec4(label, clamp(z, 0., 1.), 0., 1.);
        }`,
      side: THREE.DoubleSide,
    }));
  scene.traverse(node => {
    if (node.isLine) node.visible = false;
    if (!node.isMesh) return;
    if (node.material.transparent && node.material.opacity < 0.9) node.visible = false;
    let id = 0;
    for (let p = node; p && !id; p = p.parent) {
      id = groups.findIndex(group => group instanceof RegExp ? group.test(p.name) : p === group) + 1;
    }
    node.material = materials[id];
  });
  scene.background = new THREE.Color(0);
  renderer.shadowMap.enabled = false;
  const draw = renderer.render.bind(renderer);
  renderer.render = () => {};
  renderer.setRenderTarget(target);
  window.frame = index => {
    window.reconstruction.seek(index / 24);
    draw(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, rgba);
    const stride = width * 4;
    for (let y = 0; y < height; y++) {
      const start = (height - 1 - y) * stride;
      image.data.set(rgba.subarray(start, start + stride), y * stride);
    }
    ctx.putImageData(image, 0, 0);
    return canvas.toDataURL().split(",")[1];
  };
}

async function render(browser, key) {
  const spec = scenes[key];
  const files = new Map();
  for (const path of Object.keys(hashes)) {
    if (!path.startsWith("shared/") && !path.startsWith(`${spec.id}/`)) continue;
    let body = await load(path);
    if (path === `${spec.id}/${spec.source}`) {
      body += `\nwindow.ubb = {THREE, renderer, scene, camera, groups: ${spec.groups}};`;
    }
    files.set(`${origin}/${path}`, {body, contentType: path.endsWith(".html") ? "text/html" : "text/javascript"});
  }
  const context = await browser.newContext({viewport: {width: 960, height: 544}, serviceWorkers: "block"});
  await context.route("**/*", route => {
    const file = files.get(route.request().url());
    return file ? route.fulfill(file) : route.abort();
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(`${origin}/${spec.id}/index.html`);
  assert.deepEqual(errors, []);
  await page.evaluate(setup, spec.range);
  const dir = join(root, "data", "dense", key);
  mkdirSync(dir, {recursive: true});
  const frames = [];
  for (let i = 0; i < 124; i++) {
    const bytes = Buffer.from(await page.evaluate(t => window.frame(t), i), "base64");
    writeFileSync(join(dir, `id_z${i}.png`), bytes);
    frames.push([null, sha(bytes)]);
  }
  await context.close();
  assert.deepEqual(errors, []);
  assert(new Set(frames.map(f => f[1])).size > 110, `Unexpected lack of motion: ${key}`);
  const meta = {revision, id: spec.id, names: spec.names, range: spec.range,
                palette: palette.slice(0, spec.names.length + 1), frames};
  writeFileSync(join(dir, "render.json"), JSON.stringify(meta));
  console.log(`${spec.id}: ${frames.length} frames in ${dir}`);
}

const keys = process.argv.slice(2);
if (!keys.length) keys.push("robot");
for (const key of keys) assert(Object.hasOwn(scenes, key), "Expected robot, loft or ball");
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const browser = await chromium.launch({executablePath: process.env.CHROME_BIN,
  args: ["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]});
try {
  for (const key of keys) await render(browser, key);
} finally {
  await browser.close();
}
