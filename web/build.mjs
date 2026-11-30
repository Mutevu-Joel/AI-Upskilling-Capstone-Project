import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.dirname(fileURLToPath(import.meta.url));
const manifest = JSON.parse(
  await readFile(path.join(root, "public/manifest.json"), "utf8"),
);
for (const [file, checksum] of Object.entries(manifest.sha256)) {
  const bytes = await readFile(path.join(root, "public", file));
  if (createHash("sha256").update(bytes).digest("hex") !== checksum) {
    throw new Error(`Public data checksum mismatch: ${file}`);
  }
}
await mkdir(path.join(root, "dist"), { recursive: true });
for (const file of ["index.html", "styles.css", "app.js", "engine.js"]) {
  await cp(path.join(root, file), path.join(root, "dist", file));
}
await cp(path.join(root, "public"), path.join(root, "dist/data"), {
  recursive: true,
});
await writeFile(path.join(root, "dist/.nojekyll"), "");
await writeFile(
  path.join(root, "dist/robots.txt"),
  "User-agent: *\nDisallow: /\n",
);
console.log(
  `Built browser evidence app: ${manifest.passage_count} verified passages. No model or secrets bundled.`,
);
