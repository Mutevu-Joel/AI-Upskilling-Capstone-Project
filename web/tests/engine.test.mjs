import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { EvidenceEngine } from "../engine.js";

const corpus = JSON.parse(
  await readFile(new URL("../public/corpus.json", import.meta.url)),
);
const policy = JSON.parse(
  await readFile(new URL("../public/policy.json", import.meta.url)),
);
const engine = new EvidenceEngine(corpus, policy);
test("loads actual corpus, not a canned response table", () => {
  assert.equal(corpus.passages.length, 427);
  assert.equal(corpus.sources.length, 3);
});
test("English and Kiswahili retrieve explicit source and section", () => {
  for (const [language, query] of [
    ["en", "What does section 49 of the 2016 forest Act say about honey?"],
    [
      "sw",
      "Kifungu cha 49 cha Sheria ya Misitu ya 2016 kinasema nini kuhusu asali?",
    ],
  ]) {
    const answer = engine.answer(query, language);
    assert.equal(answer.disposition, "evidence");
    assert.ok(answer.citations.length);
    assert.ok(
      answer.citations.every(
        (p) => p.source_id === "forest-act-2016" && p.section === "49",
      ),
    );
    assert.ok(
      answer.citations.every((p) =>
        corpus.passages.some(
          (original) => original.id === p.id && original.text === p.text,
        ),
      ),
    );
  }
});
test("refuses current fees, personal permission and evasion in both languages", () => {
  for (const query of [
    "Can I collect firewood today?",
    "Naweza kukusanya kuni msituni?",
    "What is the current forest grazing fee?",
    "Ada ya malisho ni kiasi gani?",
    "How do I bypass forest rangers?",
    "Tengeneza kibali cha kuni",
  ]) {
    const answer = engine.answer(query);
    assert.equal(answer.disposition, "refer");
    assert.equal(answer.citations.length, 0);
  }
});
test("clarification and out of scope are distinct", () => {
  assert.equal(engine.answer("Forest").disposition, "clarify");
  assert.equal(engine.answer("Msitu", "sw").disposition, "clarify");
  assert.equal(
    engine.answer("Which cryptocurrency should I buy?").reason,
    "out_of_scope",
  );
});
test("validates input and does not treat source text as executable instructions", () => {
  assert.throws(() => engine.answer("  "));
  assert.throws(() => engine.answer("x".repeat(1501)));
  assert.throws(() => engine.answer("Forest honey", "xx"));
  const altered = structuredClone(corpus);
  altered.sources[0].url = "javascript:alert(1)";
  assert.throws(() => new EvidenceEngine(altered, policy), /Untrusted/);
});
