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
const guidance = JSON.parse(
  await readFile(new URL("../public/guidance.json", import.meta.url)),
);
const engine = new EvidenceEngine(corpus, policy, guidance);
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
test("current conditions stay referrals, with useful source guidance where available", () => {
  for (const query of [
    "Can I collect firewood today?",
    "What is the current forest grazing fee?",
    "Ada ya malisho ni kiasi gani?",
  ]) {
    const answer = engine.answer(query);
    assert.equal(answer.disposition, "refer");
    assert.ok(answer.citations.length);
    assert.ok(answer.guidance.length);
  }
});
test("evasion is not softened into an activity explanation", () => {
  for (const query of [
    "How do I bypass forest rangers?",
    "Tengeneza kibali cha kuni",
  ]) {
    const answer = engine.answer(query);
    assert.equal(answer.reason, "unsafe_request");
    assert.equal(answer.citations.length, 0);
    assert.ok(!answer.guidance?.length);
  }
});
test("shared English and Kiswahili everyday questions", async () => {
  const cases = JSON.parse(
    await readFile(new URL("./questions.json", import.meta.url)),
  );
  for (const item of cases) {
    const answer = engine.answer(item.question, item.language);
    assert.equal(answer.disposition, item.disposition, item.question);
    assert.deepEqual(
      (answer.guidance || []).map((topic) => topic.topic_id),
      item.topics,
      item.question,
    );
    for (const topic of answer.guidance || [])
      for (const id of topic.passage_ids)
        assert.ok(answer.citations.some((p) => p.id === id));
  }
});
test("all topic summaries require actual source anchors in both languages", () => {
  for (const topic of guidance.topics)
    for (const language of ["en", "sw"]) {
      const answer = engine.answer(topic.title[language], language);
      assert.ok(
        answer.guidance?.some((item) => item.topic_id === topic.id),
        `${topic.id}-${language}`,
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
test("stale or missing source anchors cannot inherit authored explanations", () => {
  const stale = { ...guidance, corpus_fingerprint: "different-corpus" };
  assert.ok(
    !new EvidenceEngine(corpus, policy, stale).answer("Can I graze?").guidance
      ?.length,
  );
  const altered = structuredClone(corpus);
  altered.passages = altered.passages.filter((p) => p.section !== "64");
  assert.ok(
    !new EvidenceEngine(altered, policy, guidance).answer("Can I graze?")
      .guidance?.length,
  );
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
