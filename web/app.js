import { EvidenceEngine } from "./engine.js";

const $ = (selector) => document.querySelector(selector);
let engine;
const language = () => $("#language").value;
const examples = {
  en: {
    honey:
      "What does section 49 of the 2016 forest Act say about honey and CFA agreements?",
    cfa: "What does the 2016 forest Act say about forming a community forest association?",
    medicinal:
      "What does the 2016 forest Act say about collection of medicinal herbs?",
    local: "Can I collect firewood in Karura today?",
  },
  sw: {
    honey:
      "Kifungu cha 49 cha Sheria ya Misitu ya 2016 kinasema nini kuhusu asali?",
    cfa: "Sheria ya Misitu ya 2016 inasema nini kuhusu kuanzisha chama cha jamii cha msitu?",
    medicinal:
      "Sheria ya Misitu ya 2016 inasema nini kuhusu ukusanyaji wa mitishamba?",
    local: "Naweza kukusanya kuni msituni leo?",
  },
};
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function sourceLink(source, page) {
  const anchor = node(
    "a",
    language() === "sw" ? "Soma hati ya chanzo" : "Read the original PDF",
  );
  const url = new URL(source.url);
  if (url.protocol !== "https:" || url.hostname !== "forestry.go.ke")
    throw new Error("Untrusted source link.");
  if (page) url.hash = `page=${page}`;
  anchor.href = url.href;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}
function renderSources() {
  const register = $("#source-register");
  register.replaceChildren();
  for (const source of engine.corpus.sources) {
    const card = node("article", undefined, "source-card");
    card.append(
      node(
        "p",
        `${source.publisher} · checked ${source.checked_on}`,
        "eyebrow",
      ),
      node("h2", source.title),
      node("p", source.version),
      node("p", source.notes, "warning"),
      node("p", `Expert review: ${source.review_status}`),
      sourceLink(source),
    );
    const details = node("details");
    details.append(
      node("summary", "Integrity & reuse"),
      node("p", `SHA-256: ${source.sha256}`),
      node("p", source.reuse_notes),
    );
    card.append(details);
    register.append(card);
  }
}
function renderAnswer(answer) {
  const sw = answer.language === "sw";
  $("#results").hidden = false;
  $("#result-title").textContent =
    answer.disposition === "evidence"
      ? sw
        ? "Vifungu vinavyoweza kuhusiana"
        : "Relevant source evidence"
      : answer.disposition === "clarify"
        ? sw
          ? "Tafadhali fafanua swali"
          : "Let’s clarify your question"
        : sw
          ? "Thibitisha katika ofisi husika"
          : "Confirm with the responsible office";
  $("#answer-text").textContent = answer.text;
  const citations = $("#citations");
  citations.replaceChildren();
  answer.citations.forEach((passage, index) => {
    const card = node("article", undefined, "citation");
    const heading = node("header");
    heading.append(
      node("h3", passage.source.title),
      node("span", String(index + 1).padStart(2, "0"), "source-number"),
    );
    card.append(
      heading,
      node(
        "p",
        `PDF page ${passage.page} · section/rule ${passage.section} · source review: ${passage.source.review_status}`,
        "source-meta",
      ),
      node("blockquote", passage.text),
      sourceLink(passage.source, passage.page),
    );
    const details = node("details");
    details.append(
      node(
        "summary",
        sw ? "Toleo na utambulisho wa kifungu" : "Version & passage provenance",
      ),
      node("p", passage.source.version),
      node("p", passage.source.notes),
      node("p", passage.id),
    );
    card.append(details);
    citations.append(card);
  });
  $("#result-meta").textContent =
    `${sw ? "Ushahidi pekee" : "Evidence only"} · ${answer.reason} · corpus ${answer.corpus_fingerprint.slice(0, 12)} · no AI-generated legal interpretation`;
}
document.querySelectorAll("[data-view]").forEach((button) =>
  button.addEventListener("click", () => {
    document.querySelectorAll(".view").forEach((view) => {
      view.hidden = view.id !== `view-${button.dataset.view}`;
    });
    document.querySelectorAll("[data-view]").forEach((item) => {
      item.classList.toggle("active", item === button);
      item.removeAttribute("aria-current");
    });
    button.setAttribute("aria-current", "page");
  }),
);
document.querySelectorAll("[data-example]").forEach((button) =>
  button.addEventListener("click", () => {
    $("#question").value = examples[language()][button.dataset.example];
    $("#question").focus();
  }),
);
$("#clear-results").addEventListener("click", () => {
  $("#results").hidden = true;
  $("#citations").replaceChildren();
  $("#question").value = "";
  $("#question").focus();
});
$("#language").addEventListener("change", () => {
  document.documentElement.lang = language();
  if (engine) {
    $("#disclaimer").textContent = engine.policy.disclaimer[language()];
    renderSources();
  }
  $("#search-button").textContent =
    language() === "sw" ? "Tafuta ushahidi" : "Find evidence";
  $("#question").placeholder =
    language() === "sw"
      ? "Kwa mfano, Sheria ya Misitu ya 2016 inasema nini kuhusu CFA?"
      : "For example, what does the 2016 forest Act say about community forest associations?";
  $("#results").hidden = true;
});
$("#question-form").addEventListener("submit", (event) => {
  event.preventDefault();
  $("#error").hidden = true;
  if (!engine) return;
  try {
    renderAnswer(engine.answer($("#question").value, language()));
  } catch (error) {
    $("#error").textContent = error.message;
    $("#error").hidden = false;
  }
});
async function checkedJSON(path, expected) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok)
    throw new Error(
      "The evidence collection could not be loaded. Please retry.",
    );
  const bytes = await response.arrayBuffer();
  const checksum = [
    ...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
  ]
    .map((value) => value.toString(16).padStart(2, "0"))
    .join("");
  if (checksum !== expected)
    throw new Error("Evidence integrity check failed. Search is disabled.");
  return JSON.parse(new TextDecoder().decode(bytes));
}
try {
  const response = await fetch("./data/manifest.json", { cache: "no-cache" });
  if (!response.ok) throw new Error("The evidence manifest is unavailable.");
  const manifest = await response.json();
  const [corpus, policy] = await Promise.all([
    checkedJSON("./data/corpus.json", manifest.sha256["corpus.json"]),
    checkedJSON("./data/policy.json", manifest.sha256["policy.json"]),
  ]);
  if (
    corpus.fingerprint !== manifest.corpus_fingerprint ||
    corpus.passages.length !== manifest.passage_count
  )
    throw new Error("Inconsistent evidence manifest.");
  engine = new EvidenceEngine(corpus, policy);
  $("#passage-count").textContent = String(corpus.passages.length);
  $("#source-count").textContent = String(corpus.sources.length);
  $("#disclaimer").textContent = policy.disclaimer[language()];
  renderSources();
  $("#search-button").disabled = false;
  $("#search-button").textContent = "Find evidence";
} catch (error) {
  $("#error").textContent = error.message;
  $("#error").hidden = false;
  $("#search-button").textContent = "Evidence unavailable";
}
