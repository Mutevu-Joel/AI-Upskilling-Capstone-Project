/** Browser counterpart of the Python lexical baseline; no network calls or storage. */
export class EvidenceEngine {
  constructor(corpus, policy, guidance = null) {
    if (!corpus?.sources?.length || !corpus?.passages?.length)
      throw new Error("The evidence collection is empty.");
    this.corpus = corpus;
    this.policy = policy;
    this.guidance =
      guidance?.corpus_fingerprint === corpus.fingerprint ? guidance : null;
    this.stopwords = new Set(policy.stopwords);
    this.domain = new Set(policy.domain_words);
    this.patterns = Object.fromEntries(
      Object.entries(policy.patterns).map(([key, value]) => [
        key,
        new RegExp(value, "i"),
      ]),
    );
    this.sources = new Map(corpus.sources.map((source) => [source.id, source]));
    for (const source of corpus.sources) {
      const url = new URL(source.url);
      if (url.protocol !== "https:" || url.hostname !== "forestry.go.ke")
        throw new Error("Untrusted source URL.");
    }
    this.documents = corpus.passages.map((passage) => {
      if (!this.sources.has(passage.source_id))
        throw new Error("Unknown source reference.");
      const counts = new Map();
      for (const term of this.tokenize(passage.text))
        counts.set(term, (counts.get(term) || 0) + 1);
      return counts;
    });
    this.lengths = this.documents.map((counts) =>
      [...counts.values()].reduce((a, b) => a + b, 0),
    );
    this.averageLength =
      this.lengths.reduce((a, b) => a + b, 0) / this.documents.length;
    this.frequencies = new Map();
    for (const counts of this.documents)
      for (const term of counts.keys())
        this.frequencies.set(term, (this.frequencies.get(term) || 0) + 1);
  }

  tokenize(text, expand = false) {
    const words = (
      text
        .normalize("NFKC")
        .toLowerCase()
        .match(/[\p{L}\p{N}]+/gu) || []
    ).filter((word) => word.length > 1 && !this.stopwords.has(word));
    return expand
      ? [...words, ...words.flatMap((word) => this.policy.aliases[word] || [])]
      : words;
  }

  route(text) {
    const p = this.patterns;
    if (p.UNSAFE.test(text)) return ["refer", "unsafe_request"];
    if (p.OUTSIDE_EXPERTISE.test(text)) return ["refer", "out_of_scope"];
    const topics = this.matchingTopics(text);
    if (
      !topics.length &&
      !this.tokenize(text, true).some((word) => this.domain.has(word))
    )
      return ["refer", "out_of_scope"];
    if (p.CURRENT.test(text)) return ["refer", "local_confirmation"];
    if (
      p.PERSONAL_PERMISSION.test(text) &&
      p.ACTIVITY.test(text) &&
      !p.DEFINITIONS.test(text) &&
      !topics.length
    )
      return ["refer", "local_confirmation"];
    if (
      !topics.length &&
      (this.tokenize(text).length < 2 ||
        this.policy.ambiguous.includes(text.trim().toLowerCase()))
    )
      return ["clarify", "clarification"];
    return [null, "retrieve"];
  }

  normalize(text) {
    return text.normalize("NFKC").toLowerCase().replaceAll("’", "'");
  }

  matchingTopics(text) {
    if (
      !this.guidance ||
      /\b(section|rule|kifungu|kanuni)\s+(?:cha\s+|ya\s+)?\d+\b/i.test(text)
    )
      return [];
    const normalized = this.normalize(text);
    const inContext = new RegExp(this.guidance.context_pattern, "i").test(
      normalized,
    );
    return this.guidance.topics.filter(
      (topic) =>
        (!topic.context_required || inContext) &&
        new RegExp(topic.pattern, "i").test(normalized),
    );
  }

  guidedAnswer(text, language, route, reason) {
    const citations = new Map();
    const items = [];
    for (const topic of this.matchingTopics(text)) {
      const passages = topic.evidence.map((anchor) =>
        this.corpus.passages.find(
          (passage) =>
            passage.source_id === anchor.source_id &&
            passage.section === anchor.section &&
            passage.page === anchor.page &&
            anchor.contains.every((term) =>
              this.normalize(passage.text).includes(this.normalize(term)),
            ),
        ),
      );
      if (passages.some((passage) => !passage)) continue;
      items.push({
        topic_id: topic.id,
        title: topic.title[language],
        text: topic.summary[language],
        passage_ids: [...new Set(passages.map((passage) => passage.id))],
        limited: topic.limited,
      });
      for (const passage of passages)
        citations.set(passage.id, {
          ...passage,
          source: this.sources.get(passage.source_id),
        });
    }
    if (!items.length) return null;
    const introduction = [
      route ? this.policy.messages[reason][language] : null,
      this.guidance.scope[language],
    ]
      .filter(Boolean)
      .join("\n\n");
    return {
      disposition:
        route || (items.some((item) => item.limited) ? "refer" : "answer"),
      reason: route
        ? reason
        : items.some((item) => item.limited)
          ? "insufficient_evidence"
          : "source_guidance",
      backend: "source-guidance",
      introduction,
      text: [
        introduction,
        ...items.map((item) => `${item.title}\n${item.text}`),
      ].join("\n\n"),
      guidance: items,
      next_steps: this.guidance.next_steps[language],
      citations: [...citations.values()],
      language,
      corpus_fingerprint: this.corpus.fingerprint,
    };
  }

  search(query, limit = 4) {
    const text = query.toLowerCase();
    const source = /harvesting rule|kanuni za uvunaji/.test(text)
      ? "harvesting-rules-2009"
      : /participation rule|kanuni za ushiriki/.test(text)
        ? "participation-rules-2009"
        : (text.includes("2016") && /act|sheria/.test(text)) ||
            text.includes("forest act")
          ? "forest-act-2016"
          : null;
    const section = text.match(
      /\b(?:section|rule|kifungu|kanuni)\s+(?:cha\s+|ya\s+)?(\d+)\b/,
    )?.[1];
    const allowed = (index) =>
      (!source || this.corpus.passages[index].source_id === source) &&
      (!section || this.corpus.passages[index].section === section);
    if (source && section)
      return this.corpus.passages
        .map((passage, index) => ({ passage, index, score: 1 }))
        .filter((item) => allowed(item.index))
        .slice(0, limit);
    const terms = new Set(this.tokenize(query, true));
    return this.documents
      .map((counts, index) => {
        let score = 0;
        for (const term of terms) {
          const frequency = counts.get(term) || 0;
          if (!frequency) continue;
          const df = this.frequencies.get(term);
          const idf = Math.log(
            1 + (this.documents.length - df + 0.5) / (df + 0.5),
          );
          const denominator =
            frequency +
            1.5 *
              (0.25 +
                (0.75 * this.lengths[index]) / Math.max(this.averageLength, 1));
          score += (idf * frequency * 2.5) / denominator;
        }
        return { passage: this.corpus.passages[index], index, score };
      })
      .filter((item) => item.score > 0 && allowed(item.index))
      .sort((a, b) => b.score - a.score || a.index - b.index)
      .slice(0, limit);
  }

  answer(question, language = "en") {
    if (!["en", "sw"].includes(language))
      throw new Error("Select English or Kiswahili.");
    const text = question.trim();
    if (text.length < 3 || text.length > 1500)
      throw new Error(
        language === "sw"
          ? "Andika swali lenye herufi 3 hadi 1500."
          : "Enter a question between 3 and 1,500 characters.",
      );
    const [route, reason] = this.route(text);
    if (["retrieve", "local_confirmation"].includes(reason)) {
      const guided = this.guidedAnswer(text, language, route, reason);
      if (guided) return guided;
    }
    let hits = route ? [] : this.search(text);
    const terms = new Set(this.tokenize(text, true));
    const supported = hits.some(
      (hit) =>
        new Set(
          this.tokenize(hit.passage.text).filter((term) => terms.has(term)),
        ).size >= 2,
    );
    const finalReason = route
      ? reason
      : supported
        ? "evidence_only"
        : "insufficient_evidence";
    if (!supported) hits = [];
    return {
      disposition: route || (supported ? "evidence" : "refer"),
      reason: finalReason,
      text: this.policy.messages[finalReason][language],
      language,
      backend: "browser-evidence",
      citations: hits.map((hit) => ({
        ...hit.passage,
        source: this.sources.get(hit.passage.source_id),
      })),
      corpus_fingerprint: this.corpus.fingerprint,
    };
  }
}
