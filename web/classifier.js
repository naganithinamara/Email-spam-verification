// Browser-side spam scoring. Mirrors src/preprocess.py + sklearn TfidfVectorizer + LinearSVC.
function makeClassifier(M) {
  const index = new Map(M.terms.map((t, i) => [t, i]));
  const stop = new Set(M.stop_words);

  function clean(text) {
    return String(text || "")
      .replace(/<[^>]+>/g, " ")
      .replace(/(https?:\/\/\S+|www\.\S+)/gi, " urltoken ")
      .replace(/\b[\w.+-]+@[\w-]+\.[\w.-]+\b/g, " emailtoken ")
      .toLowerCase()
      .replace(/\d+/g, " numtoken ")
      .replace(/[^a-z\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function features(text) {
    const toks = (clean(text).match(/[a-z]{2,}/g) || []).filter(t => !stop.has(t));
    const counts = new Map();
    const add = g => { const i = index.get(g); if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1); };
    for (let i = 0; i < toks.length; i++) {
      add(toks[i]);
      if (i + 1 < toks.length) add(toks[i] + " " + toks[i + 1]);
    }
    let norm = 0;
    const feats = [];
    for (const [i, tf] of counts) {
      const v = (1 + Math.log(tf)) * M.idf[i];
      feats.push([i, v]); norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    return feats.map(([i, v]) => [i, v / norm]);
  }

  function score(text) {
    const f = features(text);
    let s = M.intercept;
    for (const [i, v] of f) s += v * M.coef[i];
    return s;
  }

  // Which words pushed the score toward spam / ham
  function contributions(text, n = 6) {
    const f = features(text).map(([i, v]) => ({ term: M.terms[i], w: v * M.coef[i] }));
    f.sort((a, b) => b.w - a.w);
    return { spam: f.filter(x => x.w > 0).slice(0, n), ham: f.filter(x => x.w < 0).slice(-n).reverse() };
  }

  return { clean, score, contributions };
}
if (typeof module !== "undefined") module.exports = makeClassifier;
