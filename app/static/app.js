"use strict";
// Review text comes from strangers, so every string reaches the page through textContent or a
// text node. Nothing in this file builds HTML from strings.

const FEELING = { negative: "Unhappy", mixed: "Mixed", positive: "Happy", unclear: "Unclear" };
const PAGE_SIZE = 20;
const MAX_FILE_BYTES = 5 * 1024 * 1024;

const byId = (id) => document.getElementById(id);

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

const percent = (value) => `${Math.round(value * 100)}%`;
const plural = (count, word) => `${count.toLocaleString("en")} ${word}${count === 1 ? "" : "s"}`;

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The server did not answer. Check the connection and try again.");
  }
  if (response.ok) return response;
  let detail = `The server answered with error ${response.status}. Try again in a moment.`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail)) detail = body.detail[0].msg;
  } catch { /* not JSON: keep the general message */ }
  throw new Error(detail);
}

const analyseText = async (text) =>
  (await request("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  })).json();

/* Tabs */

const tabs = [...document.querySelectorAll('[role="tab"]')];

function selectTab(tab) {
  for (const other of tabs) {
    const selected = other === tab;
    other.setAttribute("aria-selected", selected);
    other.tabIndex = selected ? 0 : -1;
    byId(other.getAttribute("aria-controls")).hidden = !selected;
  }
  if (tab.id === "tab-model") loadModelInfo();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = tabs[(index + step + tabs.length) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

/* Shared pieces */

// parts: [{ key, amount }]. The legend repeats every value, so the bar is never the only source.
function sentimentBar(parts, format) {
  const total = parts.reduce((sum, part) => sum + part.amount, 0) || 1;
  const bar = el("div", { class: "bar", "aria-hidden": "true" });
  const legend = el("div", { class: "key" });
  for (const { key, amount } of parts) {
    const share = amount / total;
    const label = `${FEELING[key]} ${format(amount, share)}`;
    legend.append(el("span", {}, el("span", { class: `swatch ${key}` }), label));
    if (amount === 0) continue;
    const segment = el("span", { class: share < 0.12 ? `${key} thin` : key, title: label });
    segment.style.flex = `${share} 1 0`;
    if (share >= 0.12) segment.textContent = percent(share);
    bar.append(segment);
  }
  return el("div", {}, bar, legend);
}

// Underlines the words that moved the prediction. Weak words stay plain, so the eye finds the reasons.
function stitchedText(text, words, className) {
  const paragraph = el("p", { class: className });
  const strongest = Math.max(...words.map((word) => Math.abs(word.weight)), 0.3);
  let position = 0;
  for (const word of words) {
    const strength = Math.abs(word.weight) / strongest;
    if (strength < 0.25) continue;
    paragraph.append(text.slice(position, word.start));
    const direction = word.weight < 0 ? "down" : "up";
    const reading = word.weight < 0 ? "reads as unhappy" : "reads as happy";
    paragraph.append(el(
      "span",
      { class: `word ${direction}${strength > 0.6 ? " strong" : ""}`, title: `${reading} (${word.weight.toFixed(2)})` },
      text.slice(word.start, word.end),
    ));
    position = word.end;
  }
  paragraph.append(text.slice(position));
  return paragraph;
}

const stitchKey = () => el("p", { class: "key" },
  el("span", {}, el("span", { class: "word down" }, "Dashed"), ": reads as unhappy"),
  el("span", {}, el("span", { class: "word up" }, "Solid"), ": reads as happy"));

// One line per clause, because a single clause often covers several aspects.
function mentionList(mentions, opinion, title) {
  const aspectsOf = new Map();
  for (const mention of mentions.filter((m) => m.opinion === opinion)) {
    aspectsOf.set(mention.clause, [...(aspectsOf.get(mention.clause) || []), mention.name]);
  }
  if (!aspectsOf.size) return [];
  return [el("div", {},
    el("h2", {}, title),
    el("ul", { class: "notes" }, ...[...aspectsOf].map(([clause, names]) =>
      el("li", {}, el("strong", {}, [...new Set(names)].join(", ")), `“${clause}”`))))];
}

/* One review */

const VERDICT = {
  negative: "Reads as unhappy",
  mixed: "Reads as mixed",
  positive: "Reads as happy",
};

// The overall label can be happy while a part of the review complains, so the headline says both.
function verdict(result) {
  if (!result.complaints.length) return `${VERDICT[result.sentiment]}.`;
  const names = result.mentions.filter((m) => result.complaints.includes(m.aspect)).map((m) => m.name.toLowerCase());
  return `${VERDICT[result.sentiment]}${result.sentiment === "positive" ? " overall, but" : ","} complains about ${[...new Set(names)].join(", ")}.`;
}

function showOne(result) {
  const target = byId("one-result");
  if (result.sentiment === "unclear") {
    target.replaceChildren(
      el("p", { class: "verdict" }, "This text cannot be read reliably."),
      el("p", { class: "empty" }, `The model knows only ${percent(result.known_words)} of its words. It learned from English clothing reviews, so other languages and topics are outside its reach.`));
    return;
  }
  const parts = ["negative", "mixed", "positive"].map((key) => ({ key, amount: result.probabilities[key] }));
  target.replaceChildren(
    el("p", { class: "verdict" }, verdict(result)),
    sentimentBar(parts, (amount) => percent(amount)),
    el("div", {}, stitchedText(result.text, result.words, "review-text"), stitchKey()),
    ...mentionList(result.mentions, "complaint", "Complaints"),
    ...mentionList(result.mentions, "praise", "Praise"),
    ...mentionList(result.mentions, "neutral", "Also mentioned"),
    ...(result.mentions.length ? [] : [el("p", { class: "empty" }, "No fit, fabric, colour, price, comfort or look is mentioned.")]));
}

async function analyseOne() {
  const text = byId("review").value.trim();
  const error = byId("one-error");
  error.textContent = "";
  if (!text) {
    error.textContent = "Type or paste a review first.";
    byId("review").focus();
    return;
  }
  const button = byId("one-form").querySelector(".primary");
  const result = byId("one-result");
  button.disabled = true;
  button.textContent = "Analysing";
  result.classList.add("busy");
  try {
    showOne(await analyseText(text));
  } catch (problem) {
    error.textContent = problem.message;
  } finally {
    button.disabled = false;
    button.textContent = "Analyse review";
    result.classList.remove("busy");
  }
}

byId("one-form").addEventListener("submit", (event) => {
  event.preventDefault();
  analyseOne();
});
document.querySelectorAll(".example").forEach((button) =>
  button.addEventListener("click", () => {
    byId("review").value = button.textContent;
    analyseOne();
  }));

/* A file of reviews */

function formFor(file) {
  const form = new FormData();
  form.append("file", file);
  const column = byId("column").value.trim();
  if (column) form.append("text_column", column);
  return form;
}

async function analyseFile(file) {
  const error = byId("many-error");
  const status = byId("many-status");
  const buttons = byId("many-form").querySelectorAll("button");
  error.textContent = "";
  if (!file) {
    error.textContent = "Choose a CSV file first, or use the sample file.";
    byId("file").focus();
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    error.textContent = "The file is larger than 5 MB. Split it into smaller files.";
    return;
  }
  buttons.forEach((button) => { button.disabled = true; });
  byId("many-result").classList.add("busy");
  status.textContent = `Analysing ${file.name}`;
  try {
    // The same form is sent again for the download, so later edits of the fields cannot change it.
    const form = formFor(file);
    const data = await (await request("/api/analyze/csv", { method: "POST", body: form })).json();
    status.textContent = fileNotes(file, data);
    showDashboard(data, form);
  } catch (problem) {
    status.textContent = "";
    byId("many-result").replaceChildren();
    error.textContent = problem.message;
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
    byId("many-result").classList.remove("busy");
  }
}

function fileNotes(file, data) {
  const notes = [`${plural(data.summary.reviews, "review")} from ${file.name}, column “${data.text_column}”.`];
  if (data.empty_rows) notes.push(`${plural(data.empty_rows, "row")} without text skipped.`);
  if (data.shortened_rows) notes.push(`${plural(data.shortened_rows, "long review")} cut to 5,000 characters.`);
  return notes.join(" ");
}

function measure(amount, largest, tone) {
  const bar = el("i", { class: tone });
  bar.style.width = `${(amount / largest) * 75}%`;
  return el("div", { class: "measure" }, ...(amount ? [bar] : []), String(amount));
}

function aspectTable(aspects, onPick) {
  const largest = Math.max(...aspects.flatMap((a) => [a.complaint_reviews, a.praise_reviews]), 1);
  const heading = (tone, text) => el("th", { scope: "col" }, el("span", { class: `swatch ${tone}` }), text);
  return el("table", { class: "aspects" },
    el("thead", {}, el("tr", {},
      el("th", { scope: "col" }, "About"), heading("negative", "Complaints"), heading("positive", "Praise"))),
    el("tbody", {}, ...aspects.map((a) => el("tr", {},
      el("th", { scope: "row" }, el("button", {
        type: "button", "aria-label": `Show reviews that complain about ${a.name}`, onclick: () => onPick(a.aspect),
      }, a.name)),
      el("td", {}, measure(a.complaint_reviews, largest, "negative")),
      el("td", {}, measure(a.praise_reviews, largest, "positive"))))));
}

function reviewItem(review, names) {
  const body = el("p", { class: "body" }, review.text);
  const item = el("li", {},
    el("p", { class: "head" },
      el("span", {}, el("span", { class: `swatch ${review.sentiment}` }), FEELING[review.sentiment]),
      ...(review.sentiment === "unclear" ? [] : [el("span", { class: "hint" }, `${percent(review.probabilities.negative)} likely unhappy`)]),
      ...(review.complaints.length ? [el("span", {}, `Complains about ${review.complaints.map((a) => names[a].toLowerCase()).join(", ")}`)] : [])),
    body);
  if (review.sentiment !== "unclear") {
    const button = el("button", { type: "button" }, "Show why");
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        const detail = await analyseText(review.text);
        body.replaceWith(stitchedText(detail.text, detail.words, "body"));
        button.replaceWith(stitchKey());
      } catch (problem) {
        button.disabled = false;
        button.textContent = `${problem.message} Show why`;
      }
    });
    item.append(button);
  }
  return item;
}

function showDashboard(data, form) {
  const { summary, reviews } = data;
  const names = Object.fromEntries(summary.aspects.map((a) => [a.aspect, a.name]));
  const urgent = new Set(summary.most_urgent);

  const option = (value, text) => el("option", { value }, text);
  const feeling = el("select", { id: "filter-feeling" },
    ...(urgent.size ? [option("urgent", "Most urgent")] : []), option("all", "All reviews"),
    ...Object.entries(FEELING).filter(([key]) => summary.sentiment_counts[key]).map(([key, text]) => option(key, text)));
  const aspect = el("select", { id: "filter-aspect" },
    option("", "Anything"),
    ...summary.aspects.map((a) => option(a.aspect, a.name)));
  const title = el("h2", { tabindex: "-1" });
  const list = el("ol", { class: "reviews" });
  const more = el("button", { type: "button" }, "Show more reviews");
  let matches = [];
  let shown = 0;

  function showMore() {
    list.append(...matches.slice(shown, shown + PAGE_SIZE).map((review) => reviewItem(review, names)));
    shown = Math.min(shown + PAGE_SIZE, matches.length);
    more.hidden = shown >= matches.length;
  }

  function applyFilters() {
    matches = reviews
      .filter((review, index) =>
        (feeling.value === "all" || (feeling.value === "urgent" ? urgent.has(index) : review.sentiment === feeling.value))
        && (!aspect.value || review.complaints.includes(aspect.value)))
      .sort((a, b) => b.probabilities.negative - a.probabilities.negative);
    title.textContent = matches.length ? plural(matches.length, "review") + ", most unhappy first" : "No reviews match";
    shown = 0;
    list.replaceChildren();
    list.hidden = !matches.length;
    showMore();
  }

  function pickAspect(key) {
    feeling.value = "all";
    aspect.value = key;
    applyFilters();
    title.focus();
    title.scrollIntoView({ block: "start" });
  }

  const downloadError = el("p", { class: "error", role: "alert" });
  const download = el("button", { type: "button" }, "Download results as CSV");
  download.addEventListener("click", async () => {
    download.disabled = true;
    downloadError.textContent = "";
    try {
      const file = await (await request("/api/analyze/csv?format=csv", { method: "POST", body: form })).blob();
      const url = URL.createObjectURL(file);
      el("a", { href: url, download: "reviews-analysed.csv" }).click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (problem) {
      downloadError.textContent = problem.message;
    } finally {
      download.disabled = false;
    }
  });

  const parts = Object.keys(FEELING)
    .filter((key) => key !== "unclear")
    .map((key) => ({ key, amount: summary.sentiment_counts[key] }));
  const unclear = summary.sentiment_counts.unclear;

  feeling.addEventListener("change", applyFilters);
  aspect.addEventListener("change", applyFilters);
  more.addEventListener("click", showMore);
  byId("many-result").replaceChildren(
    el("div", { class: "dashboard" },
      el("div", {},
        el("h2", {}, "How customers feel"),
        sentimentBar(parts, (amount) => amount.toLocaleString("en")),
        ...(unclear ? [el("p", { class: "hint" }, `${plural(unclear, "review")} could not be read reliably (not English, or too few known words) and ${unclear === 1 ? "is" : "are"} left out of the bar.`)] : [])),
      el("div", {},
        el("h2", {}, "What they write about"),
        summary.aspects.length
          ? el("div", {}, aspectTable(summary.aspects, pickAspect),
            el("p", { class: "hint" }, "Topics come from keywords, so use the counts as a guide. Select a topic to read its complaints."))
          : el("p", { class: "empty" }, "No review mentions fit, fabric, colour, price, comfort or look."))),
    el("div", {},
      el("div", { class: "toolbar" },
        title,
        el("div", {}, el("label", { for: "filter-feeling" }, "Show"), feeling),
        el("div", {}, el("label", { for: "filter-aspect" }, "Complains about"), aspect),
        download),
      downloadError, list, more));
  applyFilters();
}

byId("many-form").addEventListener("submit", (event) => {
  event.preventDefault();
  analyseFile(byId("file").files[0]);
});
byId("use-sample").addEventListener("click", async () => {
  byId("column").value = "";
  byId("file").value = "";
  try {
    const sample = await (await request("/static/sample-reviews.csv")).blob();
    await analyseFile(new File([sample], "sample-reviews.csv", { type: "text/csv" }));
  } catch (problem) {
    byId("many-error").textContent = problem.message;
  }
});

/* About the model */

let modelLoaded = false;

async function loadModelInfo() {
  if (modelLoaded) return;
  const target = byId("model-info");
  try {
    const info = await (await request("/api/model")).json();
    const scores = info.test_metrics;
    const row = (tag, cells) => el("tr", {}, ...cells.map((cell, i) =>
      i === 0 ? el("th", { scope: tag === "head" ? "col" : "row" }, cell) : el(tag === "head" ? "th" : "td", {}, cell)));
    target.replaceChildren(
      el("div", {},
        el("h2", {}, "How often it is right"),
        el("div", { class: "scroll" }, el("table", { class: "figures" },
          el("thead", {}, row("head", ["Class", "Precision", "Recall", "Test reviews"])),
          el("tbody", {}, ...Object.entries(scores.per_class).map(([label, s]) =>
            row("body", [FEELING[label], percent(s.precision), percent(s.recall), s.reviews.toLocaleString("en")]))))),
        el("p", { class: "hint" }, "Precision: of the reviews given this label, how many deserve it. Recall: of the reviews that deserve it, how many are found. Measured on products the model never saw.")),
      el("div", {},
        el("h2", {}, "Where it goes wrong"),
        el("ul", {}, ...info.limitations.map((text) => el("li", {}, text)))),
      el("div", {},
        el("h2", {}, "What it is"),
        el("p", {}, `A linear model (${info.model}) trained on ${info.training_reviews.toLocaleString("en")} star-rated reviews, version ${info.version}. `,
          "Reviews with 1 or 2 stars count as unhappy, 3 as mixed, 4 and 5 as happy. It runs on this server and sends nothing elsewhere. ",
          el("a", { href: "/docs" }, "API reference"))));
    modelLoaded = true;
  } catch (problem) {
    target.replaceChildren(el("p", { class: "error" }, problem.message));
  }
}
