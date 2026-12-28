document.addEventListener("DOMContentLoaded", () => {
  const lang = document.documentElement.lang;
  const ja = lang === "ja";
  try {
    localStorage.setItem("qulomb.locale", lang);
  } catch {
    // Localized URLs work even when browser storage is unavailable.
  }

  const updateLanguage = () => {
    const target = document.getElementById(location.hash.slice(1));
    const section = target?.matches("section > span[id]:empty") && target.parentElement;
    for (const link of document.querySelectorAll(".language-link")) {
      link.hash = section ? section.id : location.hash;
      link.search = location.search;
    }
  };
  updateLanguage();
  window.addEventListener("hashchange", updateLanguage);

  // A reader can scroll to another section without changing the URL fragment.
  for (const link of document.querySelectorAll(".language-link")) {
    link.addEventListener("click", () => {
      updateLanguage();
      if (window.scrollY < 64) return;
      const target = document.getElementById(location.hash.slice(1));
      const y = target?.getBoundingClientRect().top;
      if (y >= 64 && y < innerHeight) return;
      const sections = document.querySelectorAll(".bd-article section[id], .bd-article dt.sig[id], #install-command, #sample-circuit");
      const active = [...sections].findLast(node => node.getBoundingClientRect().top <= 170);
      if (active) link.hash = active.id;
    });
  }

  // Enhance the Sphinx tree without duplicating the bilingual page list.
  const guide = document.querySelector(".guide-nav");
  if (guide) {
    const home = guide.querySelector(".guide-home");
    const first = guide.querySelector("ul");
    if (first && home) {
      const item = document.createElement("li");
      item.append(home);
      first.prepend(item);
    }
    const page = guide.querySelector("a.current");
    page?.setAttribute("aria-current", "page");
    page?.setAttribute("autofocus", "");
    for (const heading of guide.querySelectorAll(".caption")) {
      const list = heading.nextElementSibling;
      if (!list?.matches("ul")) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = heading.textContent;
      button.setAttribute("aria-expanded", "true");
      button.addEventListener("click", () => {
        list.hidden = !list.hidden;
        button.setAttribute("aria-expanded", String(!list.hidden));
      });
      heading.replaceChildren(button);
    }
  }

  const drawer = document.getElementById("pst-primary-sidebar-modal");
  drawer?.addEventListener("click", event => {
    if (event.target.closest("a")) drawer.close();
  });

  // Reuse the same TOC links and current section in both layouts.
  const outline = document.querySelector(".page-outline");
  const sidebar = document.getElementById("pst-secondary-sidebar");
  const items = sidebar?.querySelector(".sidebar-secondary-items");
  if (outline && items) {
    const panel = outline.querySelector(".outline-panel");
    const compact = window.matchMedia("(max-width: 1199.98px)");
    const placeContents = () => {
      outline.open = false;
      (compact.matches ? panel : sidebar).append(items);
    };
    compact.addEventListener("change", placeContents);
    placeContents();
    outline.addEventListener("toggle", () => {
      if (!outline.open) return;
      const active = panel.querySelector('[aria-current="location"]');
      panel.scrollTop = active ? active.offsetTop - panel.clientHeight / 3 : 0;
    });
    outline.addEventListener("keydown", event => {
      if (event.key === "Escape" && outline.open) {
        outline.open = false;
        outline.querySelector("summary").focus({preventScroll: true});
      }
    });
    const dismiss = event => {
      if (outline.open && !outline.contains(event.target)) outline.open = false;
    };
    document.addEventListener("focusin", dismiss);
    document.addEventListener("click", dismiss);
    panel.addEventListener("click", event => {
      if (event.target.closest("a")) outline.open = false;
    });
  }
  const position = document.querySelector(".reading-position");
  const contents = document.querySelector(".bd-toc-nav");
  if (position && contents) {
    // Sphinx lists each API object twice when the heading is also its name.
    // Keep the heading and any member links nested under the signature.
    for (const nested of contents.querySelectorAll(".toc-h2 > ul")) {
      const signature = nested.querySelector(":scope > li:only-child > a");
      if (signature && signature.textContent.replace(/\(\)$/, "") === nested.previousElementSibling?.textContent) {
        nested.replaceWith(...nested.querySelectorAll(":scope > li > ul"));
      }
    }
    const title = document.querySelector("article h1")?.firstChild?.textContent;
    const entries = [...contents.querySelectorAll("li > a.nav-link")].map(link => ({
      link, target: document.getElementById(decodeURIComponent(link.hash.slice(1))),
    })).filter(entry => entry.target);
    if (entries.length > 20 && document.querySelector(".bd-article dt.sig")) {
      const tools = document.createElement("div");
      tools.className = "toc-tools";
      const filter = document.createElement("input");
      filter.type = "search";
      filter.className = "toc-filter";
      filter.placeholder = ja ? "API 名で絞り込み" : "Filter by API name";
      filter.setAttribute("aria-label", filter.placeholder);
      const status = document.createElement("div");
      status.setAttribute("role", "status");
      tools.append(filter, status);
      contents.prepend(tools);
      filter.addEventListener("input", () => {
        const query = filter.value.trim().toLowerCase();
        let count = 0;
        for (const {link} of entries) {
          const match = link.textContent.toLowerCase().includes(query);
          link.parentElement.hidden = !match;
          if (match) {
            count++;
            const parent = link.parentElement.parentElement.closest("li");
            if (parent) parent.hidden = false;
          }
        }
        status.textContent = count ? "" : (ja ? "該当する API はありません" : "No matching APIs");
      });
    }
    let current;
    const updatePosition = () => {
      const edge = document.querySelector(".bd-header").getBoundingClientRect().bottom + 40;
      const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
      const entry = atEnd && window.scrollY > 0 ? entries.at(-1) :
        entries.findLast(item => item.target.getBoundingClientRect().top <= edge) ??
        entries.find(item => item.target.id === "start-here");
      if (entry === current && position.textContent) return;
      current?.link.removeAttribute("aria-current");
      current?.link.removeAttribute("autofocus");
      current = entry;
      position.textContent = entry?.link.textContent || title || "";
      if (!entry) return;
      entry.link.setAttribute("aria-current", "location");
      entry.link.setAttribute("autofocus", "");
      const rail = contents.closest(".bd-sidebar-secondary");
      if (rail && rail.clientHeight && !rail.matches(":hover, :focus-within")) {
        const rect = entry.link.getBoundingClientRect();
        const bounds = rail.getBoundingClientRect();
        const top = contents.querySelector(".toc-tools")?.getBoundingClientRect().bottom ?? bounds.top;
        if (rect.top < top || rect.bottom > bounds.bottom) {
          rail.scrollTop += rect.top - bounds.top - rail.clientHeight / 3;
        }
      }
    };
    window.addEventListener("scroll", updatePosition, {passive: true});
    window.addEventListener("resize", updatePosition);
    window.addEventListener("load", updatePosition);
    updatePosition();
  }

  function copyButton(pre) {
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "copy-code";
    const icon = document.createElement("i");
    icon.className = "fa-regular fa-copy";
    icon.setAttribute("aria-hidden", "true");
    const status = document.createElement("span");
    status.setAttribute("aria-live", "polite");
    const label = ja ? "コピー" : "Copy";
    status.textContent = label;
    copy.append(icon, status);
    let timer;
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.textContent.trimEnd());
        icon.className = "fa-solid fa-check";
        status.textContent = ja ? "コピーしました" : "Copied";
      } catch {
        window.getSelection().selectAllChildren(pre);
        icon.className = "fa-solid fa-i-cursor";
        status.textContent = ja ? "選択しました" : "Selected";
      }
      copy.classList.add("confirmed");
      clearTimeout(timer);
      timer = setTimeout(() => {
        icon.className = "fa-regular fa-copy";
        status.textContent = label;
        copy.classList.remove("confirmed");
      }, 1800);
    });
    return copy;
  }

  for (const pre of document.querySelectorAll(".highlight-sh pre, .highlight-python pre")) {
    const block = pre.parentElement.parentElement;
    const copy = copyButton(pre);
    if (block.matches(".highlight-sh") && !pre.textContent.trim().includes("\n")) {
      block.classList.add("command");
      block.append(copy);
    } else {
      const bar = document.createElement("div");
      bar.className = "code-tools";
      bar.append(block.matches(".highlight-sh") ? "Shell" : "Python", copy);
      block.prepend(bar);
    }
    const output = block.nextElementSibling;
    if (output?.matches(".highlight-text")) {
      const label = document.createElement("span");
      label.textContent = ja ? "出力" : "Output";
      output.prepend(label);
    }
  }

  // Literal section matches supplement Sphinx's tokenized results for mixed scripts.
  function addGuideMatches(list) {
    const query = new URLSearchParams(location.search).get("q")?.trim().toLowerCase();
    if (!query) return;
    const matches = new Map();
    for (const item of document.getElementById("guide-search").content.querySelectorAll("li")) {
      const link = item.querySelector("a");
      const path = new URL(link.getAttribute("href"), location.href).pathname;
      const title = link.textContent.toLowerCase();
      const paragraph = item.querySelector("p");
      const text = paragraph.textContent;
      const index = text.toLowerCase().indexOf(query);
      const rank = title === query ? 3 : title.includes(query) ? 2 : index >= 0 ? 1 : 0;
      if (!rank || matches.get(path)?.rank >= rank) continue;
      const start = index > 56 ? index - 34 : 0;
      const end = start + 110;
      paragraph.textContent = (start ? "…" : "") + text.slice(start, end) + (end < text.length ? "…" : "");
      matches.set(path, { item, rank });
    }
    for (const link of list.querySelectorAll("li > a")) {
      if (matches.has(link.pathname)) link.parentElement.remove();
    }
    const sorted = [...matches.values()].sort((a, b) => b.rank - a.rank);
    const titles = sorted.filter(match => match.rank > 1);
    const prose = sorted.filter(match => match.rank === 1);
    list.prepend(...titles.map(match => match.item));
    const guide = list.querySelector("li.kind-text, li.kind-title, li.kind-index");
    const body = prose.map(match => match.item);
    if (guide) guide.before(...body);
    else list.append(...body);
  }

  // Sphinx appends results asynchronously and removes the title’s pulse on completion.
  const results = document.getElementById("search-results");
  if (!results) return;
  const observer = new MutationObserver(() => {
    const summary = results.querySelector("p.search-summary");
    if (!summary || results.querySelector("h2 span")) return;
    observer.disconnect();
    addGuideMatches(results.querySelector("ul.search"));
    const items = [...results.querySelectorAll("ul.search > li")];
    summary.setAttribute("role", "status");
    if (!items.length) {
      summary.textContent = ja ? "検索結果は 0 件です。別の語で検索してください。" :
        "0 results. Try another search term.";
      return;
    }
    const more = document.createElement("button");
    more.className = "btn btn-outline-primary";
    more.textContent = ja ? "続きを表示" : "Show more";
    let shown = 0;
    function nextPage() {
      const first = shown;
      shown = Math.min(first + 10, items.length);
      items.forEach((item, i) => { item.hidden = i >= shown; });
      summary.textContent = ja ? items.length + " 件中 " + shown + " 件を表示" :
        "Showing " + shown + " of " + items.length + " results";
      more.hidden = shown === items.length;
      if (first) items[first].querySelector("a").focus();
    }
    more.addEventListener("click", nextPage);
    results.append(more);
    nextPage();
  });
  observer.observe(results, {childList: true, subtree: true});
});
