/* RUA-Arena Wiki client-side router, sidebar tree, scroll-spy TOC, copy buttons, and Cmd-K search */

(function () {
  "use strict";

  const DATA = window.RUA_DOC_DATA;
  const pageMap = new Map(DATA.pages.map((p) => [p.id, p]));
  const flatOrder = DATA.pages.map((p) => p.id);

  const $nav = document.getElementById("sidebar-nav");
  const $sidebar = document.getElementById("sidebar");
  const $backdrop = document.getElementById("sidebar-backdrop");
  const $main = document.getElementById("doc-main");
  const $article = document.getElementById("doc-article");
  const $pager = document.getElementById("doc-pager");
  const $tocAside = document.getElementById("toc-aside");
  const $tocList = document.getElementById("toc-list");

  const CHEV_SVG = '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>';

  // Build collapsible left sidebar tree
  function buildSidebar() {
    $nav.innerHTML = "";
    DATA.sidebar.forEach((group) => {
      const wrap = document.createElement("div");
      wrap.className = "nav-group";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nav-group-btn";
      btn.innerHTML = `<span>${group.label}</span>${CHEV_SVG}`;
      btn.addEventListener("click", () => wrap.classList.toggle("collapsed"));
      wrap.appendChild(btn);

      const ul = document.createElement("ul");
      ul.className = "nav-list";
      group.items.forEach((item) => {
        const li = document.createElement("li");
        if (item.children) {
          li.className = "nav-subgroup collapsed";
          li.dataset.subgroup = item.label;
          const sbtn = document.createElement("button");
          sbtn.type = "button";
          sbtn.className = "nav-subgroup-btn";
          sbtn.innerHTML = `<span>${item.label}</span>${CHEV_SVG}`;
          sbtn.addEventListener("click", () => li.classList.toggle("collapsed"));
          li.appendChild(sbtn);

          const subUl = document.createElement("ul");
          subUl.className = "nav-sublist";
          item.children.forEach((ch) => {
            const sli = document.createElement("li");
            const a = document.createElement("a");
            a.className = "nav-link";
            a.href = `#${ch.id}`;
            a.dataset.pageId = ch.id;
            a.textContent = ch.label;
            sli.appendChild(a);
            subUl.appendChild(sli);
          });
          li.appendChild(subUl);
        } else if (item.href) {
          const a = document.createElement("a");
          a.className = "nav-link";
          a.href = item.href;
          if (item.external) {
            a.target = "_blank";
            a.rel = "noopener";
          }
          a.textContent = item.label;
          li.appendChild(a);
        } else {
          const a = document.createElement("a");
          a.className = "nav-link";
          a.href = `#${item.id}`;
          a.dataset.pageId = item.id;
          a.textContent = item.label;
          li.appendChild(a);
        }
        ul.appendChild(li);
      });
      wrap.appendChild(ul);
      $nav.appendChild(wrap);
    });
  }

  function currentPageId() {
    const raw = (window.location.hash || "#home").replace(/^#\/?/, "").split("?")[0];
    // Handle heading anchor hash like #usage/install-and-download::sec-1
    const base = raw.split("::")[0];
    return pageMap.has(base) ? base : "home";
  }

  function enhanceCodeBlocks() {
    $article.querySelectorAll("pre").forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-wrap")) return;
      const wrap = document.createElement("div");
      wrap.className = "code-wrap";
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(pre);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-btn";
      btn.textContent = "Copy";
      btn.addEventListener("click", async () => {
        const txt = pre.innerText;
        try {
          await navigator.clipboard.writeText(txt);
          btn.textContent = "Copied";
          setTimeout(() => { btn.textContent = "Copy"; }, 1400);
        } catch (_e) {
          btn.textContent = "Failed";
          setTimeout(() => { btn.textContent = "Copy"; }, 1400);
        }
      });
      wrap.appendChild(btn);
    });
  }

  let tocObserver = null;

  function buildToc(page) {
    if (tocObserver) {
      tocObserver.disconnect();
      tocObserver = null;
    }
    if (page.hideToc) {
      $tocAside.classList.add("hidden");
      $main.classList.add("no-toc");
      $tocList.innerHTML = "";
      return;
    }
    const headings = Array.from($article.querySelectorAll("h2, h3"));
    if (!headings.length) {
      $tocAside.classList.add("hidden");
      $main.classList.add("no-toc");
      $tocList.innerHTML = "";
      return;
    }
    $tocAside.classList.remove("hidden");
    $main.classList.remove("no-toc");
    $tocList.innerHTML = "";

    const links = [];
    headings.forEach((h, idx) => {
      if (!h.id) {
        h.id = "s-" + idx + "-" + h.textContent.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      }
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = `#${page.id}::${h.id}`;
      a.className = h.tagName.toLowerCase();
      a.textContent = h.textContent;
      a.addEventListener("click", (e) => {
        e.preventDefault();
        h.scrollIntoView({ behavior: "smooth", block: "start" });
        links.forEach((x) => x.classList.remove("active"));
        a.classList.add("active");
      });
      li.appendChild(a);
      $tocList.appendChild(li);
      links.push(a);
    });

    if (links[0]) links[0].classList.add("active");

    tocObserver = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (!visible.length) return;
        const id = visible[0].target.id;
        links.forEach((a) => {
          a.classList.toggle("active", a.getAttribute("href") === `#${page.id}::${id}`);
        });
      },
      { rootMargin: "-72px 0px -70% 0px", threshold: 0 }
    );
    headings.forEach((h) => tocObserver.observe(h));
  }

  function renderPager(pageId) {
    const idx = flatOrder.indexOf(pageId);
    const prev = idx > 0 ? pageMap.get(flatOrder[idx - 1]) : null;
    const next = idx >= 0 && idx + 1 < flatOrder.length ? pageMap.get(flatOrder[idx + 1]) : null;
    let html = "";
    if (prev) {
      html += `<a class="pager-card prev" href="#${prev.id}"><span class="pager-label">&larr; Previous</span><span class="pager-title">${prev.title}</span></a>`;
    }
    if (next) {
      html += `<a class="pager-card next" href="#${next.id}"><span class="pager-label">Next &rarr;</span><span class="pager-title">${next.title}</span></a>`;
    }
    $pager.innerHTML = html;
  }

  function renderPage() {
    const pid = currentPageId();
    const page = pageMap.get(pid);
    document.title = pid === "home" ? "RUA-Arena | RUA-Arena Wiki" : `${page.title} | RUA-Arena Wiki`;

    $article.innerHTML = page.html;
    enhanceCodeBlocks();
    buildToc(page);
    renderPager(pid);

    // Highlight active sidebar link & auto-expand parent subgroup if inside a task domain
    $nav.querySelectorAll(".nav-link").forEach((a) => {
      const isAct = a.dataset.pageId === pid;
      a.classList.toggle("active", isAct);
      if (isAct) {
        const sg = a.closest(".nav-subgroup");
        if (sg) sg.classList.remove("collapsed");
        const grp = a.closest(".nav-group");
        if (grp) grp.classList.remove("collapsed");
      }
    });

    // Close mobile sidebar
    $sidebar.classList.remove("open");
    $backdrop.hidden = true;

    const anchorPart = (window.location.hash || "").split("::")[1];
    if (anchorPart) {
      const el = document.getElementById(anchorPart);
      if (el) {
        el.scrollIntoView({ behavior: "auto", block: "start" });
        return;
      }
    }
    window.scrollTo(0, 0);
  }

  // Light / Dark Theme Toggle
  const $themeBtn = document.getElementById("theme-toggle");
  const $sun = document.getElementById("icon-sun");
  const $moon = document.getElementById("icon-moon");

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("rua_doc_theme", theme);
    $sun.style.display = theme === "light" ? "" : "none";
    $moon.style.display = theme === "dark" ? "" : "none";
  }

  setTheme(localStorage.getItem("rua_doc_theme") || "light");
  $themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    setTheme(cur === "light" ? "dark" : "light");
  });

  // Mobile Menu
  const $menuBtn = document.getElementById("menu-toggle");
  $menuBtn.addEventListener("click", () => {
    const open = $sidebar.classList.toggle("open");
    $backdrop.hidden = !open;
    $menuBtn.setAttribute("aria-expanded", String(open));
  });
  $backdrop.addEventListener("click", () => {
    $sidebar.classList.remove("open");
    $backdrop.hidden = true;
    $menuBtn.setAttribute("aria-expanded", "false");
  });

  // Instant Cmd-K Search Modal
  const $modal = document.getElementById("search-modal");
  const $searchBtn = document.getElementById("search-btn");
  const $searchClose = document.getElementById("search-close");
  const $searchInput = document.getElementById("search-input");
  const $searchResults = document.getElementById("search-results");

  const searchIndex = DATA.pages.map((p) => {
    const tmp = document.createElement("div");
    tmp.innerHTML = p.html;
    const text = (tmp.textContent || "").replace(/\s+/g, " ").trim();
    return { id: p.id, title: p.title, section: p.section || "", text, lc: (p.title + " " + (p.section || "") + " " + text).toLowerCase() };
  });

  function renderSearch(q) {
    const term = q.trim().toLowerCase();
    const tokens = term ? term.split(/\s+/) : [];
    const hits = term
      ? searchIndex
          .filter((item) => tokens.every((tok) => item.lc.includes(tok)))
          .sort((a, b) => {
            const at = tokens.every((tok) => a.title.toLowerCase().includes(tok)) ? 1 : 0;
            const bt = tokens.every((tok) => b.title.toLowerCase().includes(tok)) ? 1 : 0;
            return bt - at;
          })
          .slice(0, 14)
      : searchIndex.slice(0, 10);

    if (!hits.length) {
      $searchResults.innerHTML = `<div class="search-empty">No matching documentation pages for "${q.replace(/</g, "&lt;")}".</div>`;
      return;
    }
    $searchResults.innerHTML = hits
      .map((h) => {
        let snippet = h.text.slice(0, 115);
        if (term) {
          const i = h.text.toLowerCase().indexOf(term.split(/\s+/)[0]);
          if (i > 25) snippet = "..." + h.text.slice(i - 25, i + 95);
        }
        return `<a class="search-item" href="#${h.id}"><div class="search-item-title">${h.title}</div><div class="search-item-meta">${h.section} — ${snippet.replace(/</g, "&lt;")}...</div></a>`;
      })
      .join("");
    $searchResults.querySelectorAll(".search-item").forEach((a) => {
      a.addEventListener("click", () => $modal.close());
    });
  }

  function openSearch() {
    if (!$modal.open) $modal.showModal();
    $searchInput.value = "";
    renderSearch("");
    $searchInput.focus();
  }

  $searchBtn.addEventListener("click", openSearch);
  $searchClose.addEventListener("click", () => $modal.close());
  $modal.addEventListener("click", (e) => {
    if (e.target === $modal) $modal.close();
  });
  $searchInput.addEventListener("input", () => renderSearch($searchInput.value));
  $searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      $modal.close();
    }
  });
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSearch();
    }
  });

  buildSidebar();
  window.addEventListener("hashchange", renderPage);
  renderPage();
})();
