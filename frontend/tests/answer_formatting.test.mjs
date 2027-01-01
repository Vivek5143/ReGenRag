// Run against the production build (dist/). Only API responses are simulated.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { chromium } from "playwright";
import { preview } from "vite";

let browser, server, base;

before(async () => {
  server = await preview({ configFile: false, preview: { host: "127.0.0.1", port: 0 } });
  base = server.resolvedUrls.local[0];
  browser = await chromium.launch();
});

after(async () => {
  await browser?.close();
  server?.httpServer.close();
});

const defaultSources = [
  {
    document_id: "doc-1",
    chunk_id: "chunk-1",
    chunk_index: 0,
    page_number: 1,
    score: 0.91,
    section: "PROJECTS",
    section_heading: "Selected Projects",
  },
  {
    document_id: "doc-1",
    chunk_id: "chunk-2",
    chunk_index: 1,
    page_number: 2,
    score: 0.87,
    section: "PROJECTS",
    section_heading: "Architecture Notes",
  },
];

async function askWithMockAnswer(page, answer, sources = defaultSources) {
  const pageErrors = [];
  page.on("pageerror", err => pageErrors.push(err));

  await page.addInitScript(() => {
    sessionStorage.setItem("regenrag.session", "s1");
  });

  await page.route("**/api/v1/**", async route => {
    const reqUrl = new URL(route.request().url());
    const { pathname } = reqUrl;
    if (pathname.endsWith("/auth/session")) {
      return route.fulfill({ json: { required: false, username: null, email_accounts: false } });
    }
    if (pathname.endsWith("/sessions/s1") && route.request().method() === "GET") {
      return route.fulfill({
        json: {
          session_id: "s1",
          status: "ACTIVE",
          expires_at: new Date(Date.now() + 600_000).toISOString(),
        },
      });
    }
    if (pathname.endsWith("/sessions/s1/documents")) {
      return route.fulfill({
        json: [
          {
            document_id: "doc-1",
            session_id: "s1",
            filename: "portfolio.pdf",
            status: "PROCESSED",
            page_count: 3,
            chunk_count: 2,
            uploaded_at: new Date().toISOString(),
          },
        ],
      });
    }
    if (pathname.endsWith("/sessions/s1/query")) {
      return route.fulfill({
        json: {
          answer,
          sources,
          retrieval_grading: null,
          llm_relevance: null,
          failure_category: null,
          rewritten_query: null,
          healed: false,
          attempts: 1,
          healing_steps: [],
          grounding_score: 0.95,
          retry_exhausted: false,
        },
      });
    }
    return route.fulfill({ json: {} });
  });

  await page.goto(base);
  await page.locator("aside").getByText("portfolio.pdf").waitFor({ timeout: 5000 });
  const input = page.getByLabel("Ask a question");
  await input.fill("Describe the projects.");
  await page.getByRole("button", { name: "Send question" }).click();
  await page.locator(".answer-body").waitFor({ timeout: 5000 });
  return pageErrors;
}

test("renders Markdown headings and paragraphs", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    [
      "### Project Overview",
      "",
      "This is the **first** paragraph with *emphasis* and `inline_code`.",
      "",
      "#### Key Outcome",
      "",
      "This is the second paragraph.",
      "",
      "---",
      "",
      "After the rule.",
    ].join("\n"),
  );

  const body = page.locator(".answer-body");
  assert.equal(await body.locator("h3.answer-subhead").innerText(), "Project Overview");
  assert.equal(await body.locator("h4.answer-minor-head").innerText(), "Key Outcome");
  assert.equal(await body.locator("p.answer-para").count(), 3);
  assert.equal(await body.locator("strong").innerText(), "first");
  assert.equal(await body.locator("em").innerText(), "emphasis");
  assert.equal(await body.locator("code.answer-inline-code").innerText(), "inline_code");
  assert.equal(await body.locator("hr.answer-rule").count(), 1);
  assert.equal(errors.length, 0);
});

test("renders regular, nested bullet lists, and numbered lists", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    [
      "- Backend API",
      "  - FastAPI endpoints",
      "  - PostgreSQL storage",
      "    - pgvector 384-dim index",
      "- Frontend UI",
      "",
      "1. Upload PDF",
      "2. Ask question",
    ].join("\n"),
  );

  const body = page.locator(".answer-body");
  const topBullets = body.locator("> ul.answer-list > li");
  assert.equal(await topBullets.count(), 2);
  assert.equal(await topBullets.nth(0).locator("> ul.answer-list > li").count(), 2);
  assert.equal(await topBullets.nth(0).locator("ul.answer-list ul.answer-list > li").count(), 1);
  assert.match(await topBullets.nth(0).locator("ul.answer-list ul.answer-list > li").innerText(), /pgvector 384-dim index/);

  const numbered = body.locator("> ol.answer-list > li");
  assert.equal(await numbered.count(), 2);
  assert.equal(await numbered.nth(0).innerText(), "Upload PDF");
  assert.equal(await numbered.nth(1).innerText(), "Ask question");
  assert.equal(errors.length, 0);
});

test("renders Markdown tables with alignments, escaped pipes, and citations", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    [
      "| Project | Score | Notes |",
      "| :--- | :---: | ---: |",
      "| Alpha \\| v2 | 95 | Verified [Source: Page 1] |",
      "| Beta | 88 | In review [Source: Page 2] |",
    ].join("\n"),
  );

  const wrap = page.locator(".answer-body .answer-table-wrap");
  const table = wrap.locator("table.answer-table");
  assert.equal(await table.count(), 1);
  assert.equal(await table.locator("thead th").count(), 3);
  assert.equal(await table.locator("tbody tr").count(), 2);
  assert.equal(await table.locator("thead th").nth(0).evaluate(el => el.style.textAlign), "left");
  assert.equal(await table.locator("thead th").nth(1).evaluate(el => el.style.textAlign), "center");
  assert.equal(await table.locator("thead th").nth(2).evaluate(el => el.style.textAlign), "right");
  assert.equal(await table.locator("tbody tr").nth(0).locator("td").nth(0).innerText(), "Alpha | v2");
  assert.equal(await table.locator("tbody tr").nth(0).locator("button.citation").innerText(), "Page 1");
  assert.equal(await table.locator("tbody tr").nth(1).locator("button.citation").innerText(), "Page 2");
  assert.equal(errors.length, 0);
});

test("renders literal and escaped <br> tags safely and blocks arbitrary HTML/XSS", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    [
      "Line 1<br>Line 2<br/>Line 3<br />Line 4\\<br>Line 5\\<br   />Line 6",
      "",
      "Inline code keeps `<br>` literal.",
      "",
      "<script>window.__xss = 1;</script> <img src=x onerror=\"window.__xss = 2\">",
    ].join("\n"),
  );

  const body = page.locator(".answer-body");
  assert.equal(await body.locator("p.answer-para").nth(0).locator("br").count(), 5);
  const firstParaText = await body.locator("p.answer-para").nth(0).innerText();
  assert.equal(firstParaText.includes("<br"), false);

  assert.equal(await body.locator("code.answer-inline-code").innerText(), "<br>");
  assert.equal(await body.locator("img").count(), 0);
  assert.equal(await body.locator("script").count(), 0);
  assert.match(await body.locator("p.answer-para").nth(2).innerText(), /<script>window\.__xss = 1;<\/script>/);
  assert.equal(await page.evaluate(() => window.__xss), undefined);
  assert.equal(errors.length, 0);
});

test("renders clickable single and multi-page citations and keeps unknown pages plain", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    "See [Source: Page 1], combined [Source: Page 1, Page 2], and missing [Source: Page 99].",
  );

  const body = page.locator(".answer-body");
  const buttons = body.locator("button.citation");
  assert.equal(await buttons.count(), 3);
  assert.equal(await body.locator(".citation-group").count(), 1);
  assert.match(await body.innerText(), /\[Source: Page 99\]/);

  await buttons.first().click();
  const sourcesPanel = page.locator("details.sources");
  assert.equal(await sourcesPanel.evaluate(el => el.open), true);
  assert.equal(await sourcesPanel.locator('[data-page="1"]').evaluate(el => el.open), true);
  assert.equal(errors.length, 0);
});

test("clamps long generated answers and expands on click", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const longParagraph = Array.from({ length: 150 }, (_, idx) => `word${idx}`).join(" ");
  const errors = await askWithMockAnswer(page, `### Detailed Report\n\n${longParagraph}`);

  const body = page.locator(".answer-body");
  assert.equal(await body.evaluate(el => el.classList.contains("clamped")), true);

  const toggle = page.getByRole("button", { name: "Show full answer" });
  assert.equal(await toggle.getAttribute("aria-expanded"), "false");
  await toggle.click();

  assert.equal(await body.evaluate(el => el.classList.contains("clamped")), false);
  const collapse = page.getByRole("button", { name: "Show less" });
  assert.equal(await collapse.getAttribute("aria-expanded"), "true");
  assert.equal(errors.length, 0);
});

test("handles malformed Markdown without crashing or dropping text", async t => {
  const page = await browser.newPage();
  t.after(() => page.close());

  const errors = await askWithMockAnswer(
    page,
    [
      "  - Leading indent item",
      "Unclosed **bold text",
      "Stray | pipe line",
      "| Col A | Col B |",
      "| --- | --- |",
      "| Only one cell |",
      "| One | Two | Extra |",
      "```python",
      "print('unclosed fence')",
    ].join("\n"),
  );

  const body = page.locator(".answer-body");
  const text = await body.innerText();
  assert.match(text, /Leading indent item/);
  assert.match(text, /Unclosed \*\*bold text/);
  assert.match(text, /Stray \| pipe line/);
  assert.match(text, /Only one cell/);
  assert.match(text, /print\('unclosed fence'\)/);
  assert.equal(await body.locator("table.answer-table tbody tr").count(), 2);
  assert.equal(await body.locator("table.answer-table tbody tr").nth(0).locator("td").count(), 2);
  assert.equal(await body.locator("pre.answer-code code").innerText(), "print('unclosed fence')");
  assert.equal(errors.length, 0);
});
