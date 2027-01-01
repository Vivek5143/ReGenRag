// Run against the production build. Only the API responses are simulated.
import assert from "node:assert/strict";
import { randomBytes } from "node:crypto";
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

async function submitLink(page, action) {
  const password = randomBytes(20).toString("hex");
  await page.goto(base + "#" + action + "=fixture");
  if (action === "verify") await page.getByLabel("Email address").fill("second@example.com");
  await page.getByLabel("New password", { exact: true }).fill(password);
  await page.getByLabel("Confirm password").fill(password);
  const name = action === "verify" ? "Create account" : "Reset password";
  await page.getByRole("button", { name, exact: true }).click();
}

for (const action of ["reset", "verify"]) {
  test("signed-in " + action + " waits for refreshed identity before opening a workspace", async t => {
    const page = await browser.newPage();
    t.after(() => page.close());
    const reset = action === "reset";
    let submitted = false, refreshed = false;
    const opened = [];
    await page.route("**/api/v1/**", async route => {
      const path = new URL(route.request().url()).pathname;
      if (path.endsWith("/auth/session")) {
        if (submitted) {
          // Keep the old identity in React while the server has already changed it.
          await new Promise(resolve => setTimeout(resolve, 400));
          refreshed = true;
        }
        const username = !submitted ? "first@example.com" : reset ? null : "second@example.com";
        return route.fulfill({ json: { required: true, username, email_accounts: true } });
      }
      if (path.endsWith(reset ? "/reset-password" : "/verify-email")) {
        submitted = true;
        return route.fulfill({ status: 204 });
      }
      if (path.endsWith("/sessions")) {
        opened.push(refreshed);
        if (reset) return route.fulfill({ status: 401, json: {} });
        return route.fulfill({ status: 201, json: {
          session_id: "example", status: "ACTIVE", expires_at: new Date(Date.now() + 60000).toISOString(),
        } });
      }
      return route.fulfill({ json: [] });
    });
    await submitLink(page, action);
    if (reset) {
      await page.getByText(/Password updated/).waitFor({ timeout: 5000 });
      assert.equal(await page.getByRole("alert").count(), 0);
    } else {
      await page.locator("aside").getByText(/Expires at/).waitFor({ timeout: 5000 });
    }
    assert.equal(refreshed, true);
    assert.deepEqual(opened, reset ? [] : [true]);
  });
}

for (const [field, message] of [
  ["email", /valid email/i], ["password", /password/i], ["token", /link/i],
]) {
  test("verification identifies invalid " + field, async t => {
    const page = await browser.newPage();
    t.after(() => page.close());
    await page.route("**/api/v1/auth/session", route => route.fulfill({
      json: { required: true, username: null, email_accounts: true },
    }));
    await page.route("**/api/v1/auth/verify-email", route => route.fulfill({
      status: 422, json: { error: { detail: field } },
    }));
    await submitLink(page, "verify");
    assert.match(await page.getByRole("alert").innerText(), message);
  });
}
