const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

for (const [status, error] of [
  [400, { code: "VALIDATION_ERROR", message: "Invalid <filter>" }],
  [409, "Source changed"],
]) {
  test("API error message for HTTP " + status, async () => {
    const el = { style: {} };
    const context = { window: {}, document: { getElementById: () => el } };
    const script = fs.readFileSync(path.join(__dirname, "../../frontend/js/api.js"), "utf8");
    vm.runInNewContext(script, context);
    const api = context.window.relragApi;
    const response = { ok: false, status, json: async () => ({ error }) };
    await assert.rejects(api.handleResponse(response), (err) => {
      assert.equal(err.message, api.responseMessage({ error }));
      api.showError(err, "message");
      assert.match(el.innerHTML, status === 400 ? /Invalid &lt;filter&gt;/ : /Source changed/);
      return true;
    });
  });
}
