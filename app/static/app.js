/* MBPP Code Generator — frontend logic (no build step, no dependencies).
 * All dynamic text is inserted with textContent, never innerHTML. */
(() => {
  "use strict";

  const REQUEST_TIMEOUT_MS = 180_000;
  const EXAMPLES = [
    { description: "Write a function to find the largest number in a list.", tests: "assert largest_number([3, 9, 2]) == 9" },
    { description: "Write a python function to check whether the given number is even or not.", tests: "assert is_even(4) == True" },
    { description: "Write a function to reverse every word of a string while keeping the word order.", tests: 'assert reverse_words("abc def") == "cba fed"' },
  ];

  const $ = (id) => document.getElementById(id);
  const el = {
    form: $("generate-form"), description: $("description"), tests: $("tests"), runTests: $("run-tests"),
    runTestsLabel: $("run-tests-label"), submit: $("submit-btn"), clear: $("clear-btn"),
    descCount: $("description-count"), descError: $("description-error"), testsError: $("tests-error"),
    statusBox: $("model-status"), statusText: $("model-status-text"),
    empty: $("state-empty"), loading: $("state-loading"), error: $("state-error"), result: $("state-result"),
    errorTitle: $("error-title"), errorMessage: $("error-message"), errorRetry: $("error-retry"),
    code: $("code-output"), raw: $("raw-output"), copy: $("copy-btn"), another: $("another-btn"),
    noCode: $("no-code-note"), truncated: $("truncated-note"),
    testReport: $("test-report"), testBadge: $("test-badge"), testDetail: $("test-detail"),
    metaDevice: $("meta-device"), metaTokens: $("meta-tokens"), metaTime: $("meta-time"),
  };

  const limits = { min_description_chars: 10, max_description_chars: 1000, max_tests: 5, max_test_chars: 300 };
  let modelReady = false;

  const STATUS_TEXT = {
    ok: "The code defined cleanly and the tests ran.",
    no_code: "The model returned no code, so nothing could be tested.",
    load_error: "The generated code failed to load",
    timeout: "The generated code ran out of time (possible infinite loop).",
    crash: "The generated code crashed the test process.",
  };

  function show(state) {
    for (const name of ["empty", "loading", "error", "result"]) el[name].hidden = name !== state;
  }

  function setBusy(busy) {
    el.submit.disabled = busy || !modelReady;
    el.submit.textContent = busy ? "Generating…" : "Generate code";
    el.form.setAttribute("aria-busy", String(busy));
    for (const node of [el.description, el.tests, el.runTests, el.clear]) node.disabled = busy;
  }

  function setStatus(kind, text) {
    el.statusBox.className = `status ${kind}`;
    el.statusText.textContent = text;
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      Object.assign(limits, data.limits || {});
      el.description.maxLength = limits.max_description_chars;
      el.descCount.textContent = `0 / ${limits.max_description_chars}`;
      modelReady = Boolean(data.model_loaded);
      if (modelReady) setStatus("ready", `Model ready · ${data.device === "cuda" ? "GPU" : "CPU"}`);
      else {
        setStatus("down", "Model not loaded");
        showError("Model not loaded", data.message || "The trained model is not available on the server.");
      }
      if (!data.code_execution) {
        el.runTests.checked = false;
        el.runTestsLabel.hidden = true;
      }
    } catch {
      modelReady = false;
      setStatus("down", "Server unreachable");
      showError("Server unreachable", "Could not contact the application server. Is it still running?");
    }
    setBusy(false);
  }

  function showError(title, message) {
    el.errorTitle.textContent = title;
    el.errorMessage.textContent = message;
    show("error");
  }

  function validate() {
    el.descError.textContent = "";
    el.testsError.textContent = "";
    el.description.removeAttribute("aria-invalid");
    el.tests.removeAttribute("aria-invalid");
    let ok = true;

    const description = el.description.value.trim();
    if (description.length < limits.min_description_chars || description.length > limits.max_description_chars) {
      el.descError.textContent = `Describe the function in ${limits.min_description_chars}–${limits.max_description_chars} characters.`;
      el.description.setAttribute("aria-invalid", "true");
      ok = false;
    }

    const tests = parseTests();
    let testsMessage = "";
    if (tests.length > limits.max_tests) testsMessage = `At most ${limits.max_tests} tests are allowed.`;
    else if (tests.some((t) => !t.startsWith("assert"))) testsMessage = "Each test line must start with `assert`.";
    else if (tests.some((t) => t.length > limits.max_test_chars)) testsMessage = `Each test must be at most ${limits.max_test_chars} characters.`;
    else if (el.runTests.checked && tests.length === 0) testsMessage = "Add at least one assert line to run tests.";
    if (testsMessage) {
      el.testsError.textContent = testsMessage;
      el.tests.setAttribute("aria-invalid", "true");
      ok = false;
    }
    return ok;
  }

  function parseTests() {
    return el.tests.value.split("\n").map((line) => line.trim()).filter(Boolean);
  }

  async function submit(event) {
    event.preventDefault();
    if (!modelReady || !validate()) return;

    setBusy(true);
    show("loading");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          description: el.description.value,
          example_tests: parseTests(),
          run_tests: el.runTests.checked,
        }),
        signal: controller.signal,
      });
      let data = null;
      try { data = await res.json(); } catch { /* non-JSON error page */ }
      if (!res.ok) {
        const message = data?.error?.message || `The server answered with an error (HTTP ${res.status}).`;
        showError(res.status === 422 ? "Please check your input" : "Could not generate code", message);
        return;
      }
      renderResult(data);
    } catch (err) {
      if (err.name === "AbortError") showError("Timed out", "The model took too long to answer. Try a shorter description.");
      else showError("Connection problem", "Could not reach the server. Check that it is running and try again.");
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }

  function renderResult(data) {
    el.code.textContent = data.code || "";
    el.raw.textContent = data.raw_output || "";
    el.noCode.hidden = data.found_code_block || !data.code;
    el.truncated.hidden = !data.generation.truncated;
    if (!data.code) {
      el.code.textContent = "# The model returned an empty answer. Try rephrasing the description.";
    }

    el.testReport.hidden = !data.tests;
    if (data.tests) {
      const { passed, total, status, detail } = data.tests;
      el.testBadge.textContent = `${passed} / ${total} passed`;
      el.testBadge.className = `badge ${passed === total ? "ok" : passed === 0 ? "fail" : "partial"}`;
      let text = STATUS_TEXT[status] || "";
      if (status === "load_error" && detail) text += `: ${detail}`;
      el.testDetail.textContent = status === "ok" && passed < total ? "The code ran, but some tests failed." : text;
    }

    el.metaDevice.textContent = data.generation.device === "cuda" ? "GPU" : "CPU";
    el.metaTokens.textContent = `${data.generation.new_tokens} tokens`;
    el.metaTime.textContent = `${data.generation.seconds.toFixed(1)} s`;
    show("result");
    el.another.focus();
  }

  function resetForm() {
    el.form.reset();
    el.descCount.textContent = `0 / ${limits.max_description_chars}`;
    validateClear();
    show(modelReady ? "empty" : "error");
    el.description.focus();
  }

  function validateClear() {
    el.descError.textContent = "";
    el.testsError.textContent = "";
    el.description.removeAttribute("aria-invalid");
    el.tests.removeAttribute("aria-invalid");
  }

  async function copyCode() {
    const text = el.code.textContent;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    el.copy.textContent = "Copied ✓";
    setTimeout(() => { el.copy.textContent = "Copy"; }, 1500);
  }

  el.form.addEventListener("submit", submit);
  el.description.addEventListener("input", () => {
    el.descCount.textContent = `${el.description.value.length} / ${limits.max_description_chars}`;
  });
  el.clear.addEventListener("click", resetForm);
  el.another.addEventListener("click", resetForm);
  el.errorRetry.addEventListener("click", () => { show("empty"); el.description.focus(); });
  el.copy.addEventListener("click", copyCode);
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", () => {
      const example = EXAMPLES[Number(button.dataset.example)];
      el.description.value = example.description;
      el.tests.value = example.tests;
      el.description.dispatchEvent(new Event("input"));
      validateClear();
      el.description.focus();
    });
  });

  setBusy(true);
  loadHealth();
})();
