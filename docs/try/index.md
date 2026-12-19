# Try the check in your browser

Drop in a gift export and see whether a model beats the simple rule on *your*
file. This is the same test as [`philanthropy check`](../how-to/use_the_cli.md#check-the-model-against-the-simple-rule-on-your-own-file),
with no install.

**Your file is read by your browser and is not uploaded anywhere.**
[What is fetched?](#what-is-fetched)

<div id="try-app" markdown="0">
<p>
  <label>Gift export (CSV)<br><input type="file" id="try-file" accept=".csv,text/csv"></label>
</p>
<p>
  <label>CRM source<br><select id="try-source">
{{ gift_source_options }}
  </select></label>
  <label>Task<br><select id="try-task">
    <option value="upgrade">upgrade</option>
    <option value="lapse" selected>lapse</option>
    <option value="ask">ask</option>
    <option value="response">response</option>
  </select></label>
  <label>Fiscal year starts in month<br><input type="number" id="try-fy" min="1" max="12" value="7"></label>
</p>
<p>
  <button type="button" id="try-run" class="md-button md-button--primary">Run</button>
  <button type="button" id="try-sample" class="md-button">Try it with sample data</button>
</p>
<p id="try-status" role="status" aria-live="polite"></p>
<pre id="try-result" hidden></pre>
</div>

## What is fetched

Opening this page fetches nothing but the page itself. Pressing Run (or the
sample button) downloads, once per visit:

- [Pyodide](https://pyodide.org) 314.0.8 (Python in WebAssembly) and its
  scikit-learn, pandas, numpy and joblib builds, from the jsDelivr CDN.
- The `philanthropy` {{ philanthropy_version }} wheel, from PyPI.

Your CSV is read with the browser's File API and handed to Python in memory.
The library makes no network calls, and nothing on this page sends your file
anywhere. The sample button builds a synthetic export with
`philanthropy.datasets.make_donor_panel`.

The first run takes several seconds while Pyodide loads. The words in the
result are the command line's own: the page calls the same code.

<script>
(function () {
  var PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
  var VERSION = "{{ philanthropy_version }}";
  var statusEl = document.getElementById("try-status");
  var out = document.getElementById("try-result");
  var buttons = [document.getElementById("try-run"), document.getElementById("try-sample")];
  var pyPromise = null;

  function setStatus(msg) { statusEl.textContent = msg; }
  function busy(b) { buttons.forEach(function (x) { x.disabled = b; }); }

  function loadPython() {
    if (pyPromise) return pyPromise;
    pyPromise = new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = PYODIDE + "pyodide.js";
      s.onload = resolve;
      s.onerror = function () { reject(new Error("Could not download Pyodide. Check your connection and try again.")); };
      document.head.appendChild(s);
    }).then(function () {
      setStatus("Loading Python (first visit takes several seconds)...");
      return loadPyodide({ indexURL: PYODIDE });
    }).then(function (py) {
      setStatus("Loading scikit-learn, pandas and numpy...");
      return py.loadPackage(["micropip", "scikit-learn", "pandas", "numpy", "joblib"]).then(function () {
        setStatus("Installing philanthropy " + VERSION + "...");
        return py.runPythonAsync(
          "import micropip\nawait micropip.install('philanthropy==" + VERSION + "')"
        );
      }).then(function () { return py; });
    });
    pyPromise.catch(function () { pyPromise = null; });
    return pyPromise;
  }

  function plain(msg) {
    msg = String(msg);
    var last = msg.trim().split("\n").pop();
    return last.replace(/^(ValueError|KeyError|SystemExit): /, "");
  }

  function run(getText) {
    busy(true); out.hidden = true; setStatus("Starting...");
    var py;
    loadPython().then(function (p) {
      py = p;
      return getText(p);
    }).then(function (text) {
      setStatus("Running the check...");
      py.globals.set("_try_text", text);
      py.globals.set("_try_source", document.getElementById("try-source").value);
      py.globals.set("_try_task", document.getElementById("try-task").value);
      py.globals.set("_try_fy", parseInt(document.getElementById("try-fy").value, 10) || 7);
      return py.runPythonAsync(
        "from philanthropy._try import run_check_from_csv_text\n" +
        "run_check_from_csv_text(_try_text, _try_source, _try_task, int(_try_fy))"
      );
    }).then(function (res) {
      out.textContent = res; out.hidden = false;
      setStatus("Done. The verdict is for the last fiscal year in your file.");
    }).catch(function (e) {
      setStatus("Could not run the check: " + plain(e && e.message ? e.message : e) +
        " (Is the CRM source the one this file came from? Does it have a date, donor and amount column, and at least two fiscal years of gifts?)");
    }).then(function () { busy(false); });
  }

  document.getElementById("try-run").addEventListener("click", function () {
    var f = document.getElementById("try-file").files[0];
    if (!f) { setStatus("Choose a CSV file first, or try the sample data."); return; }
    run(function () { return f.text(); });
  });
  document.getElementById("try-sample").addEventListener("click", function () {
    run(function (py) {
      return py.runPythonAsync(
        "from philanthropy._try import sample_gift_export_csv\nsample_gift_export_csv()"
      ).then(function (t) {
        document.getElementById("try-source").value = "civicrm";
        return t;
      });
    });
  });
})();
</script>
