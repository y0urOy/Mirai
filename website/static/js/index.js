// Mirai project page: two small enhancements. The page works without this file.

// 1. Copy the BibTeX entry.
(function () {
  var button = document.getElementById("copy");
  var code = document.getElementById("bibtex-code");
  var status = document.getElementById("copy-status");
  if (!button || !code) return;
  button.hidden = false;
  button.addEventListener("click", function () {
    var done = function () {
      button.textContent = "Copied";
      status.textContent = "Citation copied to clipboard.";
      setTimeout(function () { button.textContent = "Copy"; }, 2000);
    };
    var select = function () {
      var range = document.createRange();
      range.selectNodeContents(code);
      var selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected. Use your browser's Copy command.";
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(code.textContent).then(done, select);
    } else {
      select();
    }
  });
})();

// 2. Switch the sample grids between Mirai-I and Mirai-E.
(function () {
  var toggle = document.querySelector(".toggle");
  if (!toggle) return;
  var buttons = toggle.querySelectorAll("button[data-variant]");
  var grids = document.querySelectorAll("[data-variant-grid]");
  var labels = document.querySelectorAll("[data-variant-label]");
  var names = { i: "Mirai-I", e: "Mirai-E" };
  toggle.hidden = false;
  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      var variant = button.getAttribute("data-variant");
      buttons.forEach(function (other) { other.setAttribute("aria-pressed", String(other === button)); });
      grids.forEach(function (grid) { grid.hidden = grid.getAttribute("data-variant-grid") !== variant; });
      labels.forEach(function (label) { label.textContent = "LlamaGen-XL + " + names[variant]; });
    });
  });
})();
