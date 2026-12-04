const gallery = document.querySelector(".gallery");
const samples = [
  "A white dog", "Mushrooms growing in moss", "A monkey", "A snail on a branch",
  "A web covered in dew", "A wolf among trees", "A long-billed bird in reeds",
  "A red-headed lizard on a rock", "A mountain valley", "A small brown mammal",
  "A purple thistle", "A red panda", "A butterfly on purple flowers", "Trees on a grassy hill"
];
const groups = [[7, 1, 12], [11, 3, 8], [2, 6, 10], [5, 0, 4], [9, 13, 7]];
const tiles = gallery.querySelectorAll(".sample");
let current = 0;

function showGroup(index) {
  current = (index + groups.length) % groups.length;
  groups[current].forEach((cell, position) => {
    const tile = tiles[position];
    tile.style.setProperty("--col", cell % 7);
    tile.style.setProperty("--row", Math.floor(cell / 7));
    tile.setAttribute("aria-label", samples[cell]);
  });
  document.getElementById("sample-count").textContent = (current + 1) + " / " + groups.length;
}

document.getElementById("previous").addEventListener("click", () => showGroup(current - 1));
document.getElementById("next").addEventListener("click", () => showGroup(current + 1));
gallery.querySelector(".gallery-controls").hidden = false;

const copyButton = document.getElementById("copy");
const citation = document.getElementById("bibtex-code");
if (navigator.clipboard && navigator.clipboard.writeText) {
  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    const status = document.getElementById("copy-status");
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copyButton.textContent = "Copied";
      status.textContent = "Citation copied to clipboard.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected. Use your browser’s Copy command.";
      copyButton.textContent = "Citation selected";
    }
  });
}
