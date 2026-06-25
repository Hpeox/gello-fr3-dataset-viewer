(() => {
  const search = document.getElementById("search");
  const items = Array.from(document.querySelectorAll(".demo-item"));
  const frame = document.getElementById("report-frame");
  const empty = document.getElementById("empty-state");

  function openItem(item) {
    const report = item.dataset.report;
    if (!report) return;
    items.forEach((candidate) => candidate.classList.remove("active"));
    item.classList.add("active");
    frame.src = report;
    frame.style.display = "block";
    empty.style.display = "none";
  }

  items.forEach((item) => item.addEventListener("click", () => openItem(item)));
  search.addEventListener("input", () => {
    const query = search.value.trim().toLowerCase();
    items.forEach((item) => {
      item.hidden = query && !item.dataset.search.includes(query);
    });
  });

  const firstOpenable = items.find((item) => item.dataset.report);
  if (firstOpenable) openItem(firstOpenable);
})();
