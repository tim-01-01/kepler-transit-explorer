import { createValidationChart } from "./validation-chart.js";

const integer = new Intl.NumberFormat("ru-RU");
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 2 });
const ap = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const thresholdFormat = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const palette = [
  { color: "#74ecd4", dash: [] },
  { color: "#9fbfff", dash: [7, 4] },
  { color: "#ffba85", dash: [2, 4] },
  { color: "#ceb7ff", dash: [9, 3, 2, 3] },
  { color: "#e9d17d", dash: [4, 4] },
];

function appendCell(row, value, header = false) {
  const cell = document.createElement(header ? "th" : "td");
  if (header) cell.scope = "row";
  cell.textContent = value;
  row.append(cell);
  return cell;
}

export function renderValidationPanel(container, { validation, names, threshold, onThresholdChange }) {
  const { configurations } = validation;
  const ranked = Object.keys(configurations).sort((first, second) => (
    configurations[second].average_precision_mean - configurations[first].average_precision_mean
  ));
  const styles = Object.fromEntries(ranked.map((id, index) => [id, palette[index % palette.length]]));
  const prevalence = validation.positive_count / validation.sample_count;

  container.innerHTML = `
    <header>
      <h2 id="validation-title">Качество на валидации</h2>
      <p id="validation-source" class="validation-note"></p>
    </header>
    <div class="validation-grid">
      <div class="validation-chart-card">
        <div class="validation-card-heading">
          <h3>Кривые precision–recall</h3>
          <div class="validation-scale" role="group" aria-label="Шкала precision">
            <button type="button" data-upper="0.2" aria-pressed="true">До 20 %</button>
            <button type="button" data-upper="1" aria-pressed="false">Полная шкала</button>
          </div>
        </div>
        <div class="validation-plot">
          <canvas id="validation-pr-chart" role="img" aria-describedby="validation-chart-caption"></canvas>
        </div>
        <p id="validation-chart-caption" class="validation-note"></p>
      </div>
      <div class="validation-rank-card">
        <h3>Рейтинг конфигураций</h3>
        <p class="validation-note">Нажмите на конфигурацию, чтобы выделить её кривую и посмотреть метрики по порогам.</p>
        <table class="validation-table validation-ranks" aria-label="Рейтинг по среднему Average Precision">
          <thead><tr><th scope="col">Конфигурация</th><th scope="col">Средний AP</th><th scope="col">Ст. откл.</th></tr></thead>
          <tbody id="validation-ranks"></tbody>
        </table>
      </div>
    </div>
    <section class="validation-threshold-card" aria-labelledby="validation-threshold-title">
      <h3 id="validation-threshold-title">Метрики при разных порогах</h3>
      <p id="validation-threshold-caption" class="validation-note"></p>
      <div class="validation-threshold-scroll" tabindex="0" role="region" aria-label="Таблица метрик по порогам">
        <table class="validation-table validation-thresholds" aria-describedby="validation-threshold-caption">
          <thead><tr>
            <th scope="col">Порог</th><th scope="col">Precision</th><th scope="col">Recall</th>
            <th scope="col">Найдено</th><th scope="col">Пропущено</th><th scope="col">Ложные срабатывания</th>
          </tr></thead>
          <tbody id="validation-thresholds"></tbody>
        </table>
      </div>
    </section>`;

  const find = selector => container.querySelector(selector);
  const rankBody = find("#validation-ranks");
  const thresholdBody = find("#validation-thresholds");
  const canvas = find("#validation-pr-chart");
  const scaleButtons = container.querySelectorAll(".validation-scale button");
  let selected = validation.winner;
  let activeThreshold = threshold;
  let upper = 0.2;
  let thresholdRows = [];
  const rankChoices = [];

  find("#validation-source").textContent = `${validation.dataset} · ${integer.format(validation.sample_count)} кривых · ${integer.format(validation.positive_count)} положительных · ${integer.format(validation.n_splits)} разбиений`;
  find("#validation-chart-caption").textContent = `Объединённые валидационные прогнозы. Маркер показывает выбранный порог. Пунктир у основания — доля класса 2 (${percent.format(prevalence)}).`;

  for (const id of ranked) {
    const row = rankBody.insertRow();
    row.dataset.configuration = id;
    if (id === validation.winner) row.classList.add("validation-leader");
    const config = appendCell(row, "", true);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "validation-rank-choice";
    const swatch = document.createElement("span");
    swatch.className = "validation-swatch";
    swatch.style.setProperty("--validation-color", styles[id].color);
    swatch.setAttribute("aria-hidden", "true");
    button.append(swatch, document.createTextNode(names[id]));
    config.append(button);
    appendCell(row, ap.format(configurations[id].average_precision_mean));
    appendCell(row, ap.format(configurations[id].average_precision_std));
    rankChoices.push({ id, row, button });
    row.addEventListener("click", () => {
      if (id === selected) return;
      selected = id;
      showConfiguration();
    });
  }

  const drawChart = createValidationChart(canvas, { configurations, styles, prevalence });

  function showThreshold(value) {
    activeThreshold = value;
    let point;
    for (const entry of thresholdRows) {
      const active = entry.point.threshold === activeThreshold;
      entry.row.classList.toggle("validation-active", active);
      entry.button.setAttribute("aria-pressed", String(active));
      if (active) point = entry.point;
    }
    let chartLabel = `Кривые precision–recall. Выбрана конфигурация «${names[selected]}».`;
    if (point && point.precision !== null) {
      chartLabel += ` При пороге ${thresholdFormat.format(value)} precision ${percent.format(point.precision)}, recall ${percent.format(point.recall)}.`;
    }
    canvas.setAttribute("aria-label", chartLabel);
    drawChart({ selected, point, upper });
  }

  function showConfiguration() {
    for (const { id, row, button } of rankChoices) {
      const active = id === selected;
      row.classList.toggle("validation-rank-selected", active);
      button.setAttribute("aria-pressed", String(active));
    }
    find("#validation-threshold-caption").textContent = names[selected];
    thresholdBody.replaceChildren();
    thresholdRows = configurations[selected].threshold_metrics.map(point => {
      const row = thresholdBody.insertRow();
      const cell = appendCell(row, "", true);
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = thresholdFormat.format(point.threshold);
      button.setAttribute("aria-label", `Применить порог ${button.textContent}`);
      button.addEventListener("click", () => onThresholdChange(point.threshold));
      cell.append(button);
      appendCell(row, point.precision === null ? "—" : percent.format(point.precision));
      appendCell(row, percent.format(point.recall));
      appendCell(row, integer.format(point.true_positives));
      appendCell(row, integer.format(point.false_negatives));
      appendCell(row, integer.format(point.false_positives));
      return { row, button, point };
    });
    showThreshold(activeThreshold);
  }

  for (const button of scaleButtons) {
    button.addEventListener("click", () => {
      upper = Number(button.dataset.upper);
      for (const item of scaleButtons) item.setAttribute("aria-pressed", String(item === button));
      showThreshold(activeThreshold);
    });
  }

  showConfiguration();
  return showThreshold;
}
