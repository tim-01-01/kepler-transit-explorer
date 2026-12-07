const scoreFormat = new Intl.NumberFormat("ru-RU", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 3,
});

const algorithmNames = {
  logistic: "Логистическая регрессия",
  random_forest: "Случайный лес",
};

export function describeConfiguration(configuration) {
  return {
    algorithm: algorithmNames[configuration.classifier] ?? configuration.classifier,
    preprocessing: configuration.detrend ? "Удаление тренда и нормализация" : "Простая нормализация",
    featureCount: configuration.periodic ? 19 : 13,
  };
}

function textElement(document, tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

export function renderPredictionTable(tbody, predictions, { configurations, winner }) {
  const document = tbody.ownerDocument;
  const rows = [];

  for (const { configuration, score, label } of predictions) {
    const description = describeConfiguration(configurations[configuration]);
    const row = document.createElement("tr");
    row.className = "prediction-table-row";
    row.dataset.configuration = configuration;

    const heading = document.createElement("th");
    heading.scope = "row";
    heading.append(textElement(document, "span", "prediction-model-name", description.algorithm));
    if (configuration === winner) {
      row.dataset.winner = "true";
      heading.append(textElement(document, "span", "prediction-winner", "Лидер на валидации"));
    }
    heading.append(textElement(
      document, "span", "prediction-model-detail",
      `${description.preprocessing} · ${description.featureCount} признаков`,
    ));

    const scoreCell = textElement(document, "td", "prediction-table-score", scoreFormat.format(score));
    const classCell = document.createElement("td");
    classCell.className = "prediction-table-label";
    const badge = textElement(document, "span", "class-tag prediction-table-class", `Класс ${label}`);
    badge.dataset.positive = String(label === 2);
    classCell.append(badge);

    row.append(heading, scoreCell, classCell);
    if (configuration === winner) rows.unshift(row);
    else rows.push(row);
  }

  tbody.replaceChildren(...rows);
}
