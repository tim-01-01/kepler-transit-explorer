import { createChart } from "./chart.js";
import { describeConfiguration, renderPredictionTable } from "./prediction-table.js";
import { renderValidationPanel } from "./validation.js";

const element = id => document.getElementById(id);
const renderChart = createChart(element("chart"), element("tooltip"));
const decimal = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 3 });
const FILE_LIMIT = 256 * 1024;
let request;
let curve;
let forecast;
let comparison;
let validationRequest;
let activeThreshold;
let updateValidationThreshold;

const tabs = [...element("dashboard-tabs").querySelectorAll('[role="tab"]')];
function selectTab(activeTab) {
  for (const tab of tabs) {
    const active = tab === activeTab;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    element(tab.getAttribute("aria-controls")).hidden = !active;
  }
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", event => {
    let position;
    switch (event.key) {
      case "ArrowLeft": position = (index + tabs.length - 1) % tabs.length; break;
      case "ArrowRight": position = (index + 1) % tabs.length; break;
      case "Home": position = 0; break;
      case "End": position = tabs.length - 1; break;
      default: return;
    }
    event.preventDefault();
    selectTab(tabs[position]);
    tabs[position].focus();
  });
});

function showText(id, text) {
  const target = element(id);
  target.textContent = text;
  target.hidden = !text;
}

function connection(online) {
  element("connection").dataset.state = online ? "online" : "offline";
  showText("connection", online ? "Сервер доступен" : "Сервер недоступен");
}

async function getJson(url, options, errorText) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    connection(false);
    throw new Error("Нет связи с сервером. Проверьте, что он запущен.");
  }
  connection(true);
  if (response.ok) return response.json();
  if (url === "/curves/csv" && response.status === 422) {
    throw new Error((await response.json()).error);
  }
  throw new Error(errorText);
}

function setThreshold(value) {
  activeThreshold = value;
  element("classification-threshold").value = String(value);
  updateValidationThreshold?.(value);
  renderForecast();
}

async function initializeValidation() {
  let metadata;
  try {
    metadata = await getJson(
      "/comparison/validation", {}, "Сравнение недоступно. Проверьте, что сервер загрузил набор моделей.",
    );
  } catch (error) {
    showText("validation-status", error.message);
    return null;
  }

  const { validation, configurations } = metadata;
  const names = Object.fromEntries(Object.entries(configurations).map(([id, configuration]) => {
    const { algorithm, featureCount } = describeConfiguration(configuration);
    const preprocessing = configuration.detrend ? "удаление тренда" : "нормализация";
    const features = configuration.periodic ? ` · ${featureCount} признаков` : "";
    return [id, `${algorithm} · ${preprocessing}${features}`];
  }));
  const select = element("classification-threshold");
  select.replaceChildren(...validation.thresholds.map(value => new Option(decimal.format(value), String(value))));
  updateValidationThreshold = renderValidationPanel(element("validation-panel"), {
    validation, names, threshold: validation.default_threshold, onThresholdChange: setThreshold,
  });
  comparison = metadata;
  element("comparison-panel").hidden = false;
  showText("comparison-message", "Загрузите кривую, чтобы сравнить прогнозы.");
  setThreshold(validation.default_threshold);
  return metadata;
}

function loadValidation() {
  if (comparison) return Promise.resolve(comparison);
  validationRequest ??= initializeValidation().finally(() => { validationRequest = null; });
  return validationRequest;
}

function reset(message) {
  request?.abort();
  curve = null;
  forecast = null;
  renderChart([]);
  element("download").disabled = true;
  element("forecast-result").hidden = true;
  element("forecast-options").hidden = true;
  element("comparison-table-wrap").hidden = true;
  element("comparison-rows").replaceChildren();
  element("retry").hidden = true;
  showText("source-error", "");
  showText("chart-source", "Фотометрический поток");
  showText("plot-empty", message);
  showText("measurement-count", "");
  showText("forecast-configuration", "");
  showText("forecast-message", "Ожидаем кривую блеска.");
  showText("comparison-message", "Загрузите кривую, чтобы сравнить прогнозы.");
}

function renderForecast() {
  if (comparison) showText("comparison-threshold", `Порог ${decimal.format(activeThreshold)}`);
  if (!forecast) return;

  const comparing = Array.isArray(forecast.predictions);
  let main = forecast;
  if (comparing) {
    const { configurations, validation } = comparison;
    const predictions = forecast.predictions.map(prediction => ({
      ...prediction,
      label: prediction.score >= activeThreshold ? validation.positive_label : 1,
    }));
    main = predictions.find(prediction => prediction.configuration === forecast.winner);
    const { algorithm, featureCount } = describeConfiguration(configurations[forecast.winner]);
    showText("forecast-configuration", `${algorithm} · ${featureCount} признаков`);
    renderPredictionTable(element("comparison-rows"), predictions, { configurations, winner: forecast.winner });
    showText("comparison-message", "");
  }

  element("class-tag").dataset.positive = String(main.label === 2);
  showText("class-tag", `Класс ${main.label}`);
  showText("prediction", main.label === 2 ? "Кандидат в экзопланеты" : "Модель не выделила кандидата");
  showText("score", decimal.format(main.score));
  element("score-meter").value = main.score;
  showText("threshold", comparing ? "" : `Порог классификации · ${decimal.format(forecast.threshold)}`);
  element("forecast-result").hidden = false;
  element("forecast-options").hidden = !comparing;
  element("comparison-table-wrap").hidden = !comparing;
}

async function predict(signal) {
  if (!curve) return;
  element("retry").hidden = true;
  showText("forecast-message", "Рассчитываем прогноз…");
  showText("comparison-message", "Рассчитываем прогнозы…");
  try {
    const metadata = await loadValidation();
    if (signal.aborted) return;
    const result = await getJson(metadata ? "/comparison/predict" : "/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ flux: curve.flux }),
      signal,
    }, "Не удалось получить прогноз.");
    if (signal.aborted) return;
    forecast = result;
    showText("forecast-message", "");
    renderForecast();
  } catch (error) {
    if (signal.aborted) return;
    showText("forecast-message", error.message);
    showText("comparison-message", "Прогнозы для текущей кривой недоступны.");
    element("retry").hidden = false;
  }
}

async function loadCurve(loader, title, filename) {
  reset("Загружаем измерения…");
  request = new AbortController();
  const { signal } = request;
  try {
    const data = await loader(signal);
    if (signal.aborted) return;
    curve = { flux: data.flux, filename };
    showText("chart-source", title);
    showText("plot-empty", "");
    showText("measurement-count", `${data.flux.length} измерений`);
    element("download").disabled = false;
    renderChart(data.flux);
  } catch (error) {
    if (signal.aborted) return;
    showText("source-error", error.message);
    showText("plot-empty", "Кривая блеска не загружена.");
    return;
  }
  await predict(signal);
}

function loadExample() {
  const selected = element("example");
  const name = selected.value;
  return loadCurve(
    signal => getJson(`/examples/${name}`, { signal }, "Не удалось загрузить пример из exoTrain.csv."),
    selected.selectedOptions[0].textContent,
    `kepler-${name}.csv`,
  );
}

for (const control of document.querySelectorAll('[name="source"]')) {
  control.addEventListener("change", () => {
    const upload = control.value === "upload";
    element("examples").hidden = upload;
    element("upload").hidden = !upload;
    element("file").value = "";
    if (upload) reset("Выберите CSV с кривой блеска.");
    else loadExample();
  });
}

element("example").addEventListener("change", loadExample);
element("classification-threshold").addEventListener("change", event => setThreshold(Number(event.target.value)));
element("retry").addEventListener("click", () => predict(request.signal));
element("file").addEventListener("change", event => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > FILE_LIMIT) {
    reset("Кривая блеска не загружена.");
    showText("source-error", "Размер CSV превышает 256 КБ.");
    return;
  }
  loadCurve(
    signal => getJson("/curves/csv", {
      method: "POST", body: file, headers: { "Content-Type": "text/csv" }, signal,
    }, "Не удалось прочитать CSV."),
    file.name,
    file.name,
  );
});

element("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([`${curve.flux.join(",")}\n`], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = curve.filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

loadValidation();
loadExample();
