const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });

export function createValidationChart(canvas, { configurations, styles, prevalence }) {
  const context = canvas.getContext("2d");
  let current;

  function redraw() {
    if (!current) return;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 150 || height < 120) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);

    const { selected, point, upper } = current;
    const left = width < 340 ? 48 : 57;
    const right = width - 22;
    const top = 34;
    const bottom = height - 49;
    const x = recall => left + recall * (right - left);
    const y = precision => bottom - precision / upper * (bottom - top);

    function line(x1, y1, x2, y2) {
      context.beginPath();
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
      context.stroke();
    }

    context.font = '12px "Segoe UI", sans-serif';
    context.fillStyle = "#a5b7ca";
    context.strokeStyle = "#2b3b50";
    context.lineWidth = 1;
    context.textAlign = "right";
    context.textBaseline = "middle";
    const ySteps = upper === 0.2 ? 4 : 5;
    for (let index = 0; index <= ySteps; index += 1) {
      const value = upper * index / ySteps;
      const position = y(value);
      line(left, position, right, position);
      context.fillText(percent.format(value), left - 8, position);
    }

    context.textAlign = "center";
    const xSteps = width < 340 ? 4 : 5;
    for (let index = 0; index <= xSteps; index += 1) {
      const value = index / xSteps;
      const position = x(value);
      line(position, top, position, bottom);
      context.fillText(percent.format(value), position, bottom + 13);
    }

    context.fillStyle = "#deebf5";
    context.fillText("Recall", (left + right) / 2, height - 13);
    context.textAlign = "left";
    context.fillText("Precision", left, 16);

    context.save();
    context.beginPath();
    context.rect(left, top, right - left, bottom - top);
    context.clip();

    if (prevalence <= upper) {
      context.strokeStyle = "#8596ab";
      context.setLineDash([2, 4]);
      line(left, y(prevalence), right, y(prevalence));
    }

    function drawCurve(id) {
      const { recall, precision } = configurations[id].precision_recall;
      const { color, dash } = styles[id];
      context.strokeStyle = color;
      context.globalAlpha = id === selected ? 1 : 0.65;
      context.lineWidth = id === selected ? 2.7 : 1.6;
      context.setLineDash(dash);
      context.beginPath();
      context.moveTo(x(recall[0]), y(precision[0]));
      // Recall decreases. Precision[i - 1] applies until the next recall value.
      for (let index = 1; index < recall.length; index += 1) {
        const position = x(recall[index]);
        context.lineTo(position, y(precision[index - 1]));
        context.lineTo(position, y(precision[index]));
      }
      context.stroke();
    }

    for (const id of Object.keys(configurations)) {
      if (id !== selected) drawCurve(id);
    }
    drawCurve(selected);
    context.restore();

    if (Number.isFinite(point?.precision) && point.precision <= upper) {
      context.setLineDash([]);
      context.beginPath();
      context.arc(x(point.recall), y(point.precision), 5, 0, 2 * Math.PI);
      context.fillStyle = styles[selected].color;
      context.fill();
      context.lineWidth = 2;
      context.strokeStyle = "#0c1826";
      context.stroke();
    }
  }

  new ResizeObserver(redraw).observe(canvas);
  return state => {
    current = state;
    redraw();
  };
}
