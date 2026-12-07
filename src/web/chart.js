const number = new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 5 });

function formatFlux(value) {
  if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e7)) {
    return value.toExponential(2);
  }
  return number.format(value);
}

export function createChart(canvas, tooltip) {
  const context = canvas.getContext("2d");
  let flux = [];
  let frame;

  function draw(selected = null) {
    const { width, height } = canvas.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    if (!flux.length || width < 140 || height < 100) return;

    const minimum = Math.min(...flux);
    const maximum = Math.max(...flux);
    const magnitude = Math.max(Math.abs(minimum), Math.abs(maximum)) || 1;
    const low = minimum / magnitude;
    const high = maximum / magnitude;
    const last = flux.length - 1;
    frame = { left: width < 400 ? 60 : 66, right: width - 19, top: 20, bottom: height - 52 };
    const { left, right, top, bottom } = frame;
    const x = index => left + index / last * (right - left);
    const y = value => high === low
      ? (top + bottom) / 2
      : bottom - 12 - ((value / magnitude - low) / (high - low)) * (bottom - top - 24);

    context.font = '12px "Segoe UI", sans-serif';
    context.fillStyle = "#a4b7cd";
    context.strokeStyle = "#25394d";
    context.lineWidth = 1;
    context.textAlign = "right";
    context.textBaseline = "middle";

    function gridLine(x1, y1, x2, y2) {
      context.beginPath();
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
      context.stroke();
    }

    const fractions = high === low ? [0] : [0, 0.25, 0.5, 0.75, 1];
    for (const fraction of fractions) {
      const value = (low * (1 - fraction) + high * fraction) * magnitude;
      const lineY = y(value);
      gridLine(left, lineY, right, lineY);
      context.fillText(formatFlux(value), left - 8, lineY, left - 13);
    }

    context.textAlign = "center";
    const indices = width < 440 ? [0, 1599, last] : [0, 799, 1599, 2399, last];
    for (const index of indices) {
      const lineX = x(index);
      gridLine(lineX, top, lineX, bottom);
      context.textAlign = index === last ? "right" : index === 0 ? "left" : "center";
      context.fillText(String(index + 1), lineX, bottom + 13);
    }
    gridLine(left, bottom, right, bottom);
    context.textAlign = "center";
    context.fillText("Номер измерения", (left + right) / 2, height - 16);

    function trace() {
      context.beginPath();
      context.moveTo(x(0), y(flux[0]));
      for (let index = 1; index <= last; index += 1) {
        context.lineTo(x(index), y(flux[index]));
      }
    }

    const gradient = context.createLinearGradient(0, top, 0, bottom);
    gradient.addColorStop(0, "#54e5ce31");
    gradient.addColorStop(1, "#54e5ce03");
    trace();
    context.lineTo(right, bottom);
    context.lineTo(left, bottom);
    context.closePath();
    context.fillStyle = gradient;
    context.fill();

    trace();
    context.strokeStyle = "#74ecd4";
    context.lineWidth = 1.25;
    context.stroke();

    if (selected !== null) {
      const pointX = x(selected);
      const pointY = y(flux[selected]);
      context.strokeStyle = "#92baba";
      context.lineWidth = 1;
      gridLine(pointX, top, pointX, bottom);
      context.beginPath();
      context.arc(pointX, pointY, 3.5, 0, Math.PI * 2);
      context.fillStyle = "#c6fff2";
      context.fill();
    }
  }

  function clearHover() {
    tooltip.hidden = true;
    draw();
  }

  canvas.addEventListener("pointermove", event => {
    if (event.pointerType === "touch" || !frame || !flux.length) return;
    const { left, right, top, bottom } = frame;
    const { offsetX, offsetY } = event;
    if (offsetX < left || offsetX > right || offsetY < top || offsetY > bottom) {
      if (!tooltip.hidden) clearHover();
      return;
    }
    const index = Math.round((offsetX - left) / (right - left) * (flux.length - 1));
    tooltip.textContent = `№ ${index + 1} · ${formatFlux(flux[index])}`;
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(offsetX + 12, canvas.clientWidth - tooltip.offsetWidth - 8)}px`;
    tooltip.style.top = `${Math.max(5, offsetY - 38)}px`;
    draw(index);
  });
  canvas.addEventListener("pointerleave", clearHover);
  new ResizeObserver(clearHover).observe(canvas.parentElement);

  return values => {
    flux = values;
    frame = null;
    clearHover();
  };
}
