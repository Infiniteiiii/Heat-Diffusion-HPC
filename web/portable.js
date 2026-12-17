// The static build embeds the same trained parameters and material presets as Python.
function estimatePeak(c, time, material, model) {
  if (!time) return c.edge;
  const area = c.width * c.height * c.sourceSize ** 2 / 1e6;
  const capacity = material.density * material.heat_capacity;
  const diffusion = material.conductivity / capacity * time / area;
  const rise = c.power * time / (capacity * c.thickness * 0.001 * area);
  const features = [
    Math.log1p(diffusion), 1 / (1 + 4 * diffusion), c.width / c.height,
    Math.min(c.sourceX, 1 - c.sourceX), Math.min(c.sourceY, 1 - c.sourceY), c.sourceSize
  ].map((value, i) => (value - model.center[i]) / model.scale[i]);
  let fraction = model.bias;
  model.hidden.forEach((weights, i) => {
    const input = weights.reduce((sum, w, j) => sum + w * features[j], model.offset[i]);
    fraction += model.output[i] * Math.tanh(input);
  });
  return c.edge + rise * Math.max(0, Math.min(1, fraction));
}

function portableSimulation(c, bundle) {
  const start = performance.now();
  const n = c.resolution;
  const material = bundle.materials[c.material];
  const capacity = material.density * material.heat_capacity;
  const diffusivity = material.conductivity / capacity;
  const dx = c.width / 1000 / (n - 1);
  const dy = c.height / 1000 / (n - 1);
  const xRate = diffusivity / (dx * dx);
  const yRate = diffusivity / (dy * dy);
  const steps = Math.ceil(c.duration / (0.45 / (xRate + yRate)));
  if (steps * (n - 2) ** 2 > 12000000) {
    throw new Error("Reduce duration or resolution, or increase plate dimensions.");
  }
  const dt = c.duration / steps;
  const rx = xRate * dt, ry = yRate * dt;
  let current = new Float64Array(n * n).fill(c.edge);
  let next = current.slice();
  const heat = new Float64Array(n * n);
  const side = c.sourceSize * (n - 1);
  function overlap(index, center) {
    const offset = center * (n - 1);
    return Math.max(0, Math.min(index + 0.5, offset + side / 2)
      - Math.max(index - 0.5, offset - side / 2));
  }
  const delta = dt * c.power / (side ** 2 * dx * dy * capacity * c.thickness * 0.001);
  for (let y = 1; y < n - 1; y++) {
    for (let x = 1; x < n - 1; x++) {
      heat[y * n + x] = delta * overlap(x, c.sourceX) * overlap(y, c.sourceY);
    }
  }
  const frames = [];
  const intervals = Math.min(48, steps);
  const indices = new Set();
  for (let i = 0; i <= intervals; i++) {
    const index = i * steps / intervals;
    // Match Python's round-to-even behavior when a capture falls between steps.
    indices.add(index % 2 === 0.5 ? Math.floor(index) : Math.round(index));
  }
  for (let step = 0; step <= steps; step++) {
    if (indices.has(step)) {
      const field = Array.from(current);
      const sum = field.reduce((total, v) => total + v - c.edge, 0);
      frames.push({time: step * dt, field, peak: Math.max(...field),
        minimum: Math.min(...field), mean: c.edge + sum / (n - 1) ** 2});
    }
    if (step === steps) break;
    for (let y = 1; y < n - 1; y++) {
      for (let i = y * n + 1; i < (y + 1) * n - 1; i++) {
        const v = current[i];
        next[i] = v + rx * (current[i-1] - 2*v + current[i+1])
          + ry * (current[i-n] - 2*v + current[i+n]) + heat[i];
      }
    }
    [current, next] = [next, current];
  }
  const solved = performance.now();
  for (const frame of frames) frame.prediction = estimatePeak(c, frame.time, material, bundle.model);
  const inferenceSeconds = (performance.now() - solved) / 1000;
  const outside = Object.keys(bundle.limits).filter(key =>
    c[key] < bundle.limits[key][0] || c[key] > bundle.limits[key][1]);
  for (const frame of frames) {
    const t = frame.time;
    frame.outsideDomain = t > 12 || (t > 0 && t < 0.5) ? [...outside, "time"] : outside;
  }
  return {frames, rows: n, columns: n, dt, steps, diffusivity, conductivity: material.conductivity,
    scaleMin: Math.min(...frames.map(f => f.minimum)), scaleMax: Math.max(...frames.map(f => f.peak)),
    solverSeconds: (solved - start) / 1000, inferenceSeconds, backend: "browser", report: bundle.model.report};
}
