for (const figure of document.querySelectorAll(".bundle-photo")) {
  const photo = figure.querySelector("img");
  const canvas = figure.querySelector("canvas");
  const draw = () => {
    if (!photo.naturalWidth) return;
    const boxes = JSON.parse(figure.dataset.bundleBoxes);
    canvas.width = Math.min(1600, photo.naturalWidth);
    canvas.height = Math.round(canvas.width * photo.naturalHeight / photo.naturalWidth);
    const pen = canvas.getContext("2d");
    if (!pen) return;
    const size = Math.max(14, Math.round(canvas.width / 50));
    pen.font = `bold ${size}px sans-serif`;
    pen.lineWidth = Math.max(2, size / 6);
    boxes.forEach((box, index) => {
      const [left, top, right, bottom] = box.xyxy_norm;
      const x = left * canvas.width;
      const y = top * canvas.height;
      const color = box.class === 302 ? "#86f9cf" : "#ffd870";
      pen.strokeStyle = color;
      pen.strokeRect(x, y, (right - left) * canvas.width, (bottom - top) * canvas.height);
      const label = String(index + 1);
      const width = pen.measureText(label).width + 8;
      const labelX = Math.min(x, canvas.width - width);
      const labelY = Math.max(size, y);
      pen.fillStyle = color;
      pen.fillRect(labelX, labelY - size, width, size + 3);
      pen.fillStyle = "#101820";
      pen.fillText(label, labelX + 4, labelY);
    });
  };
  const revealMissing = () => {
    if (photo.complete && !photo.naturalWidth) {
      figure.querySelector(".bundle-image-missing").hidden = false;
    }
  };
  photo.addEventListener("load", draw);
  photo.addEventListener("error", revealMissing);
  if (photo.complete) {
    draw();
    revealMissing();
  }
}
