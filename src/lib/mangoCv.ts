export const CV_SIZE = 500;

export type CanvasViewMode = 'vis' | 'orig' | 'mask';
export type SamplePresetKey = 'ripe' | 'unripe' | 'overripe' | 'non_mango';

export interface DefectBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  w: number;
  h: number;
  area: number;
}

export interface CvAnalysisResult {
  width: number;
  height: number;
  fruitArea: number;
  usedFallbackMask: boolean;
  isLikelyNonMango: boolean;
  isAbnormalMango: boolean;
  defectBoxesCount: number;
  nonMangoReason: string;
  defectPct: number;
  wrinkleIndex: number;
  textureScore: number;
  ripePct: number;
  unripePct: number;
  coreMangoHueShare: number;
  nonMangoHueShare: number;
  centerMangoShare: number;
  externalStatus: string;
  displayExternalStatus: string;
  externalStress: number;
  internalStatus: string;
  firmness: string;
  sugarLevel: string;
  shelfLifeDays: number;
  consoleText: string;
  gradioExternal: string;
  gradioInternal: string;
  gradioShelfLife: string;
  visCanvas: HTMLCanvasElement;
  origCanvas: HTMLCanvasElement;
  maskCanvas: HTMLCanvasElement;
  origPixels: Uint8ClampedArray;
}

export interface BatchItem {
  id: string;
  name: string;
  dataUrl: string;
  imgElement: HTMLImageElement | HTMLCanvasElement;
  forceNonMango: boolean;
  result: CvAnalysisResult | null;
}

export interface PipelineOptions {
  wrinkleDivisor?: number;
  defectVMax?: number;
  forceNonMango?: boolean;
}

export function rgbToOpenCvHsv(r: number, g: number, b: number): [number, number, number] {
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  const cMax = Math.max(rf, gf, bf);
  const cMin = Math.min(rf, gf, bf);
  const delta = cMax - cMin;

  let hDeg = 0;
  if (delta > 0) {
    if (cMax === rf) {
      hDeg = 60 * (((gf - bf) / delta) % 6);
    } else if (cMax === gf) {
      hDeg = 60 * ((bf - rf) / delta + 2);
    } else {
      hDeg = 60 * ((rf - gf) / delta + 4);
    }
  }
  if (hDeg < 0) hDeg += 360;

  const hCv = Math.round(hDeg / 2) % 181;
  const sCv = cMax === 0 ? 0 : Math.round((delta / cMax) * 255);
  const vCv = Math.round(cMax * 255);

  return [hCv, sCv, vCv];
}

function dilate5x5(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let hit = 0;
      for (let dy = -2; dy <= 2 && !hit; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        const rowOff = ny * w;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx >= 0 && nx < w && mask[rowOff + nx] === 1) {
            hit = 1;
            break;
          }
        }
      }
      out[y * w + x] = hit;
    }
  }
  return out;
}

function erode5x5(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let allSet = 1;
      for (let dy = -2; dy <= 2 && allSet; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) {
          allSet = 0;
          break;
        }
        const rowOff = ny * w;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= w || mask[rowOff + nx] !== 1) {
            allSet = 0;
            break;
          }
        }
      }
      out[y * w + x] = allSet;
    }
  }
  return out;
}

function morphOpenClose5x5(mask: Uint8Array, w: number, h: number): Uint8Array {
  const opened = dilate5x5(erode5x5(mask, w, h), w, h);
  return erode5x5(dilate5x5(opened, w, h), w, h);
}

function findLargestConnectedRegion(
  mask: Uint8Array,
  w: number,
  h: number
): { area: number; w: number; h: number } {
  const visited = new Uint8Array(w * h);
  let best = { area: 0, w, h };
  const stack: number[] = [];

  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const startIdx = y * w + x;
      if (mask[startIdx] !== 1 || visited[startIdx] === 1) continue;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let area = 0;
      visited[startIdx] = 1;
      stack.push(startIdx);

      while (stack.length > 0) {
        const idx = stack.pop()!;
        const cx = idx % w;
        const cy = (idx - cx) / w;
        area += 4;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        const neighbors = [
          cy > 1 ? idx - w * 2 : -1,
          cy < h - 2 ? idx + w * 2 : -1,
          cx > 1 ? idx - 2 : -1,
          cx < w - 2 ? idx + 2 : -1,
        ];
        for (let n = 0; n < 4; n++) {
          const nIdx = neighbors[n];
          if (nIdx >= 0 && mask[nIdx] === 1 && visited[nIdx] === 0) {
            visited[nIdx] = 1;
            stack.push(nIdx);
          }
        }
      }

      if (area > best.area) {
        best = {
          area,
          w: Math.max(1, maxX - minX + 2),
          h: Math.max(1, maxY - minY + 2),
        };
      }
    }
  }

  return best;
}

function findDefectRegions(defectMask: Uint8Array, w: number, h: number): DefectBox[] {
  const visited = new Uint8Array(w * h);
  const boxes: DefectBox[] = [];
  const stack: number[] = [];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const startIdx = y * w + x;
      if (defectMask[startIdx] !== 1 || visited[startIdx] === 1) continue;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let area = 0;
      visited[startIdx] = 1;
      stack.push(startIdx);

      while (stack.length > 0) {
        const idx = stack.pop()!;
        const cx = idx % w;
        const cy = (idx - cx) / w;
        area++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= w) continue;
            const nIdx = ny * w + nx;
            if (defectMask[nIdx] === 1 && visited[nIdx] === 0) {
              visited[nIdx] = 1;
              stack.push(nIdx);
            }
          }
        }
      }

      if (area >= 95) {
        const pad = 4;
        const x1 = Math.max(2, minX - pad);
        const y1 = Math.max(2, minY - pad);
        const x2 = Math.min(w - 3, maxX + pad);
        const y2 = Math.min(h - 3, maxY + pad);
        boxes.push({ x1, y1, x2, y2, w: x2 - x1, h: y2 - y1, area });
      }
    }
  }

  boxes.sort((a, b) => b.area - a.area);
  return boxes.slice(0, 6);
}

export function runMangoCvPipeline(
  sourceImg: HTMLImageElement | HTMLCanvasElement,
  options: PipelineOptions = {}
): CvAnalysisResult {
  const wDiv = options.wrinkleDivisor ?? 35.0;
  const dVMax = options.defectVMax ?? 85;

  const workCanvas = document.createElement('canvas');
  workCanvas.width = CV_SIZE;
  workCanvas.height = CV_SIZE;
  const workCtx = workCanvas.getContext('2d', { willReadFrequently: true })!;
  workCtx.drawImage(sourceImg, 0, 0, CV_SIZE, CV_SIZE);

  const origImageData = workCtx.getImageData(0, 0, CV_SIZE, CV_SIZE);
  const origPixels = new Uint8ClampedArray(origImageData.data);

  const totalPx = CV_SIZE * CV_SIZE;
  const gray = new Float32Array(totalPx);
  const hueArr = new Uint8Array(totalPx);
  const satArr = new Uint8Array(totalPx);
  const valArr = new Uint8Array(totalPx);
  const rawFruitMask = new Uint8Array(totalPx);

  let warmOrGreenFruitPx = 0;
  let blushOrBrownMangoPx = 0;
  let saturatedOrganicPx = 0;
  let nonMangoColorPx = 0;
  let humanSkinPx = 0;
  let centerMangoPx = 0;
  let centerTotalPx = 0;
  let highEdgePx = 0;

  for (let i = 0; i < totalPx; i++) {
    const idx = i * 4;
    const px = i % CV_SIZE;
    const py = (i - px) / CV_SIZE;
    const r = origPixels[idx];
    const g = origPixels[idx + 1];
    const b = origPixels[idx + 2];

    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;

    const [h, s, v] = rgbToOpenCvHsv(r, g, b);
    hueArr[i] = h;
    satArr[i] = s;
    valArr[i] = v;

    const isBg = h <= 180 && s <= 35 && v >= 210;
    rawFruitMask[i] = isBg ? 0 : 1;

    const inRipeHue = h >= 12 && h <= 36 && s >= 45 && v >= 45;
    const inUnripeHue = h >= 36 && h <= 86 && s >= 40 && v >= 40;
    const inMangoBlushOrLesion =
      ((h <= 11 || h >= 172) && s >= 40 && v >= 30 && v <= 210) ||
      (h <= 30 && s >= 25 && v >= 10 && v <= dVMax);

    if (h <= 22 && s >= 25 && s <= 155 && v >= 95 && v <= 245 && r > g && g >= b * 0.85) {
      humanSkinPx++;
    }

    const isMangoSurface = inRipeHue || inUnripeHue || (!isBg && inMangoBlushOrLesion);
    if (inRipeHue || inUnripeHue) {
      warmOrGreenFruitPx++;
    } else if (!isBg && inMangoBlushOrLesion) {
      blushOrBrownMangoPx++;
    } else if (!isBg && s >= 45 && v >= 35) {
      nonMangoColorPx++;
    }
    if (s >= 40 && v >= 25 && v <= 245) {
      saturatedOrganicPx++;
    }

    const inCenterBox = px >= 110 && px <= 390 && py >= 100 && py <= 400;
    if (inCenterBox) {
      centerTotalPx++;
      if (isMangoSurface) {
        centerMangoPx++;
      }
    }
  }

  let fruitMask = morphOpenClose5x5(rawFruitMask, CV_SIZE, CV_SIZE);
  const mainRegion = findLargestConnectedRegion(fruitMask, CV_SIZE, CV_SIZE);
  let fruitArea = 0;
  for (let i = 0; i < totalPx; i++) {
    if (fruitMask[i] === 1) fruitArea++;
  }

  let usedFallbackMask = false;
  if (fruitArea < 2000) {
    fruitMask = new Uint8Array(totalPx).fill(1);
    fruitArea = totalPx;
    usedFallbackMask = true;
  }

  const defectMask = new Uint8Array(totalPx);
  const ripeMask = new Uint8Array(totalPx);
  const unripeMask = new Uint8Array(totalPx);

  let defectCount = 0;
  let ripeCount = 0;
  let unripeCount = 0;

  for (let i = 0; i < totalPx; i++) {
    if (fruitMask[i] !== 1) continue;
    const h = hueArr[i];
    const s = satArr[i];
    const v = valArr[i];

    const isDarkLesion = h >= 0 && h <= 30 && s >= 20 && s <= 255 && v >= 10 && v <= dVMax;
    const isNecroticCharcoal = s < 35 && v >= 12 && v <= Math.max(45, dVMax - 18);

    if (isDarkLesion || isNecroticCharcoal) {
      defectMask[i] = 1;
      defectCount++;
    }
    if (h >= 12 && h <= 35 && s >= 45 && s <= 255 && v >= 50 && v <= 255) {
      ripeMask[i] = 1;
      ripeCount++;
    }
    if (h >= 35 && h <= 85 && s >= 40 && s <= 255 && v >= 40 && v <= 255) {
      unripeMask[i] = 1;
      unripeCount++;
    }
  }

  const defectPct = (defectCount / fruitArea) * 100.0;
  const ripePct = (ripeCount / fruitArea) * 100.0;
  const unripePct = (unripeCount / fruitArea) * 100.0;

  let lapSum = 0;
  let lapSamples = 0;
  for (let y = 1; y < CV_SIZE - 1; y++) {
    const rowOff = y * CV_SIZE;
    for (let x = 1; x < CV_SIZE - 1; x++) {
      const idx = rowOff + x;
      if (fruitMask[idx] === 1) {
        const lapVal = Math.abs(
          4 * gray[idx] -
            gray[idx - 1] -
            gray[idx + 1] -
            gray[idx - CV_SIZE] -
            gray[idx + CV_SIZE]
        );
        lapSum += lapVal;
        lapSamples++;
        if (lapVal > 28) {
          highEdgePx++;
        }
      }
    }
  }

  const textureScore = lapSamples > 0 ? lapSum / lapSamples : 0.0;
  const wrinkleIndex = Math.min(100.0, Math.max(0.0, (textureScore / wDiv) * 100.0));

  const coreMangoHueShare = (warmOrGreenFruitPx / Math.max(1, fruitArea)) * 100.0;
  const totalMangoPeelShare = ((warmOrGreenFruitPx + blushOrBrownMangoPx) / Math.max(1, fruitArea)) * 100.0;
  const nonMangoHueShare = (nonMangoColorPx / Math.max(1, fruitArea)) * 100.0;
  const centerMangoShare = (centerMangoPx / Math.max(1, centerTotalPx)) * 100.0;
  const highEdgeShare = (highEdgePx / Math.max(1, lapSamples)) * 100.0;
  const skinShare = (humanSkinPx / Math.max(1, fruitArea)) * 100.0;
  const organicShare = (saturatedOrganicPx / totalPx) * 100.0;
  const fruitCoveragePct = (fruitArea / totalPx) * 100.0;

  const boxW = Math.max(1, mainRegion.w);
  const boxH = Math.max(1, mainRegion.h);
  const aspectRatio = Math.max(boxW / boxH, boxH / boxW);
  const bboxArea = boxW * boxH;
  const fillRatio = mainRegion.area / Math.max(1, bboxArea);
  const isScatteredScene =
    mainRegion.area < fruitArea * 0.28 || aspectRatio > 2.35 || fillRatio < 0.34;

  const isLikelyNonMango =
    options.forceNonMango === true ||
    coreMangoHueShare < 16.0 ||
    totalMangoPeelShare < 32.0 ||
    centerMangoShare < 34.0 ||
    nonMangoHueShare > totalMangoPeelShare * 0.68 ||
    (skinShare > 3.5 && coreMangoHueShare < 26.0) ||
    (highEdgeShare > 24.0 && coreMangoHueShare < 28.0) ||
    (isScatteredScene && coreMangoHueShare < 28.0) ||
    organicShare < 10.0;

  const nonMangoReason = isLikelyNonMango
    ? `NOT A MANGO IMAGE — Mango peel hue coverage is only ${coreMangoHueShare.toFixed(
        1
      )}% (center match: ${centerMangoShare.toFixed(1)}%, non-mango hues: ${nonMangoHueShare.toFixed(
        1
      )}%, ROI coverage: ${fruitCoveragePct.toFixed(1)}%). Please upload a clear mango fruit photo.`
    : '';

  const defectBoxes = findDefectRegions(defectMask, CV_SIZE, CV_SIZE);
  const isAbnormalMango =
    !isLikelyNonMango && (defectPct >= 2.2 || defectBoxes.length >= 1 || wrinkleIndex >= 55.0);

  let externalStatus = 'Abnormal / Heavy Dark Spots & Decay';
  if (defectPct < 2.2 && defectBoxes.length === 0 && wrinkleIndex < 55.0) {
    externalStatus = 'Normal / Fresh & Clean Surface';
  } else if (defectPct < 8.5 && wrinkleIndex < 78.0) {
    externalStatus = 'Abnormal / Mild Dark Spots or Texture Shift';
  }

  const externalStress = Math.min(
    100.0,
    ripePct * 0.35 + defectPct * 3.8 + wrinkleIndex * 0.28
  );

  let internalStatus = '';
  let firmness = '';
  let sugarLevel = '';
  let rawShelfLife = 0;

  if (unripePct >= ripePct && defectPct < 3.5 && defectBoxes.length === 0) {
    internalStatus = 'Firm & Tangy (Low Sugar / Unripe Core)';
    firmness = 'High';
    sugarLevel = 'Low';
    rawShelfLife = 9.0 - defectPct * 0.5 - wrinkleIndex * 0.02;
  } else if (externalStress < 48.0 && defectPct < 3.0 && defectBoxes.length === 0) {
    internalStatus = 'Sweet & Juicy (Peak Ripeness)';
    firmness = 'Medium-High';
    sugarLevel = 'Optimal';
    rawShelfLife = 5.0 - defectPct * 0.5 - wrinkleIndex * 0.02;
  } else {
    internalStatus = 'Abnormal / Internal Bruise & Rot Risk';
    firmness = 'Low (Soft / Damaged)';
    sugarLevel = 'High / Fermenting';
    rawShelfLife = 2.2 - defectPct * 0.25 - wrinkleIndex * 0.01;
  }

  const clampedShelf = Math.max(0.5, Math.min(12.0, rawShelfLife));
  const shelfLifeDays = Math.round(clampedShelf * 10) / 10;

  const visData = new ImageData(new Uint8ClampedArray(origPixels), CV_SIZE, CV_SIZE);
  const maskData = new ImageData(CV_SIZE, CV_SIZE);
  const vPx = visData.data;
  const mPx = maskData.data;

  for (let i = 0; i < totalPx; i++) {
    const idx = i * 4;
    if (defectMask[i] === 1) {
      vPx[idx] = 255;
      vPx[idx + 1] = 0;
      vPx[idx + 2] = 0;
      vPx[idx + 3] = 255;
    }

    if (fruitMask[i] === 0) {
      mPx[idx] = 15;
      mPx[idx + 1] = 23;
      mPx[idx + 2] = 42;
      mPx[idx + 3] = 255;
    } else if (defectMask[i] === 1) {
      mPx[idx] = 255;
      mPx[idx + 1] = 30;
      mPx[idx + 2] = 30;
      mPx[idx + 3] = 255;
    } else if (ripeMask[i] === 1) {
      mPx[idx] = 245;
      mPx[idx + 1] = 158;
      mPx[idx + 2] = 11;
      mPx[idx + 3] = 255;
    } else if (unripeMask[i] === 1) {
      mPx[idx] = 16;
      mPx[idx + 1] = 185;
      mPx[idx + 2] = 129;
      mPx[idx + 3] = 255;
    } else {
      mPx[idx] = 148;
      mPx[idx + 1] = 163;
      mPx[idx + 2] = 184;
      mPx[idx + 3] = 255;
    }
  }

  const visCanvas = document.createElement('canvas');
  visCanvas.width = CV_SIZE;
  visCanvas.height = CV_SIZE;
  const visCtx = visCanvas.getContext('2d')!;
  visCtx.putImageData(visData, 0, 0);

  if (isLikelyNonMango) {
    visCtx.fillStyle = 'rgba(127, 17, 29, 0.92)';
    visCtx.fillRect(6, 8, 488, 84);
    visCtx.strokeStyle = '#ff4d4d';
    visCtx.lineWidth = 2;
    visCtx.strokeRect(6, 8, 488, 84);

    visCtx.font = 'bold 16px "JetBrains Mono", monospace';
    visCtx.textBaseline = 'alphabetic';
    visCtx.fillStyle = '#FF6B6B';
    visCtx.fillText('STATUS: NOT A MANGO IMAGE', 14, 32);

    visCtx.font = 'bold 13px "JetBrains Mono", monospace';
    visCtx.fillStyle = '#FFD166';
    visCtx.fillText(`Mango Peel Match: ${coreMangoHueShare.toFixed(1)}% (Too Low)`, 14, 56);

    visCtx.fillStyle = '#FFFFFF';
    visCtx.fillText('Please upload a valid mango fruit photo', 14, 80);
  } else {
    defectBoxes.forEach((box, bIdx) => {
      visCtx.strokeStyle = '#FF2A2A';
      visCtx.lineWidth = 2.5;
      visCtx.strokeRect(box.x1, box.y1, box.w, box.h);

      const tag = `DEFECT #${bIdx + 1}`;
      visCtx.font = 'bold 11px "JetBrains Mono", monospace';
      const tagW = visCtx.measureText(tag).width + 8;
      const tagY = box.y1 > 106 ? box.y1 - 16 : box.y2 + 2;
      visCtx.fillStyle = 'rgba(185, 28, 28, 0.92)';
      visCtx.fillRect(box.x1, tagY, tagW, 15);
      visCtx.fillStyle = '#FFFFFF';
      visCtx.fillText(tag, box.x1 + 4, tagY + 11);
    });

    visCtx.fillStyle = 'rgba(6, 10, 18, 0.78)';
    visCtx.fillRect(6, 8, 488, 84);
    visCtx.strokeStyle = isAbnormalMango ? 'rgba(251, 113, 133, 0.65)' : 'rgba(52, 211, 153, 0.55)';
    visCtx.lineWidth = 1.5;
    visCtx.strokeRect(6, 8, 488, 84);

    visCtx.font = 'bold 13px "JetBrains Mono", monospace';
    visCtx.textBaseline = 'alphabetic';

    visCtx.fillStyle = isAbnormalMango ? '#FB7185' : '#34D399';
    visCtx.fillText(
      isAbnormalMango ? `STATUS: ABNORMAL (${externalStatus})` : `Ext: ${externalStatus}`,
      14,
      30
    );

    visCtx.fillStyle = '#FBBF24';
    visCtx.fillText(`Int: ${firmness} | ${sugarLevel}`, 14, 55);

    visCtx.fillStyle = '#67E8F9';
    visCtx.fillText(
      `Shelf Life: ~${shelfLifeDays.toFixed(1)} days | Defect: ${defectPct.toFixed(2)}%`,
      14,
      80
    );
  }

  const origCanvas = document.createElement('canvas');
  origCanvas.width = CV_SIZE;
  origCanvas.height = CV_SIZE;
  origCanvas.getContext('2d')!.putImageData(origImageData, 0, 0);

  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = CV_SIZE;
  maskCanvas.height = CV_SIZE;
  maskCanvas.getContext('2d')!.putImageData(maskData, 0, 0);

  const consoleText = isLikelyNonMango
    ? [
        '=== SOFTWARE-ONLY FRUIT ANALYSIS ===',
        'Detection Result : NOT A MANGO IMAGE',
        `  - Mango Peel Hue Match : ${coreMangoHueShare.toFixed(1)}% | Non-Mango Hue: ${nonMangoHueShare.toFixed(1)}%`,
        'External Quality : Not Applicable (Not a Mango Image)',
        'Internal Quality : Not Applicable (Not a Mango Image)',
        'Shelf Life       : N/A — Please upload a mango fruit image',
      ].join('\n')
    : [
        '=== SOFTWARE-ONLY FRUIT ANALYSIS ===',
        `Mango Condition  : ${isAbnormalMango ? 'ABNORMAL MANGO DETECTED' : 'NORMAL HEALTHY MANGO'}`,
        `External Quality : ${externalStatus}`,
        `  - Defect Area  : ${defectPct.toFixed(2)}% (${defectBoxes.length} marked spot(s)) | Wrinkle Index: ${wrinkleIndex.toFixed(1)}/100`,
        `Internal Quality : ${internalStatus}`,
        `  - Inferred Firmness: ${firmness} | Sugar Trend: ${sugarLevel}`,
        `Shelf Life       : ~${shelfLifeDays.toFixed(1)} days remaining`,
      ].join('\n');

  return {
    width: CV_SIZE,
    height: CV_SIZE,
    fruitArea,
    usedFallbackMask,
    isLikelyNonMango,
    isAbnormalMango,
    defectBoxesCount: defectBoxes.length,
    nonMangoReason,
    defectPct,
    wrinkleIndex,
    textureScore,
    ripePct,
    unripePct,
    coreMangoHueShare,
    nonMangoHueShare,
    centerMangoShare,
    externalStatus,
    displayExternalStatus: isLikelyNonMango ? 'NOT A MANGO IMAGE' : externalStatus,
    externalStress,
    internalStatus: isLikelyNonMango ? 'Not Applicable (Not a Mango Image)' : internalStatus,
    firmness: isLikelyNonMango ? 'N/A' : firmness,
    sugarLevel: isLikelyNonMango ? 'N/A' : sugarLevel,
    shelfLifeDays,
    consoleText,
    gradioExternal: isLikelyNonMango
      ? `NOT A MANGO IMAGE (Mango Hue Match: ${coreMangoHueShare.toFixed(1)}%)`
      : `${isAbnormalMango ? '[ABNORMAL] ' : ''}${externalStatus} | Defect Area: ${defectPct.toFixed(
          2
        )}% | Wrinkle Index: ${wrinkleIndex.toFixed(1)}/100`,
    gradioInternal: isLikelyNonMango
      ? 'Not Applicable — Uploaded image is not a mango'
      : `${internalStatus} | Firmness: ${firmness} | Sugar Trend: ${sugarLevel}`,
    gradioShelfLife: isLikelyNonMango
      ? 'N/A (Not a Mango Image)'
      : `~${shelfLifeDays.toFixed(1)} days remaining`,
    visCanvas,
    origCanvas,
    maskCanvas,
    origPixels,
  };
}

export function createPresetCanvas(type: SamplePresetKey): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = CV_SIZE;
  c.height = CV_SIZE;
  const ctx = c.getContext('2d');
  if (!ctx) return c;

  if (type === 'non_mango') {
    ctx.fillStyle = '#f4f6f8';
    ctx.fillRect(0, 0, 500, 500);

    ctx.fillStyle = 'rgba(20, 25, 35, 0.14)';
    ctx.beginPath();
    ctx.ellipse(250, 405, 115, 18, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#dc2626';
    ctx.beginPath();
    ctx.arc(215, 265, 105, 0, Math.PI * 2);
    ctx.arc(285, 265, 105, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#4a2c18';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(250, 175);
    ctx.quadraticCurveTo(255, 130, 272, 115);
    ctx.stroke();

    ctx.fillStyle = '#16a34a';
    ctx.beginPath();
    ctx.ellipse(285, 138, 28, 12, -0.4, 0, Math.PI * 2);
    ctx.fill();

    return c;
  }

  ctx.fillStyle = '#f4f6f8';
  ctx.fillRect(0, 0, 500, 500);

  ctx.save();
  ctx.fillStyle = 'rgba(20, 25, 35, 0.16)';
  ctx.beginPath();
  ctx.ellipse(255, 418, 125, 22, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(250, 82);
  ctx.bezierCurveTo(355, 82, 392, 185, 368, 295);
  ctx.bezierCurveTo(348, 385, 285, 422, 238, 416);
  ctx.bezierCurveTo(175, 408, 128, 335, 136, 232);
  ctx.bezierCurveTo(143, 138, 188, 82, 250, 82);
  ctx.closePath();
  ctx.clip();

  const grad = ctx.createLinearGradient(130, 80, 380, 420);
  if (type === 'unripe') {
    grad.addColorStop(0, '#4d9c28');
    grad.addColorStop(0.65, '#3b821e');
    grad.addColorStop(1, '#65a332');
  } else if (type === 'ripe') {
    grad.addColorStop(0, '#f59e0b');
    grad.addColorStop(0.55, '#eab308');
    grad.addColorStop(1, '#ef6c2f');
  } else {
    grad.addColorStop(0, '#d97706');
    grad.addColorStop(0.6, '#ca8a04');
    grad.addColorStop(1, '#9a3412');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(120, 70, 280, 360);

  let seed = type === 'unripe' ? 101 : type === 'ripe' ? 202 : 303;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  const lineCount = type === 'unripe' ? 45 : type === 'ripe' ? 95 : 230;
  for (let i = 0; i < lineCount; i++) {
    const x1 = 140 + rand() * 230;
    const y1 = 95 + rand() * 310;
    const len = type === 'overripe' ? 12 + rand() * 18 : 4 + rand() * 7;
    const ang = rand() * Math.PI * 2;
    ctx.strokeStyle =
      type === 'overripe' ? 'rgba(55, 22, 10, 0.28)' : 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = type === 'overripe' ? 1.5 : 1;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 + Math.cos(ang) * len, y1 + Math.sin(ang) * len);
    ctx.stroke();
  }

  const spotCount = type === 'unripe' ? 2 : type === 'ripe' ? 5 : 26;
  for (let s = 0; s < spotCount; s++) {
    const sx = 165 + rand() * 185;
    const sy = 125 + rand() * 255;
    const sr = type === 'overripe' ? 6 + rand() * 11 : 2 + rand() * 2.5;
    ctx.fillStyle = 'rgba(24, 10, 6, 0.88)';
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx.fill();
  }

  const sheen = ctx.createRadialGradient(210, 155, 8, 210, 155, 95);
  sheen.addColorStop(0, 'rgba(255, 255, 255, 0.25)');
  sheen.addColorStop(1, 'rgba(255, 255, 255, 0)');
  ctx.fillStyle = sheen;
  ctx.fillRect(130, 80, 250, 330);

  ctx.restore();

  ctx.fillStyle = '#5c4028';
  ctx.fillRect(241, 63, 18, 24);

  return c;
}

export const PYTHON_PIPELINE_SOURCE = `import cv2
import numpy as np
import gradio as gr
from PIL import Image

def infer_quality_and_shelf_life(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load the selected image.")
        return

    img = cv2.resize(img, (500, 500))
    vis = img.copy()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    bg_mask = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 35, 255]))
    fruit_mask = cv2.bitwise_not(bg_mask)
    kernel = np.ones((5, 5), np.uint8)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_OPEN, kernel)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_CLOSE, kernel)

    fruit_area = cv2.countNonZero(fruit_mask)
    if fruit_area < 2000:
        fruit_mask = np.ones(gray.shape, dtype=np.uint8) * 255
        fruit_area = cv2.countNonZero(fruit_mask)

    dark_mask = cv2.inRange(hsv, np.array([0, 30, 15]), np.array([25, 255, 65]))
    defect_mask = cv2.bitwise_and(dark_mask, fruit_mask)
    defect_pct = (cv2.countNonZero(defect_mask) / fruit_area) * 100.0

    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    texture_score = float(np.mean(laplacian[fruit_mask > 0]))
    wrinkle_index = min(100.0, max(0.0, (texture_score / 35.0) * 100.0))

    ripe_color_mask = cv2.inRange(hsv, np.array([15, 45, 50]), np.array([34, 255, 255]))
    unripe_color_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))

    ripe_pct = (cv2.countNonZero(cv2.bitwise_and(ripe_color_mask, fruit_mask)) / fruit_area) * 100.0
    unripe_pct = (cv2.countNonZero(cv2.bitwise_and(unripe_color_mask, fruit_mask)) / fruit_area) * 100.0

    if defect_pct < 3.0 and wrinkle_index < 55.0:
        external_status = "Fresh / Clean Surface"
    elif defect_pct < 12.0 and wrinkle_index < 80.0:
        external_status = "Fair / Mild Spots or Texture Shift"
    else:
        external_status = "Degraded / Heavy Spots or Wrinkling"

    external_stress = min(100.0, (ripe_pct * 0.4) + (defect_pct * 2.5) + (wrinkle_index * 0.25))

    if unripe_pct >= ripe_pct and defect_pct < 5.0:
        internal_status = "Firm & Tangy (Low Sugar / Unripe Core)"
        firmness = "High"
        sugar_level = "Low"
        raw_shelf_life = 9.0 - (defect_pct * 0.5) - (wrinkle_index * 0.02)
    elif external_stress < 55.0 and defect_pct < 8.0:
        internal_status = "Sweet & Juicy (Peak Ripeness)"
        firmness = "Medium-High"
        sugar_level = "Optimal"
        raw_shelf_life = 5.0 - (defect_pct * 0.5) - (wrinkle_index * 0.02)
    else:
        internal_status = "Softening / Overripe or Internal Bruise Risk"
        firmness = "Low (Soft)"
        sugar_level = "High / Fermenting"
        raw_shelf_life = 2.0 - (defect_pct * 0.3) - (wrinkle_index * 0.01)

    shelf_life_days = round(max(0.5, min(12.0, raw_shelf_life)), 1)
    vis[defect_mask > 0] = [0, 0, 255]

    print("\\n=== SOFTWARE-ONLY FRUIT ANALYSIS ===")
    print(f"External Quality : {external_status}")
    print(f"  - Defect Area  : {defect_pct:.2f}% | Wrinkle Index: {wrinkle_index:.1f}/100")
    print(f"Internal Quality : {internal_status}")
    print(f"  - Inferred Firmness: {firmness} | Sugar Trend: {sugar_level}")
    print(f"Shelf Life       : ~{shelf_life_days} days remaining")

    cv2.putText(vis, f"Ext: {external_status}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(vis, f"Int: {firmness} | {sugar_level}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 2)
    cv2.putText(vis, f"Shelf Life: ~{shelf_life_days} days", (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)`;
