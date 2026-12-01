import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  FileCode,
  FileSpreadsheet,
  Info,
  RotateCcw,
  RotateCw,
  Terminal,
  Upload,
  X,
  XCircle,
} from 'lucide-react';
import {
  BatchItem,
  CanvasViewMode,
  createPresetCanvas,
  CV_SIZE,
  rgbToOpenCvHsv,
  runMangoCvPipeline,
  SamplePresetKey,
} from './lib/mangoCv';
import { NotebookModal } from './components/NotebookModal';

interface ToastMessage {
  id: string;
  message: string;
  tone: 'info' | 'success' | 'warn' | 'error';
}

interface CrosshairProbe {
  x: number;
  y: number;
  r: number;
  g: number;
  b: number;
  h: number;
  s: number;
  v: number;
}

export default function App() {
  const [batchItems, setBatchItems] = useState<BatchItem[]>([]);
  const [activeItemId, setActiveItemId] = useState<string | null>(null);
  const [canvasViewMode, setCanvasViewMode] = useState<CanvasViewMode>('vis');
  const [wrinkleDivisor, setWrinkleDivisor] = useState<number>(35);
  const [defectVMax, setDefectVMax] = useState<number>(85);
  const [isScanning, setIsScanning] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [uploadHint, setUploadHint] = useState<string>(
    'Drop an image here, paste from clipboard, or click to select from your device. The analyser runs the 500x500 CV pipeline locally.'
  );
  const [notebookOpen, setNotebookOpen] = useState<boolean>(false);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const [probe, setProbe] = useState<CrosshairProbe | null>(null);

  const cvCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const scanTimerRef = useRef<number | null>(null);

  const pushToast = useCallback(
    (message: string, tone: ToastMessage['tone'] = 'info') => {
      const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      setToasts((prev) => [...prev, { id, message, tone }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 3200);
    },
    []
  );

  const copyTextSafe = useCallback(
    async (text: string, successMsg: string) => {
      if (!text.trim()) return;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          pushToast(successMsg, 'success');
          return;
        }
      } catch {
        // Fallback to execCommand below
      }
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand('copy');
        pushToast(successMsg, 'success');
      } catch {
        pushToast('Copy failed in this browser context.', 'error');
      }
      document.body.removeChild(ta);
    },
    [pushToast]
  );

  const activeItem = useMemo(
    () => batchItems.find((item) => item.id === activeItemId) ?? null,
    [batchItems, activeItemId]
  );

  const analyzedItems = useMemo(
    () => batchItems.filter((item) => item.result !== null),
    [batchItems]
  );

  const telemetry = useMemo(() => {
    if (analyzedItems.length === 0) {
      return { count: 0, meanDefect: '--', meanShelf: '--' };
    }
    const avgDef =
      analyzedItems.reduce((acc, x) => acc + (x.result?.defectPct ?? 0), 0) /
      analyzedItems.length;
    const avgShelf =
      analyzedItems.reduce((acc, x) => acc + (x.result?.shelfLifeDays ?? 0), 0) /
      analyzedItems.length;
    return {
      count: analyzedItems.length,
      meanDefect: `${avgDef.toFixed(2)}%`,
      meanShelf: `~${avgShelf.toFixed(1)}d`,
    };
  }, [analyzedItems]);

  // Paint active canvas whenever active item, result, or view mode changes
  useEffect(() => {
    const canvas = cvCanvasRef.current;
    if (!canvas || !activeItem?.result) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const res = activeItem.result;
    ctx.clearRect(0, 0, CV_SIZE, CV_SIZE);
    if (canvasViewMode === 'orig') {
      ctx.drawImage(res.origCanvas, 0, 0);
    } else if (canvasViewMode === 'mask') {
      ctx.drawImage(res.maskCanvas, 0, 0);
    } else {
      ctx.drawImage(res.visCanvas, 0, 0);
    }
  }, [activeItem, canvasViewMode]);

  const selectAndAnalyzeItem = useCallback(
    (
      itemId: string,
      overrideWrinkle?: number,
      overrideVMax?: number
    ) => {
      setActiveItemId(itemId);
      setIsScanning(true);

      if (scanTimerRef.current !== null) {
        window.clearTimeout(scanTimerRef.current);
      }

      scanTimerRef.current = window.setTimeout(() => {
        const wDiv = overrideWrinkle ?? wrinkleDivisor;
        const dVMax = overrideVMax ?? defectVMax;

        setBatchItems((prev) =>
          prev.map((item) => {
            if (item.id !== itemId || item.result !== null) return item;
            const computed = runMangoCvPipeline(item.imgElement, {
              wrinkleDivisor: wDiv,
              defectVMax: dVMax,
              forceNonMango: item.forceNonMango,
            });
            return { ...item, result: computed };
          })
        );
        setIsScanning(false);
      }, 140);
    },
    [wrinkleDivisor, defectVMax]
  );

  const ingestFiles = useCallback(
    (files: File[]) => {
      if (!files.length) return;

      const validFiles = files.filter((f) => {
        if (!f) return false;
        if (f.type && f.type.startsWith('image/')) return true;
        return /\.(jpe?g|png|webp|gif|bmp|avif)$/i.test(f.name || '');
      });

      if (validFiles.length === 0) {
        setUploadHint('Selected file is not a supported image format (JPG, PNG, WEBP, GIF, BMP).');
        pushToast('Please select valid image files (JPG, PNG, WEBP).', 'warn');
        return;
      }

      setUploadHint(`Decoding ${validFiles.length} image file(s) for 500x500 CV inference...`);

      let completedCount = 0;

      validFiles.forEach((file) => {
        const safeName = file.name || 'uploaded_image.png';
        let objectUrl = '';
        try {
          objectUrl = URL.createObjectURL(file);
        } catch {
          objectUrl = '';
        }

        const finalizeLoadedImage = (
          imgEl: HTMLImageElement,
          previewSrc: string
        ) => {
          const newItem: BatchItem = {
            id: `upload_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            name: safeName,
            dataUrl: previewSrc,
            imgElement: imgEl,
            forceNonMango: false,
            result: runMangoCvPipeline(imgEl, {
              wrinkleDivisor,
              defectVMax,
              forceNonMango: false,
            }),
          };

          setBatchItems((prev) => [...prev, newItem]);
          setActiveItemId(newItem.id);
          completedCount++;

          if (completedCount === validFiles.length) {
            setUploadHint(
              'Drop an image here, paste from clipboard, or click to select from your device.'
            );
            pushToast(`Analyzed ${completedCount} image(s).`, 'success');
          }
        };

        const decodeWithFileReader = () => {
          const reader = new FileReader();
          reader.onload = (ev) => {
            const dataUrl = typeof ev.target?.result === 'string' ? ev.target.result : '';
            if (!dataUrl) {
              setUploadHint(`Could not read ${safeName}.`);
              pushToast(`Failed to read ${safeName}.`, 'error');
              return;
            }
            const imgEl = new Image();
            imgEl.onload = () => finalizeLoadedImage(imgEl, dataUrl);
            imgEl.onerror = () => {
              setUploadHint(`Unsupported or corrupted image: ${safeName}.`);
              pushToast(`Could not decode ${safeName}.`, 'error');
            };
            imgEl.src = dataUrl;
          };
          reader.onerror = () => {
            setUploadHint(`Error reading ${safeName} from disk.`);
            pushToast(`Failed to read ${safeName}.`, 'error');
          };
          reader.readAsDataURL(file);
        };

        if (objectUrl) {
          const imgEl = new Image();
          imgEl.onload = () => {
            let thumbSrc = objectUrl;
            try {
              const tc = document.createElement('canvas');
              tc.width = Math.min(imgEl.naturalWidth || 200, 320);
              tc.height = Math.min(imgEl.naturalHeight || 200, 320);
              const tctx = tc.getContext('2d');
              if (tctx) {
                tctx.drawImage(imgEl, 0, 0, tc.width, tc.height);
                thumbSrc = tc.toDataURL('image/jpeg', 0.85);
              }
            } catch {
              thumbSrc = objectUrl;
            }
            try {
              URL.revokeObjectURL(objectUrl);
            } catch {
              // ignore
            }
            finalizeLoadedImage(imgEl, thumbSrc);
          };
          imgEl.onerror = () => {
            try {
              URL.revokeObjectURL(objectUrl);
            } catch {
              // ignore
            }
            decodeWithFileReader();
          };
          imgEl.src = objectUrl;
        } else {
          decodeWithFileReader();
        }
      });
    },
    [defectVMax, pushToast, wrinkleDivisor]
  );

  // Global clipboard paste support for images
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items ? Array.from(e.clipboardData.items) : [];
      const pastedFiles = items
        .filter((it) => it && it.kind === 'file' && (!it.type || it.type.startsWith('image/')))
        .map((it, idx) => {
          const f = it.getAsFile();
          if (!f) return null;
          return f.name
            ? f
            : new File([f], `pasted_image_${idx + 1}.png`, { type: f.type || 'image/png' });
        })
        .filter((f): f is File => f !== null);

      if (pastedFiles.length > 0) {
        ingestFiles(pastedFiles);
      }
    };

    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [ingestFiles]);

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    if (files.length > 0) {
      ingestFiles(files);
    }
    e.target.value = '';
  };

  const triggerUploadPicker = () => {
    if (!fileInputRef.current) return;
    fileInputRef.current.value = '';
    fileInputRef.current.click();
  };

  const loadSamplePreset = (presetKey: SamplePresetKey) => {
    const labels: Record<SamplePresetKey, string> = {
      ripe: 'sample_normal_mango.png',
      unripe: 'sample_raw_green.png',
      overripe: 'sample_abnormal_mango.png',
      non_mango: 'sample_non_mango_apple.png',
    };
    const sampleCanvas = createPresetCanvas(presetKey);
    let thumbUrl = '';
    try {
      thumbUrl = sampleCanvas.toDataURL('image/png');
    } catch {
      thumbUrl = '';
    }

    const itemId = `preset_${presetKey}_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`;
    const newItem: BatchItem = {
      id: itemId,
      name: labels[presetKey],
      dataUrl: thumbUrl,
      imgElement: sampleCanvas,
      forceNonMango: presetKey === 'non_mango',
      result: null,
    };

    setBatchItems((prev) => [...prev, newItem]);
    selectAndAnalyzeItem(itemId);
  };

  const handleCalibrationUpdate = (nextWrinkle: number, nextVMax: number) => {
    setWrinkleDivisor(nextWrinkle);
    setDefectVMax(nextVMax);
    setBatchItems((prev) =>
      prev.map((item) => ({
        ...item,
        result: runMangoCvPipeline(item.imgElement, {
          wrinkleDivisor: nextWrinkle,
          defectVMax: nextVMax,
          forceNonMango: item.forceNonMango,
        }),
      }))
    );
  };

  const resetCalibrationDefaults = () => {
    handleCalibrationUpdate(35, 85);
    pushToast('Reset CV thresholds to defaults (Wrinkle / 35.0, Defect V <= 85).', 'info');
  };

  const rerunActiveAnalysis = () => {
    if (!activeItem) return;
    setIsScanning(true);
    window.setTimeout(() => {
      setBatchItems((prev) =>
        prev.map((item) =>
          item.id === activeItem.id
            ? {
                ...item,
                result: runMangoCvPipeline(item.imgElement, {
                  wrinkleDivisor,
                  defectVMax,
                  forceNonMango: item.forceNonMango,
                }),
              }
            : item
        )
      );
      setIsScanning(false);
    }, 140);
  };

  const downloadAnnotatedCanvas = () => {
    if (!activeItem?.result || !cvCanvasRef.current) return;
    const baseName = activeItem.name.replace(/\.[^/.]+$/, '');
    const filename = `${baseName}_cv_${canvasViewMode}_500x500.png`;
    const link = document.createElement('a');
    link.download = filename;
    link.href = cvCanvasRef.current.toDataURL('image/png');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    pushToast(`Saved ${filename}`, 'success');
  };

  const removeBatchItem = (e: React.MouseEvent, itemId: string) => {
    e.stopPropagation();
    setBatchItems((prev) => {
      const remaining = prev.filter((x) => x.id !== itemId);
      if (activeItemId === itemId) {
        if (remaining.length > 0) {
          setActiveItemId(remaining[remaining.length - 1].id);
        } else {
          setActiveItemId(null);
          setProbe(null);
        }
      }
      return remaining;
    });
  };

  const clearBatchQueue = () => {
    setBatchItems([]);
    setActiveItemId(null);
    setProbe(null);
    pushToast('Batch queue cleared.', 'info');
  };

  const exportBatch = (format: 'csv' | 'json') => {
    if (analyzedItems.length === 0) {
      pushToast('Analyze at least one image before exporting.', 'warn');
      return;
    }

    let content = '';
    let mime = '';
    let filename = `mango_quality_analyser_${new Date().toISOString().slice(0, 10)}`;

    if (format === 'json') {
      const payload = analyzedItems.map((item) => {
        const r = item.result!;
        return {
          file_name: item.name,
          is_likely_non_mango: r.isLikelyNonMango,
          external_quality: r.externalStatus,
          defect_area_pct: +r.defectPct.toFixed(2),
          wrinkle_index: +r.wrinkleIndex.toFixed(1),
          ripe_pct: +r.ripePct.toFixed(1),
          unripe_pct: +r.unripePct.toFixed(1),
          external_stress: +r.externalStress.toFixed(1),
          internal_quality: r.internalStatus,
          inferred_firmness: r.firmness,
          sugar_trend: r.sugarLevel,
          shelf_life_days: r.shelfLifeDays,
        };
      });
      content = JSON.stringify(payload, null, 2);
      mime = 'application/json';
      filename += '.json';
    } else {
      const headers = [
        'File Name',
        'Non-Mango Flag',
        'External Quality',
        'Defect Area (%)',
        'Wrinkle Index (/100)',
        'Ripe (%)',
        'Unripe (%)',
        'Internal Quality',
        'Firmness',
        'Sugar Trend',
        'Shelf Life (Days)',
      ];
      const rows = analyzedItems.map((item) => {
        const r = item.result!;
        return [
          `"${item.name}"`,
          r.isLikelyNonMango,
          `"${r.externalStatus}"`,
          r.defectPct.toFixed(2),
          r.wrinkleIndex.toFixed(1),
          r.ripePct.toFixed(1),
          r.unripePct.toFixed(1),
          `"${r.internalStatus}"`,
          `"${r.firmness}"`,
          `"${r.sugarLevel}"`,
          r.shelfLifeDays.toFixed(1),
        ].join(',');
      });
      content = [headers.join(','), ...rows].join('\n');
      mime = 'text/csv;charset=utf-8;';
      filename += '.csv';
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    pushToast(`Exported ${analyzedItems.length} record(s) as ${format.toUpperCase()}.`, 'success');
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = cvCanvasRef.current;
    const origPixels = activeItem?.result?.origPixels;
    if (!canvas || !origPixels) return;

    const rect = canvas.getBoundingClientRect();
    const scaleX = CV_SIZE / rect.width;
    const scaleY = CV_SIZE / rect.height;
    const x = Math.max(0, Math.min(CV_SIZE - 1, Math.floor((e.clientX - rect.left) * scaleX)));
    const y = Math.max(0, Math.min(CV_SIZE - 1, Math.floor((e.clientY - rect.top) * scaleY)));

    const idx = (y * CV_SIZE + x) * 4;
    const r = origPixels[idx];
    const g = origPixels[idx + 1];
    const b = origPixels[idx + 2];
    const [h, s, v] = rgbToOpenCvHsv(r, g, b);

    setProbe({ x, y, r, g, b, h, s, v });
  };

  const activeResult = activeItem?.result ?? null;

  return (
    <div className="min-h-screen flex flex-col bg-[#060a12] text-slate-100">
      {/* Toast Notification Stack */}
      <div
        className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-md pointer-events-none"
        aria-live="polite"
      >
        {toasts.map((toast) => {
          const toneClasses = {
            info: 'bg-[#0b1220] border-[#223352] text-slate-100',
            success: 'bg-emerald-950/95 border-emerald-500/45 text-emerald-100',
            warn: 'bg-amber-950/95 border-amber-500/45 text-amber-100',
            error: 'bg-rose-950/95 border-rose-500/45 text-rose-100',
          }[toast.tone];

          const IconComp = {
            info: Info,
            success: CheckCircle2,
            warn: AlertTriangle,
            error: XCircle,
          }[toast.tone];

          const iconColor = {
            info: 'text-amber-400',
            success: 'text-emerald-400',
            warn: 'text-amber-400',
            error: 'text-rose-400',
          }[toast.tone];

          return (
            <div
              key={toast.id}
              className={`px-4 py-2.5 rounded-xl border shadow-xl text-xs font-medium flex items-center gap-2.5 ${toneClasses}`}
            >
              <IconComp className={`w-4 h-4 shrink-0 ${iconColor}`} />
              <span>{toast.message}</span>
            </div>
          );
        })}
      </div>

      {/* Top Precision Engineering Header (Clean 3-Zone Layout) */}
      <header className="bg-[#0b1220]/95 backdrop-blur border-b border-[#1e293b] sticky top-0 z-40">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-3 flex items-center justify-between gap-8">
          {/* Zone 1: Brand Wordmark */}
          <div className="flex items-center gap-3 min-w-0 shrink-0">
            <h1 className="font-bold text-base sm:text-lg tracking-tight text-white whitespace-nowrap">
              Mango Quality <span className="text-amber-400">Analyser</span>
            </h1>
          </div>

          {/* Zone 2: Batch Telemetry Summary (Unboxed Typographic Separators) */}
          <div className="hidden md:flex items-center gap-3 text-xs text-slate-400 font-mono tabular-nums whitespace-nowrap">
            <span>500x500 OpenCV Pipeline</span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>
              Analyzed <strong className="text-slate-100 font-semibold">{telemetry.count}</strong>
            </span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>
              Mean Defect <strong className="text-rose-400 font-semibold">{telemetry.meanDefect}</strong>
            </span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>
              Mean Shelf <strong className="text-cyan-300 font-semibold">{telemetry.meanShelf}</strong>
            </span>
          </div>

          {/* Zone 3: Action Controls */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setNotebookOpen(true)}
              className="cursor-pointer px-3 py-1.5 rounded-lg bg-[#10192b] text-emerald-400 text-xs font-semibold border border-[#223352] hover:bg-[#162238] transition-colors flex items-center gap-1.5 whitespace-nowrap"
            >
              <Code2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Colab / Gradio Code</span>
            </button>
            <button
              type="button"
              onClick={() => exportBatch('csv')}
              className="cursor-pointer px-3 py-1.5 rounded-lg bg-[#10192b] text-slate-200 text-xs font-semibold border border-[#223352] hover:bg-[#162238] transition-colors flex items-center gap-1.5 whitespace-nowrap"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">CSV</span>
            </button>
            <button
              type="button"
              onClick={() => exportBatch('json')}
              className="cursor-pointer px-3.5 py-1.5 rounded-lg bg-amber-500 text-[#060a12] text-xs font-bold hover:bg-amber-400 transition-colors flex items-center gap-1.5 whitespace-nowrap"
            >
              <FileCode className="w-3.5 h-3.5" />
              <span>Export JSON</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Side-by-Side Workbench */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* LEFT COLUMN: UPLOADER, PRESETS, VIEW MODES & 500x500 CV CANVAS */}
          <section className="lg:col-span-6 flex flex-col gap-4">
            <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] overflow-hidden">
              {/* Upload & Pipeline Controls Bar */}
              <div className="px-4 py-3 bg-[#10192b] border-b border-[#1e293b] flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  <button
                    type="button"
                    onClick={triggerUploadPicker}
                    className="cursor-pointer px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-[#060a12] text-xs font-bold transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Upload Image(s)</span>
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*,.jpg,.jpeg,.png,.webp,.gif,.bmp"
                    multiple
                    onChange={handleFileInputChange}
                    className="hidden"
                  />
                  <span className="text-xs text-slate-300 font-mono truncate max-w-[170px] sm:max-w-[230px]">
                    {activeItem ? activeItem.name : 'No file loaded'}
                  </span>
                </div>

                {/* Canvas View Mode Switcher */}
                <div className="flex items-center bg-[#060a12] p-1 rounded-lg border border-[#1e293b] text-[11px]">
                  {(
                    [
                      { key: 'vis', label: 'Annotated (vis)' },
                      { key: 'orig', label: 'Original 500²' },
                      { key: 'mask', label: 'Defect & ROI Mask' },
                    ] as const
                  ).map((mode) => (
                    <button
                      key={mode.key}
                      type="button"
                      onClick={() => setCanvasViewMode(mode.key)}
                      className={`cursor-pointer px-2.5 py-1 rounded-md transition-colors whitespace-nowrap ${
                        canvasViewMode === mode.key
                          ? 'bg-emerald-500/20 text-emerald-300 font-semibold'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {mode.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Dropzone & 500x500 Inspection Viewport */}
              <div
                onDragEnter={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setIsDragging(true);
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setIsDragging(true);
                }}
                onDragLeave={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setIsDragging(false);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setIsDragging(false);
                  const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
                  if (files.length > 0) ingestFiles(files);
                }}
                className={`relative w-full min-h-[420px] sm:min-h-[480px] cv-grid-bg flex flex-col items-center justify-center p-4 transition-colors select-none ${
                  isDragging ? 'bg-[#10192b]/80 ring-2 ring-inset ring-amber-500/50' : ''
                }`}
              >
                {!activeItem ? (
                  <div
                    onClick={triggerUploadPicker}
                    className="cursor-pointer max-w-md w-full text-center p-7 rounded-xl border border-dashed border-amber-500/55 bg-[#0b1220]/80 hover:border-amber-400 transition-colors flex flex-col items-center gap-3.5"
                  >
                    <div className="w-14 h-14 rounded-xl bg-amber-500/15 text-amber-400 border border-amber-500/30 flex items-center justify-center">
                      <Camera className="w-7 h-7" />
                    </div>
                    <div>
                      <h2 className="font-bold text-base text-white">
                        Upload Your Image to Predict
                      </h2>
                      <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
                        {uploadHint}
                      </p>
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      Supported Formats: JPG · PNG · WEBP · BMP
                    </div>
                    <div
                      className="pt-3 border-t border-[#1e293b] w-full flex flex-wrap items-center justify-center gap-2"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <span className="text-[11px] text-slate-400 w-full mb-0.5">
                        Quick synthetic test samples:
                      </span>
                      <button
                        type="button"
                        onClick={() => loadSamplePreset('overripe')}
                        className="cursor-pointer px-2.5 py-1.5 rounded-lg bg-[#162238] hover:bg-[#1d2c48] text-rose-300 border border-[#223352] text-[11px] font-semibold transition-colors whitespace-nowrap"
                      >
                        Abnormal Mango
                      </button>
                      <button
                        type="button"
                        onClick={() => loadSamplePreset('ripe')}
                        className="cursor-pointer px-2.5 py-1.5 rounded-lg bg-[#162238] hover:bg-[#1d2c48] text-emerald-300 border border-[#223352] text-[11px] font-semibold transition-colors whitespace-nowrap"
                      >
                        Normal Mango
                      </button>
                      <button
                        type="button"
                        onClick={() => loadSamplePreset('unripe')}
                        className="cursor-pointer px-2.5 py-1.5 rounded-lg bg-[#162238] hover:bg-[#1d2c48] text-cyan-300 border border-[#223352] text-[11px] font-semibold transition-colors whitespace-nowrap"
                      >
                        Unripe Green
                      </button>
                      <button
                        type="button"
                        onClick={() => loadSamplePreset('non_mango')}
                        className="cursor-pointer px-2.5 py-1.5 rounded-lg bg-[#162238] hover:bg-[#1d2c48] text-amber-300 border border-[#223352] text-[11px] font-semibold transition-colors whitespace-nowrap"
                      >
                        Non-Mango
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="relative flex flex-col items-center justify-center w-full">
                    <div className="relative rounded-lg overflow-hidden border border-[#223352] bg-black max-w-full">
                      <canvas
                        ref={cvCanvasRef}
                        width={CV_SIZE}
                        height={CV_SIZE}
                        onMouseMove={handleCanvasMouseMove}
                        onMouseLeave={() => setProbe(null)}
                        className="w-full max-w-[440px] sm:max-w-[460px] aspect-square block object-contain cursor-crosshair"
                      />

                      {/* Live Crosshair Pixel RGB/HSV HUD */}
                      {probe && !isScanning && (
                        <div className="pointer-events-none absolute bottom-2 left-2 px-2.5 py-1 rounded bg-[#060a12]/90 border border-[#223352] text-[10px] font-mono tabular-nums text-slate-200 flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-xs border border-white/30 shrink-0"
                            style={{ backgroundColor: `rgb(${probe.r},${probe.g},${probe.b})` }}
                          />
                          <span>
                            ({probe.x}, {probe.y})
                          </span>
                          <span className="text-slate-500">|</span>
                          <span>
                            HSV [{probe.h}, {probe.s}, {probe.v}]
                          </span>
                        </div>
                      )}

                      {/* Scanning Laser Bar */}
                      {isScanning && (
                        <div className="absolute inset-0 bg-[#060a12]/45 flex items-center justify-center z-20">
                          <div className="cv-scan-bar" />
                          <div className="px-3.5 py-2 rounded-lg bg-[#0b1220]/95 border border-[#223352] text-xs font-mono text-emerald-400 flex items-center gap-2 shadow-lg">
                            <span>Executing 500x500 CV Pipeline...</span>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Canvas Bottom Meta & Quick Controls */}
                    <div className="mt-3 w-full max-w-[460px] flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                      <span className="font-mono tabular-nums">
                        Canvas: 500x500 · ROI:{' '}
                        {activeResult ? activeResult.fruitArea.toLocaleString() : '--'} px
                        {activeResult?.usedFallbackMask ? ' (Full)' : ''}
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={rerunActiveAnalysis}
                          className="cursor-pointer px-2.5 py-1 rounded-md bg-[#10192b] hover:bg-[#162238] text-slate-200 border border-[#223352] transition-colors flex items-center gap-1 whitespace-nowrap"
                        >
                          <RotateCw className="w-3 h-3 text-amber-400" />
                          <span>Re-Run</span>
                        </button>
                        <button
                          type="button"
                          onClick={downloadAnnotatedCanvas}
                          className="cursor-pointer px-2.5 py-1 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/35 transition-colors flex items-center gap-1 whitespace-nowrap"
                        >
                          <Download className="w-3 h-3" />
                          <span>Save PNG</span>
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Pipeline Calibration Sliders */}
              <div className="px-4 py-2.5 bg-[#10192b] border-t border-[#1e293b] flex flex-wrap items-center justify-between gap-4 text-xs">
                <label className="flex items-center gap-2 text-slate-300 flex-1 min-w-[180px]">
                  <span className="text-[11px] text-slate-400 whitespace-nowrap">
                    Wrinkle Scale:
                  </span>
                  <input
                    type="range"
                    min={15}
                    max={50}
                    step={1}
                    value={wrinkleDivisor}
                    onChange={(e) => handleCalibrationUpdate(Number(e.target.value), defectVMax)}
                    className="w-full cursor-pointer accent-amber-500"
                  />
                  <span className="font-mono tabular-nums font-bold text-amber-400 w-9 text-right">
                    {wrinkleDivisor.toFixed(1)}
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-300 flex-1 min-w-[180px]">
                  <span className="text-[11px] text-slate-400 whitespace-nowrap">
                    Defect V-Max:
                  </span>
                  <input
                    type="range"
                    min={45}
                    max={115}
                    step={1}
                    value={defectVMax}
                    onChange={(e) => handleCalibrationUpdate(wrinkleDivisor, Number(e.target.value))}
                    className="w-full cursor-pointer accent-amber-500"
                  />
                  <span className="font-mono tabular-nums font-bold text-rose-400 w-9 text-right">
                    {defectVMax}
                  </span>
                </label>

                <button
                  type="button"
                  onClick={resetCalibrationDefaults}
                  className="cursor-pointer text-[11px] text-slate-400 hover:text-slate-200 flex items-center gap-1 whitespace-nowrap"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span className="underline">Default (35/85)</span>
                </button>
              </div>
            </div>

            {/* Batch Queue & Side-by-Side Comparison Strip */}
            <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] p-4">
              <div className="flex items-center justify-between mb-2.5">
                <div className="flex items-center gap-2 text-sm">
                  <h3 className="font-semibold text-white">
                    Uploaded Images &amp; Sample Queue
                  </h3>
                  <span className="text-xs text-slate-400 font-mono tabular-nums">
                    · {batchItems.length} {batchItems.length === 1 ? 'item' : 'items'}
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  {batchItems.length > 0 && (
                    <>
                      <button
                        type="button"
                        onClick={() => loadSamplePreset('overripe')}
                        className="cursor-pointer text-xs text-slate-400 hover:text-amber-300 transition-colors whitespace-nowrap"
                      >
                        + Test Sample
                      </button>
                      <button
                        type="button"
                        onClick={clearBatchQueue}
                        className="cursor-pointer text-xs text-rose-400 hover:text-rose-300 transition-colors whitespace-nowrap"
                      >
                        Clear All
                      </button>
                    </>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-2.5 overflow-x-auto pb-1 min-h-[82px]">
                {batchItems.length === 0 ? (
                  <div className="w-full py-4 text-center text-xs text-slate-500 border border-dashed border-[#1e293b] rounded-lg">
                    Upload one or more images above to inspect and compare predictions side by side.
                  </div>
                ) : (
                  batchItems.map((item) => {
                    const isSelected = item.id === activeItemId;
                    const shelfLabel = !item.result
                      ? '...'
                      : item.result.isLikelyNonMango
                        ? 'NON-MANGO'
                        : `~${item.result.shelfLifeDays.toFixed(1)}d`;
                    const badgeTone = !item.result
                      ? 'bg-[#162238] text-slate-300'
                      : item.result.isLikelyNonMango
                        ? 'bg-rose-600 text-white'
                        : item.result.isAbnormalMango
                          ? 'bg-amber-600 text-white'
                          : 'bg-emerald-600 text-white';

                    return (
                      <div
                        key={item.id}
                        onClick={() => selectAndAnalyzeItem(item.id)}
                        className={`relative shrink-0 w-20 h-20 rounded-lg overflow-hidden cursor-pointer border-2 transition-colors ${
                          isSelected
                            ? 'border-amber-400'
                            : 'border-[#223352] hover:border-slate-500'
                        }`}
                      >
                        {item.dataUrl ? (
                          <img
                            src={item.dataUrl}
                            alt={item.name}
                            referrerPolicy="no-referrer"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <div className="w-full h-full bg-[#10192b] flex items-center justify-center text-[10px] text-slate-400 font-mono">
                            IMG
                          </div>
                        )}
                        <span
                          className={`absolute top-1 left-1 text-[9px] font-mono font-bold px-1.5 py-0.5 rounded shadow ${badgeTone}`}
                        >
                          {shelfLabel}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => removeBatchItem(e, item.id)}
                          aria-label={`Remove ${item.name}`}
                          className="cursor-pointer absolute top-1 right-1 w-5 h-5 rounded-full bg-black/80 hover:bg-rose-600 text-white flex items-center justify-center transition-colors"
                        >
                          <X className="w-3 h-3" />
                        </button>
                        <div className="absolute bottom-0 inset-x-0 bg-black/80 text-[9px] text-slate-200 px-1.5 py-0.5 truncate font-mono">
                          {item.name}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </section>

          {/* RIGHT COLUMN: CONSOLE OUTPUT, GRADIO FIELDS & TELEMETRY */}
          <section className="lg:col-span-6 flex flex-col gap-4">
            {!activeResult ? (
              <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] p-8 sm:p-10 text-center flex flex-col items-center justify-center min-h-[480px]">
                <div className="w-12 h-12 rounded-xl bg-[#10192b] border border-[#223352] text-emerald-400 flex items-center justify-center mb-4">
                  <Terminal className="w-6 h-6" />
                </div>
                <h2 className="font-bold text-lg text-white">Awaiting Image for CV Inference</h2>
                <p className="text-xs sm:text-sm text-slate-400 max-w-md mt-1.5 leading-relaxed">
                  Upload a mango image or choose a synthetic test sample on the left to compute{' '}
                  <code className="text-amber-300">defect_pct</code>,{' '}
                  <code className="text-amber-300">wrinkle_index</code>,{' '}
                  <code className="text-amber-300">external_status</code>,{' '}
                  <code className="text-amber-300">internal_status</code>, and{' '}
                  <code className="text-amber-300">shelf_life_days</code>.
                </p>
              </div>
            ) : (
              <div className="flex flex-col gap-4">
                {/* Non-Mango Warning Banner */}
                {activeResult.isLikelyNonMango && (
                  <div className="bg-rose-950/60 border border-rose-500/45 rounded-xl p-4 flex items-start gap-3">
                    <div className="w-9 h-9 rounded-lg bg-rose-500/20 text-rose-400 border border-rose-500/40 flex items-center justify-center shrink-0 mt-0.5">
                      <AlertTriangle className="w-5 h-5" />
                    </div>
                    <div className="text-xs leading-relaxed">
                      <div className="font-bold text-sm text-rose-300">
                        Non-Mango / Non-Fruit Image Detected
                      </div>
                      <p className="text-rose-200/85 mt-0.5">{activeResult.nonMangoReason}</p>
                    </div>
                  </div>
                )}

                {/* 1. Console Output Block */}
                <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] overflow-hidden">
                  <div className="px-4 py-2.5 bg-[#10192b] border-b border-[#1e293b] flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <Terminal className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                      <span className="text-xs font-semibold text-slate-200 truncate">
                        Console Output · Software-Only Fruit Analysis
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        copyTextSafe(
                          activeResult.consoleText,
                          'Console analysis output copied to clipboard.'
                        )
                      }
                      className="cursor-pointer px-2.5 py-1 rounded-md bg-[#162238] hover:bg-[#1d2c48] text-xs text-slate-200 border border-[#223352] transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0"
                    >
                      <Copy className="w-3 h-3 text-amber-400" />
                      <span>Copy Log</span>
                    </button>
                  </div>
                  <div className="p-4 bg-[#05080f] overflow-x-auto">
                    <pre className="text-xs sm:text-[13px] leading-relaxed text-slate-200 whitespace-pre select-all font-mono">
                      {activeResult.consoleText}
                    </pre>
                  </div>
                </div>

                {/* 2. Gradio-Style Structured Result Fields */}
                <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] p-4 flex flex-col gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-slate-400 font-semibold">
                      Gradio Output Fields (analyze_mango_web)
                    </span>
                    <span
                      className={`text-xs font-mono font-semibold ${
                        activeResult.isLikelyNonMango
                          ? 'text-rose-400'
                          : activeResult.isAbnormalMango
                            ? 'text-amber-400'
                            : 'text-emerald-400'
                      }`}
                    >
                      {activeResult.isLikelyNonMango
                        ? '✖ Not a Mango Image'
                        : activeResult.isAbnormalMango
                          ? `▲ Abnormal Mango (${activeResult.defectBoxesCount} defect marker${
                              activeResult.defectBoxesCount === 1 ? '' : 's'
                            })`
                          : '● Normal Mango Verified'}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 gap-2.5">
                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b]">
                      <div className="text-[11px] text-emerald-400 font-semibold mb-1">
                        External Quality
                      </div>
                      <div className="text-xs text-slate-100 break-words font-mono">
                        {activeResult.gradioExternal}
                      </div>
                    </div>
                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b]">
                      <div className="text-[11px] text-amber-400 font-semibold mb-1">
                        Internal Quality
                      </div>
                      <div className="text-xs text-slate-100 break-words font-mono">
                        {activeResult.gradioInternal}
                      </div>
                    </div>
                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b] flex flex-wrap items-center justify-between gap-3">
                      <div>
                        <div className="text-[11px] text-cyan-300 font-semibold mb-1">
                          Estimated Shelf Life
                        </div>
                        <div className="text-base font-bold text-white font-mono tabular-nums">
                          {activeResult.gradioShelfLife}
                        </div>
                      </div>
                      <div className="text-right text-[11px] text-slate-400 font-mono tabular-nums">
                        <div>
                          Stress:{' '}
                          <span className="text-slate-200 font-semibold">
                            {activeResult.externalStress.toFixed(1)}/100
                          </span>
                        </div>
                        <div>
                          Texture Mean:{' '}
                          <span className="text-slate-200 font-semibold">
                            {activeResult.textureScore.toFixed(2)} (W:{' '}
                            {activeResult.wrinkleIndex.toFixed(1)})
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 3. HSV Color, Defect & Ripeness Breakdown Bars */}
                <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] p-4">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs text-slate-300 font-semibold">
                      HSV Mask &amp; Laplacian Telemetry (500x500 ROI)
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono tabular-nums">
                      ROI: {activeResult.fruitArea.toLocaleString()} / 250,000 px
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b]">
                      <div className="flex justify-between text-slate-400 mb-1.5">
                        <span>Defect Area</span>
                        <span className="text-rose-400 font-mono tabular-nums font-bold">
                          {activeResult.defectPct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-[#162238] overflow-hidden">
                        <div
                          className="h-full bg-rose-500 transition-all duration-300"
                          style={{ width: `${Math.min(100, activeResult.defectPct * 4)}%` }}
                        />
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b]">
                      <div className="flex justify-between text-slate-400 mb-1.5">
                        <span>Ripe [15..34]</span>
                        <span className="text-amber-400 font-mono tabular-nums font-bold">
                          {activeResult.ripePct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-[#162238] overflow-hidden">
                        <div
                          className="h-full bg-amber-500 transition-all duration-300"
                          style={{ width: `${Math.min(100, activeResult.ripePct)}%` }}
                        />
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-[#060a12] border border-[#1e293b]">
                      <div className="flex justify-between text-slate-400 mb-1.5">
                        <span>Unripe [35..85]</span>
                        <span className="text-emerald-400 font-mono tabular-nums font-bold">
                          {activeResult.unripePct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-[#162238] overflow-hidden">
                        <div
                          className="h-full bg-emerald-500 transition-all duration-300"
                          style={{ width: `${Math.min(100, activeResult.unripePct)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* 4. Side-by-Side Comparison Matrix */}
                {analyzedItems.length >= 2 && (
                  <div className="bg-[#0b1220] rounded-xl border border-[#1e293b] p-4">
                    <div className="flex items-center justify-between mb-2.5">
                      <span className="text-xs text-amber-400 font-semibold">
                        Side-by-Side Batch Comparison
                      </span>
                      <span className="text-[11px] text-slate-400">Click row to inspect</span>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left border-collapse text-xs">
                        <thead>
                          <tr className="border-b border-[#1e293b] text-[11px] text-slate-400">
                            <th className="py-2 pr-2 font-medium">Sample</th>
                            <th className="py-2 px-2 font-medium">Defect</th>
                            <th className="py-2 px-2 font-medium">Wrinkle</th>
                            <th className="py-2 px-2 font-medium">Firmness</th>
                            <th className="py-2 pl-2 text-right font-medium">Shelf Life</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#1e293b] font-mono tabular-nums">
                          {analyzedItems.map((item) => {
                            const r = item.result!;
                            const isActiveRow = item.id === activeItemId;
                            return (
                              <tr
                                key={item.id}
                                onClick={() => selectAndAnalyzeItem(item.id)}
                                className={`cursor-pointer transition-colors ${
                                  isActiveRow
                                    ? 'bg-amber-500/10 text-white'
                                    : 'text-slate-300 hover:bg-[#10192b]'
                                }`}
                              >
                                <td className="py-2 pr-2 truncate max-w-[150px] font-sans">
                                  {isActiveRow ? '▸ ' : ''}
                                  {item.name}
                                </td>
                                <td className="py-2 px-2 text-rose-400">
                                  {r.isLikelyNonMango ? 'N/A' : `${r.defectPct.toFixed(2)}%`}
                                </td>
                                <td className="py-2 px-2 text-slate-200">
                                  {r.isLikelyNonMango ? 'N/A' : r.wrinkleIndex.toFixed(1)}
                                </td>
                                <td
                                  className={`py-2 px-2 font-sans ${
                                    r.isLikelyNonMango
                                      ? 'text-rose-300 font-semibold'
                                      : 'text-amber-300'
                                  }`}
                                >
                                  {r.isLikelyNonMango ? 'NOT MANGO' : r.firmness}
                                </td>
                                <td
                                  className={`py-2 pl-2 text-right font-bold ${
                                    r.isLikelyNonMango ? 'text-rose-400' : 'text-cyan-300'
                                  }`}
                                >
                                  {r.isLikelyNonMango
                                    ? 'N/A'
                                    : `~${r.shelfLifeDays.toFixed(1)}d`}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      </main>

      <NotebookModal
        open={notebookOpen}
        onClose={() => setNotebookOpen(false)}
        onCopy={copyTextSafe}
      />
    </div>
  );
}
