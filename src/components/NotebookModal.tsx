import { useEffect } from 'react';
import { Copy, Code2, X } from 'lucide-react';
import { PYTHON_PIPELINE_SOURCE } from '../lib/mangoCv';

interface NotebookModalProps {
  open: boolean;
  onClose: () => void;
  onCopy: (text: string, message: string) => void;
}

export function NotebookModal({ open, onClose, onCopy }: NotebookModalProps) {
  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="notebookModalTitle"
      onClick={onClose}
    >
      <div
        className="bg-[#0b1220] border border-[#223352] rounded-xl max-w-4xl w-full max-h-[86vh] flex flex-col shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-3.5 bg-[#10192b] border-b border-[#223352] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <Code2 className="w-5 h-5 text-amber-400 shrink-0" />
            <h3
              id="notebookModalTitle"
              className="font-semibold text-sm sm:text-base text-slate-100 truncate"
            >
              Notebook Pipeline Reference (infer_quality_and_shelf_life &amp; Gradio)
            </h3>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() =>
                onCopy(PYTHON_PIPELINE_SOURCE, 'Colab/Gradio Python code copied to clipboard.')
              }
              className="cursor-pointer px-3 py-1.5 rounded-lg bg-emerald-500/15 text-emerald-300 text-xs font-semibold border border-emerald-500/35 hover:bg-emerald-500/25 transition-colors flex items-center gap-1.5 whitespace-nowrap"
            >
              <Copy className="w-3.5 h-3.5" />
              <span>Copy Python</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close code reference"
              className="cursor-pointer w-8 h-8 rounded-lg bg-[#162238] text-slate-300 hover:text-white border border-[#223352] flex items-center justify-center transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
        <div className="p-4 overflow-y-auto bg-[#05080f] flex-1">
          <pre className="text-xs leading-relaxed text-slate-200 whitespace-pre overflow-x-auto font-mono">
            {PYTHON_PIPELINE_SOURCE}
          </pre>
        </div>
      </div>
    </div>
  );
}
